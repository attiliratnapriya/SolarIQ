"""
SolarIQ - Stage 9: Automated Pipeline & API Validation Tests

Verifies:
  1. All required Stage 4-6 artifacts exist and are non-empty.
  2. No target/peer data leakage columns appear in the trained feature schema.
  3. Core FastAPI endpoints respond with valid status codes and expected schemas
     using FastAPI's in-process TestClient (no live server required).
  4. Physical sanity rules and Pydantic input validation on POST /predict.
"""

from pathlib import Path
import json
import sys
import pytest
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# Paths & App Import
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.main import app  # noqa: E402


REQUIRED_ARTIFACTS = [
    "plant1_best_model.joblib",
    "plant2_best_model.joblib",
    "metrics.json",
    "anomaly_summary.json",
    "shap_summary.json",
]

FORBIDDEN_LEAKAGE_FEATURES = {
    "AC_POWER",
    "DC_POWER",
    "DAILY_YIELD",
    "TOTAL_YIELD",
    "peer_median_ac",
}

EXPECTED_FEATURES = {
    "IRRADIATION",
    "AMBIENT_TEMPERATURE",
    "MODULE_TEMPERATURE",
    "temp_diff",
    "hour_sin",
    "hour_cos",
    "irrad_x_temp",
}


# ---------------------------------------------------------------------------
# Shared Module-Scoped TestClient Fixture
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def client():
    """
    Create a single TestClient for the entire test module.

    Using `with TestClient(app) as c:` ensures FastAPI's `lifespan` startup hook
    runs (loading models, TreeExplainers, JSON summaries, and CSVs once).
    """
    with TestClient(app) as test_client:
        yield test_client


# ---------------------------------------------------------------------------
# 1. Artifact Existence Checks
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("filename", REQUIRED_ARTIFACTS)
def test_required_artifact_exists_and_non_empty(filename: str):
    """Protects against deploying or testing with missing/truncated pipeline outputs."""
    artifact_path = MODELS_DIR / filename
    assert artifact_path.exists(), f"Missing artifact: {artifact_path}"
    assert artifact_path.stat().st_size > 0, f"Empty artifact file: {artifact_path}"


# ---------------------------------------------------------------------------
# 2. Data Leakage Guardrail Check
# ---------------------------------------------------------------------------
def test_no_data_leakage_in_feature_list():
    """Protects against accidentally training on target-derived or peer-derived columns."""
    metrics_path = MODELS_DIR / "metrics.json"
    with metrics_path.open("r", encoding="utf-8") as f:
        metrics = json.load(f)

    features = set(metrics["features"])
    overlap = features & FORBIDDEN_LEAKAGE_FEATURES
    assert not overlap, f"Data leakage detected in metrics.json features: {overlap}"
    assert features == EXPECTED_FEATURES, (
        f"Unexpected feature list. Expected {EXPECTED_FEATURES}, got {features}"
    )


# ---------------------------------------------------------------------------
# 3. API Health & Schema Checks
# ---------------------------------------------------------------------------
def test_health_endpoint(client: TestClient):
    """Verifies startup succeeded and both plant models are loaded in memory."""
    response = client.get("/health")
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "ok"
    assert set(data["loaded_plants"]) == {"plant1", "plant2"}
    assert "plant1" in data["models"]
    assert "plant2" in data["models"]


def test_metrics_endpoint_schema(client: TestClient):
    """Ensures chronological test metrics (MAE, RMSE, R2) are present for both plants."""
    response = client.get("/metrics")
    assert response.status_code == 200

    data = response.json()
    assert "plants" in data
    for plant_key in ("plant1", "plant2"):
        assert plant_key in data["plants"]
        results = data["plants"][plant_key]["results"]
        assert len(results) == 4, f"Expected 4 evaluated models for {plant_key}"
        for model_name, model_metrics in results.items():
            for metric_key in ("mae", "rmse", "r2"):
                assert metric_key in model_metrics, (
                    f"Missing '{metric_key}' for {plant_key} / {model_name}"
                )


@pytest.mark.parametrize("plant_key", ["plant1", "plant2"])
def test_anomalies_summary_endpoint(client: TestClient, plant_key: str):
    """Validates non-negative INR losses and consistent severity count totals."""
    response = client.get("/anomalies/summary", params={"plant": plant_key})
    assert response.status_code == 200

    data = response.json()
    assert data["plant"] == plant_key

    fin = data["financial_impact"]
    assert fin["all_anomalies_estimated_loss_inr"] >= 0
    assert fin["critical_only_estimated_loss_inr"] >= 0

    sev = data["severity_counts"]
    for tier in ("Normal", "Moderate", "Critical"):
        assert tier in sev
        assert sev[tier] >= 0
    assert sum(sev.values()) == data["total_daylight_rows"]


def test_explain_global_irradiation_ranked_first(client: TestClient):
    """Sanity-checks domain physics: IRRADIATION should be the #1 SHAP driver on Plant 1."""
    response = client.get("/explain/global", params={"plant": "plant1"})
    assert response.status_code == 200

    data = response.json()
    rankings = data["global_feature_importance"]
    assert len(rankings) == 7
    assert rankings[0]["rank"] == 1
    assert rankings[0]["feature"] == "IRRADIATION"


# ---------------------------------------------------------------------------
# 4. Physical Sanity & Validation Checks on POST /predict
# ---------------------------------------------------------------------------
def test_predict_nighttime_zero_rule(client: TestClient):
    """Enforces physical law: zero solar irradiance must produce zero expected AC_POWER."""
    payload = {
        "plant": "plant1",
        "irradiation": 0.0,
        "ambient_temperature": 25.0,
        "module_temperature": 24.0,
        "hour": 23,
        "minute": 30,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200

    data = response.json()
    assert data["predicted_ac"] == 0.0


def test_predict_daytime_positive_with_shap(client: TestClient):
    """Confirms peak-sunlight inputs return positive AC_POWER, explanation, and 7 SHAP keys."""
    payload = {
        "plant": "plant1",
        "irradiation": 0.85,
        "ambient_temperature": 31.5,
        "module_temperature": 49.2,
        "hour": 12,
        "minute": 30,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200

    data = response.json()
    assert data["predicted_ac"] > 0
    assert isinstance(data["explanation"], str) and len(data["explanation"].strip()) > 0
    assert set(data["shap_values"].keys()) == EXPECTED_FEATURES
    assert len(data["shap_values"]) == 7


def test_predict_rejects_negative_irradiation(client: TestClient):
    """Confirms Pydantic rejects physically impossible negative irradiance with HTTP 422."""
    payload = {
        "plant": "plant1",
        "irradiation": -0.5,
        "ambient_temperature": 30.0,
        "module_temperature": 35.0,
        "hour": 12,
        "minute": 0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422

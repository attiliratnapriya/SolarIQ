"""
SolarIQ - Stage 7: FastAPI Backend Service

Serves forecasts, model metrics, anomaly summaries/records, and SHAP explanations
for Plant 1 and Plant 2.

Key design choices:
  - Uses FastAPI `lifespan` to load all models, TreeExplainers, JSON summaries,
    and processed CSVs ONCE at startup (fast per-request responses).
  - Validates all query parameters and POST payloads with Pydantic / Literal types.
  - Reuses `explain_single_row` from `src/explain.py` to keep SHAP logic DRY.
  - Converts pandas NaN/inf values to JSON-safe `null` before serializing records.
"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
import json
import sys
import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Paths & Shared Helper Import
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explain import explain_single_row  # noqa: E402


METRICS_FILE = MODELS_DIR / "metrics.json"
ANOMALY_SUMMARY_FILE = MODELS_DIR / "anomaly_summary.json"
SHAP_SUMMARY_FILE = MODELS_DIR / "shap_summary.json"

VALID_PLANTS = ("plant1", "plant2")

# In-memory cache populated once at startup inside `lifespan`.
STATE: dict = {}


# ---------------------------------------------------------------------------
# Startup / Shutdown Lifecycle
# ---------------------------------------------------------------------------
def _load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Required artifact not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load all trained artifacts, explainers, and datasets once at startup."""
    metrics = _load_json(METRICS_FILE)
    anomaly_summary = _load_json(ANOMALY_SUMMARY_FILE)
    shap_summary = _load_json(SHAP_SUMMARY_FILE)

    features = metrics["features"]
    models = {}
    explainers = {}
    anomalies = {}

    for plant_key in VALID_PLANTS:
        model_rel_path = metrics["plants"][plant_key]["model_file"]
        model_path = PROJECT_ROOT / model_rel_path
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        model = joblib.load(model_path)
        models[plant_key] = model

        # Cache TreeExplainer once so POST /predict avoids rebuilding it per request.
        explainers[plant_key] = shap.TreeExplainer(model)

        csv_path = PROCESSED_DIR / f"{plant_key}_anomalies.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Anomaly CSV not found: {csv_path}")

        # Pre-sort once by estimated_loss_inr descending for instant filtering.
        df = pd.read_csv(csv_path)
        df = df.sort_values("estimated_loss_inr", ascending=False).reset_index(drop=True)
        anomalies[plant_key] = df

    STATE["metrics"] = metrics
    STATE["anomaly_summary"] = anomaly_summary
    STATE["shap_summary"] = shap_summary
    STATE["features"] = features
    STATE["models"] = models
    STATE["explainers"] = explainers
    STATE["anomalies"] = anomalies

    yield

    STATE.clear()


# ---------------------------------------------------------------------------
# FastAPI App & CORS
# ---------------------------------------------------------------------------
app = FastAPI(
    title="SolarIQ API",
    description=(
        "Solar energy forecasting, peer-to-peer anomaly detection, "
        "financial loss estimation (INR), and SHAP explainability API."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Permissive CORS for local Streamlit/frontend development.
# In production, replace "*" with the exact deployed frontend origin(s).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    plant: Literal["plant1", "plant2"] = Field(
        ..., description="Target solar plant ('plant1' or 'plant2')."
    )
    irradiation: float = Field(
        ..., ge=0.0, description="Solar irradiance reading (>= 0)."
    )
    ambient_temperature: float = Field(
        ..., description="Ambient air temperature in Celsius."
    )
    module_temperature: float = Field(
        ..., description="PV panel module temperature in Celsius."
    )
    hour: int = Field(
        ..., ge=0, le=23, description="Hour of day (0-23)."
    )
    minute: int = Field(
        ..., ge=0, le=59, description="Minute of hour (0-59)."
    )


class PredictResponse(BaseModel):
    plant: str
    model_used: str
    predicted_ac: float
    base_value: float
    shap_values: dict[str, float]
    explanation: str
    engineered_features: dict[str, float]


# ---------------------------------------------------------------------------
# Feature Helper for Live Inference (Matches Stage 4 Exactly)
# ---------------------------------------------------------------------------
def _build_inference_row(payload: PredictRequest, feature_cols: list[str]) -> tuple[pd.DataFrame, dict]:
    """Compute the exact 7 leak-free engineered features from a POST /predict request."""
    time_of_day = payload.hour + payload.minute / 60.0

    raw_features = {
        "IRRADIATION": float(payload.irradiation),
        "AMBIENT_TEMPERATURE": float(payload.ambient_temperature),
        "MODULE_TEMPERATURE": float(payload.module_temperature),
        "temp_diff": float(payload.module_temperature - payload.ambient_temperature),
        "hour_sin": float(np.sin(2.0 * np.pi * time_of_day / 24.0)),
        "hour_cos": float(np.cos(2.0 * np.pi * time_of_day / 24.0)),
        "irrad_x_temp": float(payload.irradiation * payload.module_temperature),
    }

    # Ensure column order matches Stage 4 training schema strictly.
    ordered_features = {col: round(raw_features[col], 6) for col in feature_cols}
    row_df = pd.DataFrame([{col: raw_features[col] for col in feature_cols}])
    return row_df, ordered_features


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health_check():
    """Verify API status, loaded plants, and active model names."""
    metrics = STATE["metrics"]
    return {
        "status": "ok",
        "loaded_plants": list(STATE["models"].keys()),
        "models": {
            plant_key: metrics["plants"][plant_key]["best_model"]
            for plant_key in STATE["models"]
        },
        "feature_count": len(STATE["features"]),
    }


@app.get("/metrics")
def get_metrics():
    """Return chronological daylight test MAE, RMSE, and R2 for all 4 models per plant."""
    return STATE["metrics"]


@app.get("/anomalies/summary")
def get_anomaly_summary(
    plant: Literal["plant1", "plant2"] = Query(
        "plant1", description="Select 'plant1' or 'plant2'."
    ),
):
    """Return severity breakdown, probable causes, lost kWh/INR, and top 5 inverters."""
    summary = STATE["anomaly_summary"]
    plant_data = summary["plants"].get(plant)
    if plant_data is None:
        raise HTTPException(status_code=404, detail=f"Plant '{plant}' not found.")

    return {
        "plant": plant,
        "disclaimer": summary.get("disclaimer"),
        "config": summary.get("config"),
        **plant_data,
    }


@app.get("/anomalies/records")
def get_anomaly_records(
    plant: Literal["plant1", "plant2"] = Query(
        "plant1", description="Select 'plant1' or 'plant2'."
    ),
    severity: Literal["ALL", "Critical", "Moderate", "Normal"] = Query(
        "ALL", description="Filter by severity tier."
    ),
    inverter: str = Query(
        "ALL", description="Filter by inverter SOURCE_KEY, or 'ALL'."
    ),
    limit: int = Query(
        100, ge=1, le=5000, description="Maximum number of rows to return."
    ),
):
    """Return anomaly records sorted by highest estimated_loss_inr first."""
    df = STATE["anomalies"][plant]

    filtered = df
    if severity != "ALL":
        filtered = filtered[filtered["severity"] == severity]
    if inverter != "ALL":
        filtered = filtered[filtered["SOURCE_KEY"] == inverter]

    total_matching = int(len(filtered))
    page = filtered.head(limit).copy()

    # Convert NaN / inf to Python None so FastAPI serializes them as JSON `null`.
    page = page.replace([np.inf, -np.inf], np.nan)
    records = page.astype(object).where(pd.notna(page), None).to_dict(orient="records")

    return {
        "plant": plant,
        "severity": severity,
        "inverter": inverter,
        "total_matching": total_matching,
        "returned": len(records),
        "records": records,
    }


@app.get("/explain/global")
def get_global_explanation(
    plant: Literal["plant1", "plant2"] = Query(
        "plant1", description="Select 'plant1' or 'plant2'."
    ),
):
    """Return global SHAP feature importance rankings for the requested plant."""
    shap_summary = STATE["shap_summary"]
    plant_data = shap_summary["plants"].get(plant)
    if plant_data is None:
        raise HTTPException(status_code=404, detail=f"Plant '{plant}' not found.")

    return {
        "plant": plant,
        "method": shap_summary.get("method"),
        "features": shap_summary.get("features"),
        "note": shap_summary.get("note"),
        **plant_data,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    """Forecast expected AC_POWER and return a local SHAP explanation."""
    plant_key = payload.plant
    feature_cols = STATE["features"]
    model = STATE["models"][plant_key]
    explainer = STATE["explainers"][plant_key]
    model_name = STATE["metrics"]["plants"][plant_key]["best_model"]

    row_df, ordered_features = _build_inference_row(payload, feature_cols)
    shap_result = explain_single_row(
        model=model,
        row_df=row_df,
        feature_cols=feature_cols,
        explainer=explainer,
    )

    explanation_text = shap_result["explanation"]
    if payload.irradiation == 0.0:
        explanation_text = (
            "IRRADIATION is 0.00 (nighttime), so physical post-processing sets "
            "expected AC_POWER to 0.00 kW regardless of ambient temperature."
        )

    return PredictResponse(
        plant=plant_key,
        model_used=model_name,
        predicted_ac=shap_result["predicted_ac"],
        base_value=shap_result["base_value"],
        shap_values=shap_result["shap_values"],
        explanation=explanation_text,
        engineered_features=ordered_features,
    )

"""
SolarIQ - Stage 4: Machine Learning Model Development

Trains and evaluates leak-free daylight AC_POWER forecasting models separately
for Plant 1 and Plant 2 using a strict chronological 80/20 timestamp split.

Models compared per plant:
  1. Persistence Baseline (plant-level median AC_POWER at t - 24h)
  2. Linear Regression
  3. Random Forest Regressor
  4. XGBoost Regressor

Outputs saved to `models/`:
  - plant1_best_model.joblib
  - plant2_best_model.joblib
  - metrics.json
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor


# ---------------------------------------------------------------------------
# Paths & Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

TARGET_COL = "AC_POWER"

# DESIGN DECISION (Leak-Free Plant-Level Expected Power):
# We intentionally use ONLY weather + cyclical time features (and omit SOURCE_KEY).
# Why?
#   1. If SOURCE_KEY were included, a chronically faulty or offline inverter would
#      teach the model to predict *low* output for that inverter — masking the very
#      underperformance anomaly we want to detect.
#   2. By conditioning strictly on exogenous weather and sun position, the model
#      estimates *ideal expected plant AC_POWER* for any inverter under those exact
#      conditions. Large negative residuals (actual - predicted) then directly flag
#      genuine equipment faults, soiling, or outages.
FEATURE_COLUMNS = [
    "IRRADIATION",
    "AMBIENT_TEMPERATURE",
    "MODULE_TEMPERATURE",
    "temp_diff",
    "hour_sin",
    "hour_cos",
    "irrad_x_temp",
]

# Explicit guardrail to prevent accidental target/peer leakage during future edits.
FORBIDDEN_FEATURES = {
    "AC_POWER",
    "DC_POWER",
    "DAILY_YIELD",
    "TOTAL_YIELD",
    "peer_median_ac",
}

assert set(FEATURE_COLUMNS).isdisjoint(FORBIDDEN_FEATURES), (
    f"Data leakage detected! Forbidden columns in FEATURE_COLUMNS: "
    f"{set(FEATURE_COLUMNS) & FORBIDDEN_FEATURES}"
)

PLANTS = [
    {
        "key": "plant1",
        "label": "Plant 1 (4135001)",
        "input_file": PROCESSED_DIR / "plant1_clean.csv",
        "model_file": MODELS_DIR / "plant1_best_model.joblib",
    },
    {
        "key": "plant2",
        "label": "Plant 2 (4136001)",
        "input_file": PROCESSED_DIR / "plant2_clean.csv",
        "model_file": MODELS_DIR / "plant2_best_model.joblib",
    },
]


# ---------------------------------------------------------------------------
# Feature Engineering
# ---------------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create leak-free cyclical time and physics-inspired interaction features."""
    out = df.copy()
    out["DATE_TIME"] = pd.to_datetime(out["DATE_TIME"])

    # Use continuous time of day (e.g., 13.5 for 13:30) for smooth 15-min curves.
    # Cyclical sin/cos encoding keeps 23:45 and 00:00 adjacent instead of far apart.
    time_of_day = out["DATE_TIME"].dt.hour + out["DATE_TIME"].dt.minute / 60.0
    out["hour_sin"] = np.sin(2.0 * np.pi * time_of_day / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * time_of_day / 24.0)

    # Recompute temp_diff defensively if missing (already added in Stage 3).
    if "temp_diff" not in out.columns:
        out["temp_diff"] = out["MODULE_TEMPERATURE"] - out["AMBIENT_TEMPERATURE"]

    # Interaction term capturing thermal derating at high solar irradiance:
    # PV cell efficiency drops as module temperature rises under strong sunlight.
    out["irrad_x_temp"] = out["IRRADIATION"] * out["MODULE_TEMPERATURE"]

    return out


# ---------------------------------------------------------------------------
# Metrics Helper
# ---------------------------------------------------------------------------
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, total_test_rows: int) -> dict:
    """
    Compute MAE, RMSE, and R2 on daylight test predictions.
      - MAE : Average absolute error in AC_POWER units (maps linearly to Rs loss).
      - RMSE: Penalizes large forecast misses more strongly than MAE.
      - R2  : Fraction of daylight AC_POWER variance explained (higher is better).
    """
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "evaluated_rows": int(len(y_true)),
        "total_test_rows": int(total_test_rows),
    }


# ---------------------------------------------------------------------------
# Persistence Baseline (Previous Day Same 15-Minute Slot)
# ---------------------------------------------------------------------------
def evaluate_persistence_baseline(full_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """
    Predict AC_POWER at timestamp t as the plant-level median AC_POWER at t - 24h.

    Matching by exact timestamp (DATE_TIME + 24h) rather than row-index .shift(96)
    prevents misalignment if any 15-minute intervals are missing in the dataset.
    """
    plant_median_by_ts = (
        full_df.groupby("DATE_TIME")[TARGET_COL]
        .median()
        .sort_index()
    )

    # Shift index forward by 24h so joining on DATE_TIME pulls yesterday's same slot.
    prev_day_lookup = plant_median_by_ts.copy()
    prev_day_lookup.index = prev_day_lookup.index + pd.Timedelta(hours=24)

    y_pred_series = test_df["DATE_TIME"].map(prev_day_lookup)
    valid_mask = y_pred_series.notna()

    missing_count = int((~valid_mask).sum())
    if missing_count > 0:
        print(
            f"  [Persistence note] {missing_count:,} / {len(test_df):,} test rows lacked "
            "an exact t - 24h reading and were excluded from the Persistence metric."
        )

    return compute_metrics(
        y_true=test_df.loc[valid_mask, TARGET_COL].to_numpy(),
        y_pred=y_pred_series.loc[valid_mask].to_numpy(),
        total_test_rows=len(test_df),
    )


# ---------------------------------------------------------------------------
# Model Definitions
# ---------------------------------------------------------------------------
def build_ml_models() -> dict:
    """Instantiate the candidate ML regressors with reproducible random seeds."""
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=12,
            n_jobs=-1,
            random_state=42,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        ),
    }


# ---------------------------------------------------------------------------
# Per-Plant Training & Evaluation Pipeline
# ---------------------------------------------------------------------------
def train_and_evaluate_plant(plant_cfg: dict) -> dict:
    """Load one plant's cleaned data, split chronologically, benchmark models, and save best."""
    label = plant_cfg["label"]
    input_file = plant_cfg["input_file"]
    model_file = plant_cfg["model_file"]

    if not input_file.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {input_file}. Run Stage 3 (src/eda_and_prepare.py) first."
        )

    print("\n" + "=" * 78)
    print(f"TRAINING & EVALUATION: {label}")
    print("=" * 78)

    # Load full cleaned dataset (needed for exact t - 24h persistence lookup)
    full_df = pd.read_csv(input_file)
    full_df = engineer_features(full_df)

    # Filter strictly to daylight rows (IRRADIATION > 0) so nighttime zeros
    # do not artificially inflate R2 or shrink MAE/RMSE.
    daylight_df = full_df[full_df["IRRADIATION"] > 0].copy()
    daylight_df = daylight_df.dropna(subset=FEATURE_COLUMNS + [TARGET_COL])
    daylight_df = daylight_df.sort_values(["DATE_TIME", "SOURCE_KEY"]).reset_index(drop=True)

    # Chronological 80/20 split by UNIQUE TIMESTAMPS (never random shuffle, and never
    # splitting mid-timestamp across sibling inverters).
    unique_ts = np.sort(daylight_df["DATE_TIME"].unique())
    split_idx = int(len(unique_ts) * 0.8)
    train_ts = set(unique_ts[:split_idx])
    test_ts = set(unique_ts[split_idx:])

    train_df = daylight_df[daylight_df["DATE_TIME"].isin(train_ts)].copy()
    test_df = daylight_df[daylight_df["DATE_TIME"].isin(test_ts)].copy()

    # Safety assertions verifying strict temporal ordering and zero overlap
    assert len(train_ts & test_ts) == 0, "Timestamp overlap between train and test!"
    assert train_df["DATE_TIME"].max() < test_df["DATE_TIME"].min(), (
        "Train timestamps must strictly precede test timestamps!"
    )

    print(
        f"Daylight rows -> Total: {len(daylight_df):,} | "
        f"Train: {len(train_df):,} ({len(train_ts):,} timestamps) | "
        f"Test: {len(test_df):,} ({len(test_ts):,} timestamps)"
    )
    print(f"Train range: {train_df['DATE_TIME'].min()}  ->  {train_df['DATE_TIME'].max()}")
    print(f"Test range : {test_df['DATE_TIME'].min()}  ->  {test_df['DATE_TIME'].max()}")

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COL].to_numpy()
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COL].to_numpy()

    results = {}

    # 1. Persistence baseline (rule-based, not trained or saved as .joblib)
    results["Persistence Baseline"] = evaluate_persistence_baseline(full_df, test_df)

    # 2. Candidate ML models
    trained_models = {}
    for model_name, model in build_ml_models().items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        results[model_name] = compute_metrics(y_test, y_pred, total_test_rows=len(test_df))
        trained_models[model_name] = model

    # Select best ML model by lowest RMSE (equivalent to highest R2 on the same test set).
    best_ml_name = min(trained_models.keys(), key=lambda name: results[name]["rmse"])
    best_overall_name = min(results.keys(), key=lambda name: results[name]["rmse"])
    best_model = trained_models[best_ml_name]

    # Save best trained ML model artifact
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_file)

    # Print clean comparison table
    print(f"\nModel Comparison on Daylight Test Set ({label}):")
    print(f"{'Model':<24} {'MAE':>10} {'RMSE':>10} {'R2':>10} {'Eval Rows':>12}")
    print("-" * 70)
    for model_name, m in results.items():
        marker = " *" if model_name == best_ml_name else ""
        print(
            f"{model_name + marker:<24} {m['mae']:>10.2f} {m['rmse']:>10.2f} "
            f"{m['r2']:>10.4f} {m['evaluated_rows']:>12,}"
        )
    print("-" * 70)
    print(f"* Saved best ML model: {best_ml_name} -> {model_file}")
    if best_overall_name != best_ml_name:
        print(
            f"NOTE: {best_overall_name} achieved lower RMSE than {best_ml_name}; "
            "review features/hyperparameters before deployment."
        )

    return {
        "plant_id": int(full_df["PLANT_ID"].iloc[0]),
        "label": label,
        "model_file": str(model_file.relative_to(PROJECT_ROOT).as_posix()),
        "best_model": best_ml_name,
        "best_overall_including_baseline": best_overall_name,
        "best_model_metrics": results[best_ml_name],
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_timestamps": int(len(train_ts)),
        "test_timestamps": int(len(test_ts)),
        "train_date_range": [str(train_df["DATE_TIME"].min()), str(train_df["DATE_TIME"].max())],
        "test_date_range": [str(test_df["DATE_TIME"].min()), str(test_df["DATE_TIME"].max())],
        "results": results,
    }


# ---------------------------------------------------------------------------
# Main Execution
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 78)
    print("SolarIQ - Stage 4: Machine Learning Model Development")
    print("=" * 78)
    print(f"Target variable : {TARGET_COL}")
    print(f"Input features  : {FEATURE_COLUMNS}")
    print(f"Excluded (leak) : {sorted(FORBIDDEN_FEATURES - {TARGET_COL})}")

    plant_summaries = {}
    for plant_cfg in PLANTS:
        plant_summaries[plant_cfg["key"]] = train_and_evaluate_plant(plant_cfg)

    metrics_payload = {
        "target": TARGET_COL,
        "features": FEATURE_COLUMNS,
        "excluded_leakage_columns": sorted(FORBIDDEN_FEATURES - {TARGET_COL}),
        "split_strategy": "chronological 80/20 by unique daylight timestamps (IRRADIATION > 0)",
        "selection_criterion": "lowest RMSE (equivalent to highest R2 on identical test set)",
        "plants": plant_summaries,
    }

    metrics_path = MODELS_DIR / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"\nSaved evaluation summary and feature list -> {metrics_path}")
    print("Stage 4 script finished. No API or dashboard code was created.")


if __name__ == "__main__":
    main()

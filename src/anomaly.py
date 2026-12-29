"""
SolarIQ - Stage 5: Anomaly Detection, Peer-to-Peer Benchmarking & Financial Impact

Loads the cleaned plant datasets and best trained Stage 4 forecasting models to:
  1. Predict expected daylight AC_POWER using strictly leak-free weather/time features.
  2. Compute residuals and peer-to-peer inverter ratios.
  3. Flag performance deviations using two complementary detectors:
       - Domain rule-based thresholds (transparent, deterministic)
       - Isolation Forest (multivariate unsupervised outlier detection)
  4. Assign severity labels ("Normal", "Moderate", "Critical") and plain-English
     probable-cause labels framed strictly as deviations for investigation
     (not confirmed physical hardware faults).
  5. Quantify estimated lost energy (kWh) and revenue impact (INR / Rs).

Outputs saved:
  - data/processed/plant1_anomalies.csv
  - data/processed/plant2_anomalies.csv
  - models/anomaly_summary.json
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


# ---------------------------------------------------------------------------
# Paths & Configurable Domain Thresholds
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
METRICS_FILE = MODELS_DIR / "metrics.json"

# Financial assumptions (configurable)
INTERVAL_HOURS = 0.25          # Each telemetry row represents a 15-minute slot (15/60 h)
TARIFF_INR_PER_KWH = 6.0       # Commercial Indian solar tariff assumption (Rs 6.00 / kWh)

# Safe-division floors (avoid noisy/explosive ratios near sunrise/sunset)
MIN_PRED_FOR_PR = 20.0         # Only compute performance_ratio when predicted_ac > 20
MIN_PEER_FOR_RATIO = 20.0      # Only compute peer_ratio when peer_median_ac > 20

# Rule-based underperformance thresholds
RULE_MIN_PRED_AC = 50.0        # Ignore low-output dusk/dawn intervals
RULE_RESIDUAL_DROP = -150.0    # Large negative gap vs. expected model output
RULE_PEER_RATIO_LOW = 0.75     # Inverter generating < 75% of sibling peer median

# Plain-English probable-cause rule thresholds
CAUSE_DROPOUT_PEER_MIN = 100.0 # Peers actively producing (> 100) while target is 0
CAUSE_PLANT_PEER_OK = 0.85     # Inverter tracks >= 85% of peers -> plant-wide event
CAUSE_HIGH_TEMP_C = 45.0       # High PV module temperature threshold (deg C)
CAUSE_TEMP_RESIDUAL = -75.0    # Moderate shortfall alongside elevated module temp

# Isolation Forest hyperparameters
IFOREST_FEATURES = [
    "residual",
    "peer_diff",
    "MODULE_TEMPERATURE",
    "IRRADIATION",
    "hour_sin",
]
IFOREST_CONTAMINATION = 0.05   # Assume ~5% of daylight records are multivariate outliers
IFOREST_RANDOM_STATE = 42

PLANTS = [
    {
        "key": "plant1",
        "label": "Plant 1 (4135001)",
        "input_file": PROCESSED_DIR / "plant1_clean.csv",
        "output_file": PROCESSED_DIR / "plant1_anomalies.csv",
    },
    {
        "key": "plant2",
        "label": "Plant 2 (4136001)",
        "input_file": PROCESSED_DIR / "plant2_clean.csv",
        "output_file": PROCESSED_DIR / "plant2_anomalies.csv",
    },
]


# ---------------------------------------------------------------------------
# Feature Engineering (Matches Stage 4 Exactly)
# ---------------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute the exact leak-free weather and cyclical time features used in Stage 4."""
    out = df.copy()
    out["DATE_TIME"] = pd.to_datetime(out["DATE_TIME"])

    # Continuous time of day encoded on the unit circle so 23:45 and 00:00 are adjacent.
    time_of_day = out["DATE_TIME"].dt.hour + out["DATE_TIME"].dt.minute / 60.0
    out["hour_sin"] = np.sin(2.0 * np.pi * time_of_day / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * time_of_day / 24.0)

    if "temp_diff" not in out.columns:
        out["temp_diff"] = out["MODULE_TEMPERATURE"] - out["AMBIENT_TEMPERATURE"]

    out["irrad_x_temp"] = out["IRRADIATION"] * out["MODULE_TEMPERATURE"]
    return out


# ---------------------------------------------------------------------------
# Plain-English Diagnostic Rules
# ---------------------------------------------------------------------------
def assign_probable_cause(df: pd.DataFrame) -> np.ndarray:
    """
    Map each flagged anomaly to a human-readable probable cause ordered from
    most specific to general fallback. Normal rows receive a neutral label.

    NOTE: Labels represent probable explanations / deviations for operator
    investigation — never confirmed physical hardware faults.
    """
    is_anom = df["is_anomaly"]

    # Ordered by specificity so exact failure signatures match before broader rules.
    conditions = [
        ~is_anom,
        is_anom & (df["AC_POWER"] == 0) & (df["peer_median_ac"] > CAUSE_DROPOUT_PEER_MIN),
        is_anom & (df["peer_ratio"] < RULE_PEER_RATIO_LOW) & (df["AC_POWER"] > 0),
        is_anom & (df["residual"] < RULE_RESIDUAL_DROP) & (df["peer_ratio"] >= CAUSE_PLANT_PEER_OK),
        is_anom & (df["MODULE_TEMPERATURE"] > CAUSE_HIGH_TEMP_C) & (df["residual"] < CAUSE_TEMP_RESIDUAL),
    ]
    choices = [
        "Normal",
        "Severe Inverter / String Dropout (vs. Peers)",
        "Localized Underperformance (Shading / String Loss)",
        "Plant-Wide Drop (Possible Cloud / Weather Sensor Drift)",
        "Thermal Derating / High Module Temp",
    ]

    return np.select(conditions, choices, default="General Generation Deviation")


# ---------------------------------------------------------------------------
# Per-Plant Anomaly Detection Pipeline
# ---------------------------------------------------------------------------
def analyze_plant(plant_cfg: dict, metrics_meta: dict) -> dict:
    """Run prediction, dual anomaly detection, diagnostics, and INR loss estimation."""
    key = plant_cfg["key"]
    label = plant_cfg["label"]
    input_file = plant_cfg["input_file"]
    output_file = plant_cfg["output_file"]

    plant_meta = metrics_meta["plants"][key]
    feature_cols = metrics_meta["features"]
    excluded_cols = set(metrics_meta.get("excluded_leakage_columns", []))
    model_path = PROJECT_ROOT / plant_meta["model_file"]

    if not input_file.exists():
        raise FileNotFoundError(f"Processed CSV not found: {input_file}")
    if not model_path.exists():
        raise FileNotFoundError(f"Saved model not found: {model_path}")

    # Safety guardrail: ensure Stage 4 feature list has zero leakage columns.
    assert set(feature_cols).isdisjoint(excluded_cols), (
        f"Leakage columns detected in metrics.json features: {set(feature_cols) & excluded_cols}"
    )

    print("\n" + "=" * 78)
    print(f"ANOMALY & FINANCIAL ANALYSIS: {label}")
    print(f"Model: {plant_meta['best_model']} (Test R2 = {plant_meta['best_model_metrics']['r2']:.4f})")
    print("=" * 78)

    # 1. Load cleaned dataset, saved model, and recompute exact Stage 4 features
    df = pd.read_csv(input_file)
    df = engineer_features(df)
    model = joblib.load(model_path)

    # 2. Generate expected AC_POWER across full dataset
    #    - Clip negative predictions to 0 (physical generation cannot be negative).
    #    - Force predicted_ac = 0 whenever IRRADIATION == 0 (no solar input at night).
    raw_preds = model.predict(df[feature_cols])
    df["predicted_ac"] = np.where(
        df["IRRADIATION"] == 0,
        0.0,
        np.clip(raw_preds, a_min=0.0, a_max=None),
    )

    # 3. Filter strictly to daylight rows (IRRADIATION > 0) for anomaly analysis
    daylight = df[df["IRRADIATION"] > 0].copy()
    daylight = daylight.sort_values(["DATE_TIME", "SOURCE_KEY"]).reset_index(drop=True)

    # Residual & peer-benchmark metrics
    # Negative residual -> inverter produced LESS than expected from weather/time model.
    daylight["residual"] = daylight["AC_POWER"] - daylight["predicted_ac"]
    daylight["abs_residual"] = daylight["residual"].abs()

    # Safe divisions prevent near-zero denominators from producing misleading ratios.
    daylight["performance_ratio"] = np.where(
        daylight["predicted_ac"] > MIN_PRED_FOR_PR,
        daylight["AC_POWER"] / daylight["predicted_ac"],
        np.nan,
    )
    daylight["peer_diff"] = daylight["AC_POWER"] - daylight["peer_median_ac"]
    daylight["peer_ratio"] = np.where(
        daylight["peer_median_ac"] > MIN_PEER_FOR_RATIO,
        daylight["AC_POWER"] / daylight["peer_median_ac"],
        np.nan,
    )

    # 4. Dual anomaly detection
    #    (a) Rule-based flag: transparent domain threshold on expected underperformance.
    #        Note: NaN peer_ratio evaluates to False in pandas comparisons (safe).
    daylight["rule_flag"] = (daylight["predicted_ac"] > RULE_MIN_PRED_AC) & (
        (daylight["residual"] < RULE_RESIDUAL_DROP)
        | (daylight["peer_ratio"] < RULE_PEER_RATIO_LOW)
    )

    #    (b) Isolation Forest: catches unusual multivariate combinations across
    #        residuals, peer gap, temperature, irradiance, and time of day.
    iso = IsolationForest(
        contamination=IFOREST_CONTAMINATION,
        random_state=IFOREST_RANDOM_STATE,
    )
    iso_input = daylight[IFOREST_FEATURES]
    daylight["iforest_score"] = iso.fit_predict(iso_input)  # -1 = outlier, 1 = inlier
    daylight["iforest_flag"] = daylight["iforest_score"] == -1
    daylight["iforest_decision_score"] = iso.decision_function(iso_input)

    # Combine both detectors into clear severity tiers:
    #   - Critical : BOTH rule-based AND Isolation Forest flag (highest confidence)
    #   - Moderate : ONLY ONE detector flags (worth monitoring / triaging)
    #   - Normal   : NEITHER detector flags
    both_flag = daylight["rule_flag"] & daylight["iforest_flag"]
    only_one_flag = daylight["rule_flag"] ^ daylight["iforest_flag"]

    daylight["severity"] = np.select(
        [both_flag, only_one_flag],
        ["Critical", "Moderate"],
        default="Normal",
    )
    # is_anomaly is True if flagged by at least one method; filter severity == "Critical"
    # to focus on high-confidence alerts where both detectors agree.
    daylight["is_anomaly"] = daylight["severity"] != "Normal"

    # 5. Plain-English probable-cause diagnosis
    daylight["probable_cause"] = assign_probable_cause(daylight)

    # 6. Financial impact quantification (INR)
    #    Only count energy shortfalls on flagged underperforming anomalies.
    #    Note: For plants with lower model R2 (e.g., Plant 2), treat figures as
    #    *estimated* revenue-at-risk rather than confirmed billing losses.
    shortfall_power = np.where(
        daylight["is_anomaly"],
        np.maximum(0.0, daylight["predicted_ac"] - daylight["AC_POWER"]),
        0.0,
    )
    daylight["lost_kwh"] = shortfall_power * INTERVAL_HOURS
    daylight["estimated_loss_inr"] = daylight["lost_kwh"] * TARIFF_INR_PER_KWH

    # Save annotated dataset
    output_file.parent.mkdir(parents=True, exist_ok=True)
    daylight.to_csv(output_file, index=False)

    # -----------------------------------------------------------------------
    # Build & Print Concise Summary Report
    # -----------------------------------------------------------------------
    total_rows = int(len(daylight))
    severity_counts = daylight["severity"].value_counts()
    normal_cnt = int(severity_counts.get("Normal", 0))
    moderate_cnt = int(severity_counts.get("Moderate", 0))
    critical_cnt = int(severity_counts.get("Critical", 0))
    anom_rows = daylight[daylight["is_anomaly"]]
    critical_rows = daylight[daylight["severity"] == "Critical"]

    total_lost_kwh = float(daylight["lost_kwh"].sum())
    total_loss_inr = float(daylight["estimated_loss_inr"].sum())
    critical_lost_kwh = float(critical_rows["lost_kwh"].sum())
    critical_loss_inr = float(critical_rows["estimated_loss_inr"].sum())

    print(f"Total daylight rows analyzed : {total_rows:,}")
    print(f"Rule-based flags             : {int(daylight['rule_flag'].sum()):,} ({daylight['rule_flag'].mean()*100:.2f}%)")
    print(f"Isolation Forest flags       : {int(daylight['iforest_flag'].sum()):,} ({daylight['iforest_flag'].mean()*100:.2f}%)")
    print("\nSeverity Breakdown:")
    print(f"  Normal   : {normal_cnt:>7,} ({normal_cnt / total_rows * 100:5.2f}%)")
    print(f"  Moderate : {moderate_cnt:>7,} ({moderate_cnt / total_rows * 100:5.2f}%)")
    print(f"  Critical : {critical_cnt:>7,} ({critical_cnt / total_rows * 100:5.2f}%)")

    # Breakdown by probable_cause (anomalies only)
    cause_summary = (
        anom_rows.groupby("probable_cause")
        .agg(
            count=("DATE_TIME", "count"),
            lost_kwh=("lost_kwh", "sum"),
            estimated_loss_inr=("estimated_loss_inr", "sum"),
        )
        .sort_values("count", ascending=False)
        .reset_index()
    )
    cause_summary["pct_of_anomalies"] = (
        cause_summary["count"] / len(anom_rows) * 100.0 if len(anom_rows) else 0.0
    )

    print("\nProbable Cause Breakdown (Flagged Anomalies Only):")
    if len(cause_summary) == 0:
        print("  No anomalies flagged.")
    else:
        for _, row in cause_summary.iterrows():
            print(
                f"  {row['probable_cause']:<55} | {int(row['count']):>5,} "
                f"({row['pct_of_anomalies']:5.1f}%) | Rs {row['estimated_loss_inr']:>12,.2f}"
            )

    # Top 5 inverters by estimated INR loss
    inv_loss = (
        daylight.groupby("SOURCE_KEY")
        .agg(
            anomaly_rows=("is_anomaly", "sum"),
            critical_rows=("severity", lambda s: int((s == "Critical").sum())),
            lost_kwh=("lost_kwh", "sum"),
            estimated_loss_inr=("estimated_loss_inr", "sum"),
        )
        .sort_values("estimated_loss_inr", ascending=False)
        .head(5)
        .reset_index()
    )

    print("\nTop 5 Inverters by Estimated Revenue Loss (INR):")
    print(f"  {'SOURCE_KEY':<18} {'Anom':>7} {'Crit':>7} {'Lost kWh':>12} {'Est. Loss (Rs)':>16}")
    print("  " + "-" * 64)
    for _, row in inv_loss.iterrows():
        print(
            f"  {row['SOURCE_KEY']:<18} {int(row['anomaly_rows']):>7,} "
            f"{int(row['critical_rows']):>7,} {row['lost_kwh']:>12,.2f} "
            f"{row['estimated_loss_inr']:>16,.2f}"
        )

    print(
        f"\nEstimated Impact (All Flagged Anomalies) : "
        f"{total_lost_kwh:,.2f} kWh | Rs {total_loss_inr:,.2f}"
    )
    print(
        f"Estimated Impact (Critical Only)         : "
        f"{critical_lost_kwh:,.2f} kWh | Rs {critical_loss_inr:,.2f}"
    )
    print(f"Saved annotated CSV -> {output_file}")

    return {
        "plant_id": int(plant_meta["plant_id"]),
        "label": label,
        "model_used": plant_meta["best_model"],
        "model_test_r2": float(plant_meta["best_model_metrics"]["r2"]),
        "output_file": str(output_file.relative_to(PROJECT_ROOT).as_posix()),
        "total_daylight_rows": total_rows,
        "severity_counts": {
            "Normal": normal_cnt,
            "Moderate": moderate_cnt,
            "Critical": critical_cnt,
        },
        "severity_pct": {
            "Normal": round(normal_cnt / total_rows * 100.0, 2),
            "Moderate": round(moderate_cnt / total_rows * 100.0, 2),
            "Critical": round(critical_cnt / total_rows * 100.0, 2),
        },
        "detector_flags": {
            "rule_flag_count": int(daylight["rule_flag"].sum()),
            "iforest_flag_count": int(daylight["iforest_flag"].sum()),
        },
        "financial_impact": {
            "tariff_inr_per_kwh": TARIFF_INR_PER_KWH,
            "interval_hours": INTERVAL_HOURS,
            "all_anomalies_lost_kwh": round(total_lost_kwh, 2),
            "all_anomalies_estimated_loss_inr": round(total_loss_inr, 2),
            "critical_only_lost_kwh": round(critical_lost_kwh, 2),
            "critical_only_estimated_loss_inr": round(critical_loss_inr, 2),
        },
        "probable_cause_breakdown": [
            {
                "probable_cause": str(r["probable_cause"]),
                "count": int(r["count"]),
                "pct_of_anomalies": round(float(r["pct_of_anomalies"]), 2),
                "lost_kwh": round(float(r["lost_kwh"]), 2),
                "estimated_loss_inr": round(float(r["estimated_loss_inr"]), 2),
            }
            for _, r in cause_summary.iterrows()
        ],
        "top_5_inverters_by_loss": [
            {
                "source_key": str(r["SOURCE_KEY"]),
                "anomaly_rows": int(r["anomaly_rows"]),
                "critical_rows": int(r["critical_rows"]),
                "lost_kwh": round(float(r["lost_kwh"]), 2),
                "estimated_loss_inr": round(float(r["estimated_loss_inr"]), 2),
            }
            for _, r in inv_loss.iterrows()
        ],
    }


# ---------------------------------------------------------------------------
# Main Execution
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 78)
    print("SolarIQ - Stage 5: Anomaly Detection, Peer Benchmarking & Financial Impact")
    print("=" * 78)
    print(f"Tariff assumption: Rs {TARIFF_INR_PER_KWH:.2f} / kWh | Interval: {INTERVAL_HOURS} h (15 min)")
    print("Disclaimer: Alerts indicate probable deviations for investigation, not confirmed hardware faults.")

    if not METRICS_FILE.exists():
        raise FileNotFoundError(f"Missing metrics metadata: {METRICS_FILE}. Run Stage 4 first.")

    with METRICS_FILE.open("r", encoding="utf-8") as f:
        metrics_meta = json.load(f)

    summary = {
        "disclaimer": (
            "Anomaly flags and probable_cause labels indicate performance deviations "
            "for operator investigation, not confirmed physical hardware faults. "
            "Estimated INR values depend on model accuracy and the assumed tariff."
        ),
        "config": {
            "interval_hours": INTERVAL_HOURS,
            "tariff_inr_per_kwh": TARIFF_INR_PER_KWH,
            "min_pred_for_pr": MIN_PRED_FOR_PR,
            "min_peer_for_ratio": MIN_PEER_FOR_RATIO,
            "rule_min_pred_ac": RULE_MIN_PRED_AC,
            "rule_residual_drop": RULE_RESIDUAL_DROP,
            "rule_peer_ratio_low": RULE_PEER_RATIO_LOW,
            "iforest_features": IFOREST_FEATURES,
            "iforest_contamination": IFOREST_CONTAMINATION,
            "iforest_random_state": IFOREST_RANDOM_STATE,
        },
        "plants": {},
    }

    for plant_cfg in PLANTS:
        summary["plants"][plant_cfg["key"]] = analyze_plant(plant_cfg, metrics_meta)

    summary_path = MODELS_DIR / "anomaly_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved anomaly summary JSON -> {summary_path}")
    print("Stage 5 script finished. No API or dashboard code was created.")


if __name__ == "__main__":
    main()

"""
SolarIQ - Stage 6: Explainable AI (XAI) using SHAP

Loads the saved Stage 4 XGBoost models, exact feature list from `models/metrics.json`,
and Stage 5 annotated anomaly datasets to:
  1. Compute global SHAP feature importance (mean |SHAP| per feature) using
     `shap.TreeExplainer` on a reproducible sample of 2,000 daylight rows.
  2. Save global rankings and sample local explanations to `models/shap_summary.json`.
  3. Provide a reusable `explain_single_row(model, row_df, feature_cols)` helper
     that returns base_value, predicted_ac, per-feature SHAP values, and a
     plain-English 1-2 sentence explanation (ready for Stage 7 API/dashboard reuse).
  4. Generate clean horizontal SHAP bar plots saved to `data/processed/shap_plots/`.
  5. Print global rankings and 1 real Critical anomaly example per plant.
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib

# Non-interactive backend so PNG plots render cleanly without opening a GUI window.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap


# ---------------------------------------------------------------------------
# Paths & Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PLOTS_DIR = PROCESSED_DIR / "shap_plots"
MODELS_DIR = PROJECT_ROOT / "models"
METRICS_FILE = MODELS_DIR / "metrics.json"
SHAP_SUMMARY_FILE = MODELS_DIR / "shap_summary.json"

SAMPLE_SIZE = 2000
RANDOM_STATE = 42

PLANTS = [
    {
        "key": "plant1",
        "label": "Plant 1 (4135001)",
        "anomalies_file": PROCESSED_DIR / "plant1_anomalies.csv",
        "plot_file": PLOTS_DIR / "plant1_shap_bar.png",
    },
    {
        "key": "plant2",
        "label": "Plant 2 (4136001)",
        "anomalies_file": PROCESSED_DIR / "plant2_anomalies.csv",
        "plot_file": PLOTS_DIR / "plant2_shap_bar.png",
    },
]


# ---------------------------------------------------------------------------
# Reusable Local Explanation Helper
# ---------------------------------------------------------------------------
def _build_plain_english_explanation(
    feature_values: dict,
    shap_values: dict,
    base_value: float,
    predicted_ac: float,
) -> str:
    """Turn per-feature SHAP contributions into a crisp 2-sentence explanation."""
    positives = sorted(
        ((k, v) for k, v in shap_values.items() if v > 0),
        key=lambda item: item[1],
        reverse=True,
    )
    negatives = sorted(
        ((k, v) for k, v in shap_values.items() if v < 0),
        key=lambda item: item[1],
    )

    if positives and negatives:
        pos_feat, pos_val = positives[0]
        neg_feat, neg_val = negatives[0]
        sentence_1 = (
            f"{pos_feat} ({feature_values[pos_feat]:.2f}) pushed expected power up by "
            f"+{pos_val:.2f} kW, while {neg_feat} ({feature_values[neg_feat]:.2f}) "
            f"pulled it down by {neg_val:.2f} kW."
        )
    elif positives:
        pos_feat, pos_val = positives[0]
        sentence_1 = (
            f"{pos_feat} ({feature_values[pos_feat]:.2f}) was the top positive driver, "
            f"increasing expected power by +{pos_val:.2f} kW."
        )
    elif negatives:
        neg_feat, neg_val = negatives[0]
        sentence_1 = (
            f"{neg_feat} ({feature_values[neg_feat]:.2f}) was the top negative driver, "
            f"reducing expected power by {neg_val:.2f} kW."
        )
    else:
        sentence_1 = "All features had near-zero deviation from the baseline average."

    sentence_2 = (
        f"Starting from the baseline average of {base_value:.2f} kW, "
        f"the model expects {predicted_ac:.2f} kW under these conditions."
    )
    return f"{sentence_1} {sentence_2}"


def explain_single_row(
    model,
    row_df: pd.DataFrame,
    feature_cols: list[str],
    explainer: shap.TreeExplainer | None = None,
) -> dict:
    """
    Explain a single prediction using SHAP TreeExplainer.

    Parameters
    ----------
    model : fitted tree-based model (e.g., XGBRegressor)
        Saved model loaded via joblib.
    row_df : pd.DataFrame
        Single-row DataFrame containing at least `feature_cols`.
    feature_cols : list[str]
        Exact ordered feature list from `models/metrics.json`.
    explainer : shap.TreeExplainer, optional
        Pre-built explainer to reuse across calls (recommended in APIs).

    Returns
    -------
    dict with keys:
        - base_value: average model output across training background (E[f(X)])
        - predicted_ac: model prediction clipped at >= 0 (and 0 if IRRADIATION == 0)
        - shap_values: dict mapping feature name -> signed SHAP contribution (kW)
        - explanation: 2-sentence plain-English summary of top positive/negative drivers
    """
    if len(row_df) != 1:
        raise ValueError(f"row_df must contain exactly 1 row, got {len(row_df)}.")

    X_row = row_df[feature_cols]

    # Reuse explainer if supplied; otherwise build a TreeExplainer for this model.
    if explainer is None:
        explainer = shap.TreeExplainer(model)

    # ravel() handles both scalar and 1-element array forms across SHAP/XGBoost versions.
    base_value = float(np.ravel(explainer.expected_value)[0])
    shap_row = np.ravel(explainer.shap_values(X_row))

    # Predict expected AC_POWER using the same physical clipping rules as Stage 5.
    raw_pred = float(model.predict(X_row)[0])
    irrad = float(X_row["IRRADIATION"].iloc[0]) if "IRRADIATION" in X_row.columns else 1.0
    predicted_ac = 0.0 if irrad == 0 else max(0.0, raw_pred)

    # Additivity identity in TreeSHAP: base_value + sum(shap_values) ~= raw_pred.
    shap_dict = {
        col: round(float(val), 4) for col, val in zip(feature_cols, shap_row)
    }
    feature_values = {
        col: float(X_row[col].iloc[0]) for col in feature_cols
    }

    explanation_text = _build_plain_english_explanation(
        feature_values=feature_values,
        shap_values=shap_dict,
        base_value=base_value,
        predicted_ac=predicted_ac,
    )

    return {
        "base_value": round(base_value, 4),
        "predicted_ac": round(predicted_ac, 4),
        "shap_values": shap_dict,
        "explanation": explanation_text,
    }


# ---------------------------------------------------------------------------
# Plotting Helper
# ---------------------------------------------------------------------------
def save_shap_bar_plot(
    importance_df: pd.DataFrame,
    title: str,
    output_path: Path,
) -> None:
    """Save a clean horizontal bar chart of mean |SHAP| feature importance."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Reverse order so the most important feature appears at the top.
    plot_df = importance_df.iloc[::-1].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bars = ax.barh(
        plot_df["feature"],
        plot_df["mean_abs_shap"],
        color="#1f77b4",
        edgecolor="#134b73",
        height=0.62,
    )

    # Label each bar directly with mean |SHAP| (kW) and % share for quick readability.
    max_val = float(plot_df["mean_abs_shap"].max()) if len(plot_df) else 1.0
    for bar, (_, row) in zip(bars, plot_df.iterrows()):
        width = bar.get_width()
        ax.text(
            width + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{row['mean_abs_shap']:.2f} kW ({row['pct_share']:.1f}%)",
            va="center",
            ha="left",
            fontsize=9,
            color="#222222",
        )

    ax.set_xlim(0, max_val * 1.32)
    ax.set_xlabel("Mean |SHAP Value| (avg. absolute impact on predicted AC_POWER)")
    ax.set_title(title, fontsize=11, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Per-Plant Global & Local SHAP Analysis
# ---------------------------------------------------------------------------
def analyze_plant(plant_cfg: dict, metrics_meta: dict) -> dict:
    """Compute global SHAP importance, plot it, and explain 1 Critical anomaly example."""
    key = plant_cfg["key"]
    label = plant_cfg["label"]
    anomalies_file = plant_cfg["anomalies_file"]
    plot_file = plant_cfg["plot_file"]

    plant_meta = metrics_meta["plants"][key]
    feature_cols = metrics_meta["features"]
    model_path = PROJECT_ROOT / plant_meta["model_file"]

    if not anomalies_file.exists():
        raise FileNotFoundError(f"Anomaly CSV not found: {anomalies_file}. Run Stage 5 first.")
    if not model_path.exists():
        raise FileNotFoundError(f"Saved model not found: {model_path}. Run Stage 4 first.")

    print("\n" + "=" * 78)
    print(f"SHAP EXPLAINABILITY: {label} ({plant_meta['best_model']})")
    print("=" * 78)

    model = joblib.load(model_path)
    df = pd.read_csv(anomalies_file)

    # Confirm exact Stage 4 feature columns are present and have no missing values.
    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected feature columns in {anomalies_file}: {missing_cols}")

    daylight_df = df[df["IRRADIATION"] > 0].dropna(subset=feature_cols).copy()
    n_sample = min(SAMPLE_SIZE, len(daylight_df))
    sample_df = daylight_df.sample(n=n_sample, random_state=RANDOM_STATE)
    X_sample = sample_df[feature_cols]

    # Build TreeExplainer once per plant (exact, fast Shapley values for tree ensembles).
    explainer = shap.TreeExplainer(model)
    base_value = float(np.ravel(explainer.expected_value)[0])
    shap_matrix = explainer.shap_values(X_sample)

    # Global importance = mean absolute SHAP value across the daylight sample.
    mean_abs_shap = np.abs(shap_matrix).mean(axis=0)
    total_importance = float(mean_abs_shap.sum())

    importance_df = (
        pd.DataFrame(
            {
                "feature": feature_cols,
                "mean_abs_shap": mean_abs_shap,
                "pct_share": (mean_abs_shap / total_importance * 100.0) if total_importance > 0 else 0.0,
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    # Print global importance table
    print(f"Sample size: {n_sample:,} random daylight rows (random_state={RANDOM_STATE})")
    print(f"Model base value (E[f(X)]): {base_value:.2f} kW")
    print("\nGlobal SHAP Feature Importance:")
    print(f"  {'Rank':<6} {'Feature':<22} {'Mean |SHAP| (kW)':>18} {'Share (%)':>12}")
    print("  " + "-" * 60)
    for idx, row in importance_df.iterrows():
        print(
            f"  {idx + 1:<6} {row['feature']:<22} "
            f"{row['mean_abs_shap']:>18.4f} {row['pct_share']:>11.2f}%"
        )

    # Save static horizontal bar plot
    plot_title = f"{label} — Global SHAP Feature Importance ({plant_meta['best_model']}, n={n_sample:,})"
    save_shap_bar_plot(importance_df, plot_title, plot_file)
    print(f"\nSaved SHAP bar plot -> {plot_file}")

    # Pick 1 real Critical anomaly example (highest estimated INR loss for clear insight)
    critical_df = daylight_df[daylight_df["severity"] == "Critical"]
    if len(critical_df) > 0:
        example_row = critical_df.sort_values("estimated_loss_inr", ascending=False).head(1)
    else:
        example_row = daylight_df[daylight_df["is_anomaly"]].head(1)

    local_result = explain_single_row(model, example_row, feature_cols, explainer=explainer)
    rec = example_row.iloc[0]

    print("\nSample Critical Anomaly — Local SHAP Explanation:")
    print(f"  Timestamp          : {rec['DATE_TIME']}")
    print(f"  Inverter           : {rec['SOURCE_KEY']}")
    print(f"  Severity / Cause   : {rec['severity']} | {rec['probable_cause']}")
    print(
        f"  Actual / Predicted : {rec['AC_POWER']:.2f} / {local_result['predicted_ac']:.2f} kW "
        f"(Residual: {rec['residual']:.2f} kW | Peer Median: {rec['peer_median_ac']:.2f} kW)"
    )
    print(f"  Est. Financial Loss: Rs {rec['estimated_loss_inr']:.2f} ({rec['lost_kwh']:.2f} kWh)")
    print(f"  Base Value         : {local_result['base_value']:.2f} kW")
    print("  Per-feature SHAP contributions (sorted by |impact|):")
    for feat, val in sorted(
        local_result["shap_values"].items(), key=lambda item: abs(item[1]), reverse=True
    ):
        print(f"    {feat:<22}: {val:>+10.2f} kW")
    print(f"\n  Plain-English Explanation:")
    print(f"    {local_result['explanation']}")

    return {
        "plant_id": int(plant_meta["plant_id"]),
        "label": label,
        "model_used": plant_meta["best_model"],
        "sample_size": int(n_sample),
        "base_value": round(base_value, 4),
        "plot_file": str(plot_file.relative_to(PROJECT_ROOT).as_posix()),
        "global_feature_importance": [
            {
                "rank": int(idx + 1),
                "feature": str(r["feature"]),
                "mean_abs_shap": round(float(r["mean_abs_shap"]), 4),
                "pct_share": round(float(r["pct_share"]), 2),
            }
            for idx, r in importance_df.iterrows()
        ],
        "sample_critical_anomaly": {
            "date_time": str(rec["DATE_TIME"]),
            "source_key": str(rec["SOURCE_KEY"]),
            "severity": str(rec["severity"]),
            "probable_cause": str(rec["probable_cause"]),
            "actual_ac": round(float(rec["AC_POWER"]), 2),
            "peer_median_ac": round(float(rec["peer_median_ac"]), 2),
            "residual": round(float(rec["residual"]), 2),
            "estimated_loss_inr": round(float(rec["estimated_loss_inr"]), 2),
            **local_result,
        },
    }


# ---------------------------------------------------------------------------
# Main Execution
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 78)
    print("SolarIQ - Stage 6: Explainable AI (SHAP)")
    print("=" * 78)

    if not METRICS_FILE.exists():
        raise FileNotFoundError(f"Missing metrics metadata: {METRICS_FILE}. Run Stage 4 first.")

    with METRICS_FILE.open("r", encoding="utf-8") as f:
        metrics_meta = json.load(f)

    summary = {
        "method": "shap.TreeExplainer",
        "features": metrics_meta["features"],
        "sample_size_per_plant": SAMPLE_SIZE,
        "random_state": RANDOM_STATE,
        "note": (
            "SHAP explains why the forecasting model predicted `predicted_ac` "
            "(expected generation under the weather/time inputs). Combined with "
            "Stage 5 residuals and peer benchmarking, it helps operators verify "
            "whether an alert reflects weather conditions or a localized deviation."
        ),
        "plants": {},
    }

    for plant_cfg in PLANTS:
        summary["plants"][plant_cfg["key"]] = analyze_plant(plant_cfg, metrics_meta)

    with SHAP_SUMMARY_FILE.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved global SHAP summary JSON -> {SHAP_SUMMARY_FILE}")
    print("Stage 6 script finished. No API or dashboard code was created.")


if __name__ == "__main__":
    main()

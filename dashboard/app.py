"""
SolarIQ - Stage 8: Interactive Streamlit Dashboard

Connects strictly to the SolarIQ FastAPI backend (http://127.0.0.1:8000) to render:
  1. Overview & Alerts (KPIs, loss by probable cause, top 5 inverters, records table)
  2. Model Performance (chronological daylight test MAE, RMSE, R2 comparison)
  3. Explainable AI / SHAP (interactive global mean |SHAP| feature importance)
  4. Live Predictor & SHAP Explanation (POST /predict form + waterfall breakdown)

Uses only Python's standard library (`urllib`) for HTTP calls so no extra packages
are required beyond `requirements.txt`.
"""

import json
import urllib.error
import urllib.parse
import urllib.request
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
API_BASE_URL = "http://127.0.0.1:8000"
API_TIMEOUT_SEC = 10

PLANT_OPTIONS = {
    "Plant 1 (4135001)": "plant1",
    "Plant 2 (4136001)": "plant2",
}
SEVERITY_OPTIONS = ["ALL", "Critical", "Moderate", "Normal"]
DISPLAY_RECORD_LIMIT = 200


# ---------------------------------------------------------------------------
# Page Setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SolarIQ — Solar Analytics & Anomaly Detection",
    page_icon="☀️",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Minimal HTTP Client Helpers (stdlib urllib -> zero extra dependencies)
# ---------------------------------------------------------------------------
def api_get(path: str, params: dict | None = None) -> tuple[dict | None, str | None]:
    """Send a GET request to the FastAPI backend and return (json_data, error)."""
    url = f"{API_BASE_URL}{path}"
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"

    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=API_TIMEOUT_SEC) as resp:
            return json.loads(resp.read().decode("utf-8")), None
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        return None, f"HTTP {exc.code} on {path}: {detail}"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return None, f"Cannot reach FastAPI backend at {API_BASE_URL} ({exc})."


def api_post(path: str, payload: dict) -> tuple[dict | None, str | None]:
    """Send a JSON POST request to the FastAPI backend and return (json_data, error)."""
    url = f"{API_BASE_URL}{path}"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=API_TIMEOUT_SEC) as resp:
            return json.loads(resp.read().decode("utf-8")), None
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        return None, f"HTTP {exc.code} on {path}: {detail}"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return None, f"Cannot reach FastAPI backend at {API_BASE_URL} ({exc})."


# ---------------------------------------------------------------------------
# Sidebar Controls & API Health Badge
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("☀️ SolarIQ")
    st.caption("Solar Analytics & Anomaly Detection")
    st.divider()

    selected_plant_label = st.selectbox(
        "Select Solar Plant",
        options=list(PLANT_OPTIONS.keys()),
        index=0,
    )
    plant_key = PLANT_OPTIONS[selected_plant_label]

    selected_severity = st.selectbox(
        "Alert Severity Filter",
        options=SEVERITY_OPTIONS,
        index=0,
        help="Applies to the anomaly records table in Overview & Alerts.",
    )

    st.divider()
    st.subheader("Backend API Status")
    health_data, health_err = api_get("/health")
    if health_data and health_data.get("status") == "ok":
        active_model = health_data.get("models", {}).get(plant_key, "Loaded")
        st.success(f"Online · Active model: {active_model}")
    else:
        st.error("Offline · FastAPI unreachable")

    st.caption(f"Endpoint: `{API_BASE_URL}`")
    st.divider()
    st.info(
        "Alerts indicate probable performance deviations for investigation, "
        "not confirmed hardware faults."
    )


# ---------------------------------------------------------------------------
# Main Header & Offline Guard
# ---------------------------------------------------------------------------
st.title("SolarIQ — Solar Analytics & Anomaly Detection")
st.caption(
    f"Monitoring **{selected_plant_label}** · Forecasting, Peer-to-Peer Benchmarking, "
    "Financial Impact (₹), and SHAP Explainability"
)

if health_err:
    st.warning(
        f"**FastAPI backend is not running.** {health_err}\n\n"
        "Start it in a separate terminal from the `SolarIQ/` root folder:\n"
        "```powershell\n"
        "uvicorn api.main:app --reload\n"
        "```"
    )
    st.stop()


# ---------------------------------------------------------------------------
# Tab Definitions
# ---------------------------------------------------------------------------
tab_overview, tab_models, tab_shap, tab_predict = st.tabs(
    [
        "Overview & Alerts",
        "Model Performance",
        "Explainable AI (SHAP)",
        "Live Predictor & SHAP",
    ]
)


# ---------------------------------------------------------------------------
# TAB 1: Overview & Alerts
# ---------------------------------------------------------------------------
with tab_overview:
    summary_data, summary_err = api_get("/anomalies/summary", {"plant": plant_key})
    records_data, records_err = api_get(
        "/anomalies/records",
        {
            "plant": plant_key,
            "severity": selected_severity,
            "inverter": "ALL",
            "limit": DISPLAY_RECORD_LIMIT,
        },
    )

    if summary_err:
        st.error(summary_err)
    elif summary_data:
        sev_counts = summary_data["severity_counts"]
        sev_pct = summary_data["severity_pct"]
        fin = summary_data["financial_impact"]
        tariff = fin["tariff_inr_per_kwh"]

        # KPI Metric Cards
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Daylight Rows", f"{summary_data['total_daylight_rows']:,}")
        col2.metric(
            "Critical Alerts",
            f"{sev_counts['Critical']:,}",
            f"{sev_pct['Critical']:.2f}% of daylight",
            delta_color="off",
        )
        col3.metric(
            "Moderate Alerts",
            f"{sev_counts['Moderate']:,}",
            f"{sev_pct['Moderate']:.2f}% of daylight",
            delta_color="off",
        )
        col4.metric(
            "Est. Lost Energy",
            f"{fin['all_anomalies_lost_kwh']:,.0f} kWh",
            f"Critical: {fin['critical_only_lost_kwh']:,.0f} kWh",
            delta_color="off",
        )
        col5.metric(
            f"Est. Revenue Loss (₹{tariff:.0f}/kWh)",
            f"₹{fin['all_anomalies_estimated_loss_inr']:,.0f}",
            f"Critical: ₹{fin['critical_only_estimated_loss_inr']:,.0f}",
            delta_color="off",
        )

        st.divider()

        # Side-by-side Plotly Bar Charts
        left_col, right_col = st.columns(2)

        with left_col:
            cause_df = pd.DataFrame(summary_data["probable_cause_breakdown"])
            if not cause_df.empty:
                cause_df = cause_df.sort_values("estimated_loss_inr", ascending=True)
                fig_cause = px.bar(
                    cause_df,
                    x="estimated_loss_inr",
                    y="probable_cause",
                    orientation="h",
                    title="Estimated Revenue Loss (₹) by Probable Cause",
                    labels={
                        "estimated_loss_inr": "Estimated Loss (₹)",
                        "probable_cause": "",
                    },
                    hover_data={"count": ":,", "lost_kwh": ":,.2f", "pct_of_anomalies": ":.1f"},
                    color_discrete_sequence=["#d95f02"],
                )
                fig_cause.update_layout(height=390, margin=dict(l=10, r=20, t=50, b=40))
                fig_cause.update_traces(
                    texttemplate="₹%{x:,.0f}", textposition="outside"
                )
                max_cause = float(cause_df["estimated_loss_inr"].max())
                fig_cause.update_xaxes(range=[0, max_cause * 1.25])
                st.plotly_chart(fig_cause, use_container_width=True)
            else:
                st.info("No probable-cause loss data available.")

        with right_col:
            inv_df = pd.DataFrame(summary_data["top_5_inverters_by_loss"])
            if not inv_df.empty:
                inv_df = inv_df.sort_values("estimated_loss_inr", ascending=False)
                fig_inv = px.bar(
                    inv_df,
                    x="source_key",
                    y="estimated_loss_inr",
                    title="Top 5 Inverters by Estimated Revenue Loss (₹)",
                    labels={
                        "source_key": "Inverter (SOURCE_KEY)",
                        "estimated_loss_inr": "Estimated Loss (₹)",
                    },
                    hover_data={"anomaly_rows": ":,", "critical_rows": ":,", "lost_kwh": ":,.2f"},
                    color_discrete_sequence=["#1f77b4"],
                )
                fig_inv.update_layout(height=390, margin=dict(l=10, r=20, t=50, b=40))
                fig_inv.update_traces(
                    texttemplate="₹%{y:,.0f}", textposition="outside"
                )
                max_inv = float(inv_df["estimated_loss_inr"].max())
                fig_inv.update_yaxes(range=[0, max_inv * 1.2])
                st.plotly_chart(fig_inv, use_container_width=True)
            else:
                st.info("No inverter loss data available.")

    # Filtered Anomaly Records Table
    st.subheader(f"Top Anomalous Intervals — Severity: `{selected_severity}`")
    if records_err:
        st.error(records_err)
    elif records_data:
        st.caption(
            f"Showing **{records_data['returned']:,}** of **{records_data['total_matching']:,}** "
            "matching rows (sorted by highest estimated ₹ loss first)."
        )
        rows = records_data["records"]
        if rows:
            rec_df = pd.DataFrame(rows)
            preferred_cols = [
                "DATE_TIME",
                "SOURCE_KEY",
                "severity",
                "probable_cause",
                "AC_POWER",
                "predicted_ac",
                "residual",
                "peer_median_ac",
                "peer_ratio",
                "lost_kwh",
                "estimated_loss_inr",
            ]
            cols = [c for c in preferred_cols if c in rec_df.columns]
            display_df = rec_df[cols].rename(
                columns={
                    "DATE_TIME": "Timestamp",
                    "SOURCE_KEY": "Inverter",
                    "severity": "Severity",
                    "probable_cause": "Probable Cause",
                    "AC_POWER": "Actual AC (kW)",
                    "predicted_ac": "Predicted AC (kW)",
                    "residual": "Residual (kW)",
                    "peer_median_ac": "Peer Median (kW)",
                    "peer_ratio": "Peer Ratio",
                    "lost_kwh": "Lost kWh",
                    "estimated_loss_inr": "Est. Loss (₹)",
                }
            )
            st.dataframe(display_df, use_container_width=True, hide_index=True)
        else:
            st.info("No records match the selected filters.")


# ---------------------------------------------------------------------------
# TAB 2: Model Performance
# ---------------------------------------------------------------------------
with tab_models:
    metrics_data, metrics_err = api_get("/metrics")
    if metrics_err:
        st.error(metrics_err)
    elif metrics_data:
        plant_metrics = metrics_data["plants"][plant_key]
        best_model = plant_metrics["best_model"]
        st.subheader(f"Chronological Daylight Test Results — {selected_plant_label}")
        st.caption(
            f"Split: **{metrics_data['split_strategy']}** · "
            f"Train: **{plant_metrics['train_rows']:,}** rows | "
            f"Test: **{plant_metrics['test_rows']:,}** rows · "
            f"Selected model: **{best_model}**"
        )

        # Build comparison table across all 4 models
        perf_rows = []
        for model_name, vals in plant_metrics["results"].items():
            perf_rows.append(
                {
                    "Model": f"{model_name} (Best)" if model_name == best_model else model_name,
                    "ModelKey": model_name,
                    "MAE": vals["mae"],
                    "RMSE": vals["rmse"],
                    "R²": vals["r2"],
                    "Eval Rows": vals["evaluated_rows"],
                }
            )
        perf_df = pd.DataFrame(perf_rows)

        st.dataframe(
            perf_df[["Model", "MAE", "RMSE", "R²", "Eval Rows"]],
            use_container_width=True,
            hide_index=True,
        )

        # Two charts so R2 (scale ~0-1) is not visually squashed next to MAE/RMSE (scale ~0-300)
        chart_l, chart_r = st.columns(2)
        with chart_l:
            err_melt = perf_df.melt(
                id_vars=["ModelKey"],
                value_vars=["MAE", "RMSE"],
                var_name="Metric",
                value_name="Error",
            )
            fig_err = px.bar(
                err_melt,
                x="ModelKey",
                y="Error",
                color="Metric",
                barmode="group",
                title="Forecast Error (MAE & RMSE — Lower is Better)",
                labels={"ModelKey": "Model", "Error": "Error (AC_POWER units)"},
                color_discrete_map={"MAE": "#2ca02c", "RMSE": "#1f77b4"},
            )
            fig_err.update_layout(height=380, margin=dict(l=10, r=20, t=50, b=40))
            st.plotly_chart(fig_err, use_container_width=True)

        with chart_r:
            fig_r2 = px.bar(
                perf_df,
                x="ModelKey",
                y="R²",
                title="Daylight R² Score (Higher is Better)",
                labels={"ModelKey": "Model", "R²": "R² Score"},
                color="ModelKey",
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            fig_r2.update_layout(
                height=380,
                showlegend=False,
                margin=dict(l=10, r=20, t=50, b=40),
            )
            fig_r2.update_traces(texttemplate="%{y:.4f}", textposition="outside")
            y_min = min(0.0, float(perf_df["R²"].min()) - 0.1)
            fig_r2.update_yaxes(range=[y_min, 1.12])
            st.plotly_chart(fig_r2, use_container_width=True)

        # Interview-ready explanatory callout comparing Plant 1 vs Plant 2
        st.info(
            "**Why is Plant 1 R² ~0.96 while Plant 2 R² is ~0.54?**\n\n"
            "Both plants use the exact same leak-free weather + time features (with no `SOURCE_KEY`), "
            "meaning models learn *ideal expected generation* from sunlight and temperature. "
            "Plant 1 operates consistently, so weather explains ~96% of variance. "
            "Plant 2 experiences frequent daytime inverter dropouts/outages (~17.3% of daylight rows "
            "show zero or sharply curtailed output even when irradiance is strong). "
            "Because those unmodeled equipment dropouts cannot be predicted from weather alone, "
            "Plant 2's test R² naturally sits around ~0.54—and those large residuals are the exact "
            "signal our anomaly detector flags!"
        )


# ---------------------------------------------------------------------------
# TAB 3: Explainable AI (SHAP)
# ---------------------------------------------------------------------------
with tab_shap:
    shap_data, shap_err = api_get("/explain/global", {"plant": plant_key})
    if shap_err:
        st.error(shap_err)
    elif shap_data:
        st.subheader(f"Global SHAP Feature Importance — {selected_plant_label}")
        st.caption(
            f"Method: **{shap_data['method']}** · Model: **{shap_data['model_used']}** · "
            f"Sample: **{shap_data['sample_size']:,}** daylight rows · "
            f"Baseline E[f(X)]: **{shap_data['base_value']:.2f} kW**"
        )

        imp_df = pd.DataFrame(shap_data["global_feature_importance"])
        if not imp_df.empty:
            # Sort ascending so the highest-ranked feature renders at the top.
            imp_plot = imp_df.sort_values("mean_abs_shap", ascending=True)
            fig_shap = px.bar(
                imp_plot,
                x="mean_abs_shap",
                y="feature",
                orientation="h",
                title="Mean |SHAP Value| per Feature (Avg. Impact on Predicted AC_POWER)",
                labels={
                    "mean_abs_shap": "Mean |SHAP| (kW)",
                    "feature": "Feature",
                },
                hover_data={"rank": True, "pct_share": ":.2f"},
                color_discrete_sequence=["#1f77b4"],
            )
            fig_shap.update_traces(
                text=[
                    f"{val:.2f} kW ({pct:.1f}%)"
                    for val, pct in zip(imp_plot["mean_abs_shap"], imp_plot["pct_share"])
                ],
                textposition="outside",
            )
            max_shap = float(imp_plot["mean_abs_shap"].max())
            fig_shap.update_xaxes(range=[0, max_shap * 1.28])
            fig_shap.update_layout(height=420, margin=dict(l=10, r=20, t=50, b=40))
            st.plotly_chart(fig_shap, use_container_width=True)

        st.info(
            "**How weather & temperature features drive expected generation:**\n\n"
            "- **`IRRADIATION`** is by far the primary driver because solar power scales almost "
            "linearly with incoming sunlight.\n"
            "- **Temperature & interaction terms** (`MODULE_TEMPERATURE`, `AMBIENT_TEMPERATURE`, "
            "`temp_diff`, `irrad_x_temp`) refine that baseline by capturing *thermal derating*—"
            "PV panels lose conversion efficiency as cell temperatures climb under intense sunlight.\n"
            "- **Cyclical time features** (`hour_sin`, `hour_cos`) capture sun-angle geometry across "
            "morning, midday, and late afternoon without breaking continuity at midnight."
        )

        # Optional peek at a real Critical anomaly local SHAP example from Stage 6
        sample_ex = shap_data.get("sample_critical_anomaly")
        if sample_ex:
            with st.expander("View Real Critical Anomaly Example (from Stage 6)"):
                st.write(
                    f"**Timestamp:** `{sample_ex['date_time']}` · "
                    f"**Inverter:** `{sample_ex['source_key']}` · "
                    f"**Probable Cause:** {sample_ex['probable_cause']}"
                )
                st.write(
                    f"**Actual AC:** `{sample_ex['actual_ac']:.2f} kW` | "
                    f"**Predicted AC:** `{sample_ex['predicted_ac']:.2f} kW` | "
                    f"**Peer Median:** `{sample_ex['peer_median_ac']:.2f} kW` | "
                    f"**Est. Loss:** `₹{sample_ex['estimated_loss_inr']:.2f}`"
                )
                st.success(sample_ex["explanation"])


# ---------------------------------------------------------------------------
# TAB 4: Live Predictor & SHAP Explanation
# ---------------------------------------------------------------------------
with tab_predict:
    st.subheader(f"Live Expected Generation Predictor — {selected_plant_label}")
    st.caption(
        "Adjust weather and time inputs below to call `POST /predict` and inspect "
        "exact TreeSHAP feature contributions for the forecast."
    )

    with st.form("predict_form"):
        c1, c2, c3, c4, c5 = st.columns(5)
        irradiation = c1.number_input(
            "Irradiation",
            min_value=0.0,
            max_value=2.0,
            value=0.85,
            step=0.05,
            format="%.2f",
        )
        ambient_temp = c2.number_input(
            "Ambient Temp (°C)",
            min_value=-10.0,
            max_value=60.0,
            value=31.5,
            step=0.5,
            format="%.1f",
        )
        module_temp = c3.number_input(
            "Module Temp (°C)",
            min_value=-10.0,
            max_value=95.0,
            value=49.2,
            step=0.5,
            format="%.1f",
        )
        hour = c4.number_input("Hour (0–23)", min_value=0, max_value=23, value=12, step=1)
        minute = c5.number_input("Minute (0–59)", min_value=0, max_value=59, value=30, step=5)

        submitted = st.form_submit_button("Predict & Explain", type="primary")

    if submitted:
        payload = {
            "plant": plant_key,
            "irradiation": float(irradiation),
            "ambient_temperature": float(ambient_temp),
            "module_temperature": float(module_temp),
            "hour": int(hour),
            "minute": int(minute),
        }
        pred_data, pred_err = api_post("/predict", payload)

        if pred_err:
            st.error(pred_err)
        elif pred_data:
            shap_vals = pred_data["shap_values"]
            base_val = pred_data["base_value"]
            pred_ac = pred_data["predicted_ac"]
            net_shift = sum(shap_vals.values())

            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted Expected AC Power", f"{pred_ac:.2f} kW")
            m2.metric("Baseline Average (Base Value)", f"{base_val:.2f} kW")
            m3.metric("Net SHAP Shift", f"{net_shift:+.2f} kW")

            st.info(f"**Plain-English SHAP Explanation:** {pred_data['explanation']}")

            # Sort features by absolute magnitude for a clean waterfall visual
            ordered_items = sorted(
                shap_vals.items(), key=lambda item: abs(item[1]), reverse=True
            )
            wf_labels = ["Base Value"] + [k for k, _ in ordered_items] + ["Raw Model Sum"]
            wf_measures = ["absolute"] + ["relative"] * len(ordered_items) + ["total"]
            wf_values = [base_val] + [v for _, v in ordered_items] + [0.0]
            wf_text = (
                [f"{base_val:.1f}"]
                + [f"{v:+.1f}" for _, v in ordered_items]
                + [f"{base_val + net_shift:.1f}"]
            )

            fig_wf = go.Figure(
                go.Waterfall(
                    orientation="v",
                    measure=wf_measures,
                    x=wf_labels,
                    y=wf_values,
                    text=wf_text,
                    textposition="outside",
                    connector={"line": {"color": "rgb(110, 110, 110)"}},
                    increasing={"marker": {"color": "#2ca02c"}},
                    decreasing={"marker": {"color": "#d62728"}},
                    totals={"marker": {"color": "#1f77b4"}},
                )
            )
            fig_wf.update_layout(
                title="Local SHAP Waterfall: How Each Feature Shifts Expected AC_POWER (kW)",
                yaxis_title="AC_POWER (kW)",
                height=440,
                margin=dict(l=10, r=20, t=55, b=40),
            )
            st.plotly_chart(fig_wf, use_container_width=True)

            if irradiation == 0.0:
                st.caption(
                    "Note: At `IRRADIATION = 0.0`, physical post-processing clips the final "
                    "predicted output to `0.00 kW` regardless of the raw tree sum."
                )

            with st.expander("Inspect Engineered Features Sent to Model"):
                eng_df = pd.DataFrame(
                    [
                        {"Feature": k, "Value": v, "SHAP Impact (kW)": shap_vals.get(k, 0.0)}
                        for k, v in pred_data["engineered_features"].items()
                    ]
                )
                st.dataframe(eng_df, use_container_width=True, hide_index=True)
    else:
        st.caption("Click **Predict & Explain** to run a live forecast.")

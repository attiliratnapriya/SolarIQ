# SolarIQ — Intelligent Solar Energy Forecasting, Performance Monitoring & Anomaly Detection

> **Turning raw 15-minute solar plant telemetry into leak-free generation forecasts, peer-benchmarked anomaly alerts, plain-English SHAP explanations, and ₹ revenue-at-risk insights — served via FastAPI and an interactive Streamlit dashboard.**

> **Disclaimer:** Anomaly flags and `probable_cause` labels in SolarIQ indicate **probable performance deviations for operator investigation** — not confirmed physical hardware fault diagnoses. Financial figures are estimates based on an assumed commercial Indian solar tariff of **₹6.00/kWh** and model-predicted expected generation.

---

## Problem Statement

Commercial solar power plants generate continuous telemetry across dozens of inverters, yet silent losses caused by inverter dropouts, partial shading, thermal derating, soiling, or sensor drift often go unnoticed until significant revenue is lost. Raw power drops alone are hard to interpret because low output may simply reflect passing clouds or low irradiance.

**SolarIQ** solves this by modeling *expected* generation purely from exogenous weather and cyclical time features, comparing every inverter against its sibling peers at the exact same timestamp, classifying deviations with dual detectors, explaining model expectations in plain English via TreeSHAP, and prioritizing alerts directly in Indian Rupees (₹).

---

## 4 Competitive Differentiators

1. **Plain-English SHAP Diagnostics** — Uses exact `shap.TreeExplainer` attributions to translate model predictions into readable 2-sentence explanations naming the top positive and negative drivers in kW (both globally and per live prediction).
2. **Peer-to-Peer Inverter Benchmarking** — Computes `peer_median_ac` (using the median, not mean, so one faulty unit cannot skew the benchmark) across sibling inverters at the exact same plant and timestamp to separate localized inverter issues from plant-wide cloud cover.
3. **Financial Impact in ₹** — Converts every 15-minute (`0.25 h`) energy shortfall on flagged anomalies into estimated lost `kWh` and estimated revenue impact (`₹6.00/kWh`), ranking inverters and causes by business impact.
4. **FastAPI + Streamlit Production-Style Split** — Separates model serving, validation, and cached `TreeExplainer` inference inside a FastAPI backend from an interactive 4-tab Streamlit + Plotly dashboard, backed by automated `pytest` validation.

---

## Dataset Overview & Key EDA Discoveries

Source: **Kaggle Solar Power Generation Data** (two solar power plants in India, `2020-05-15` to `2020-06-17`, 34 days, 15-minute intervals).

| Plant | Merged Rows | Inverters (`SOURCE_KEY`) | Daylight Rows (`IRRADIATION > 0`) | Daylight Zero `AC_POWER` | Median `DC_POWER / AC_POWER` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Plant 1 (`4135001`)** | 68,774 | 22 | 38,376 | 1,553 (**4.05%**) | `10.220` |
| **Plant 2 (`4136001`)** | 67,698 | 22 | 38,722 | 6,700 (**17.30%**) | `1.022` |

Key findings uncovered during Stage 3 EDA (`src/eda_and_prepare.py`):
- **Inconsistent timestamp formats:** `Plant_1_Generation_Data.csv` uses `DD-MM-YYYY HH:MM` (`%d-%m-%Y %H:%M`), while `Plant_1_Weather_Sensor_Data.csv`, `Plant_2_Generation_Data.csv`, and `Plant_2_Weather_Sensor_Data.csv` use `YYYY-MM-DD HH:MM:SS` (`%Y-%m-%d %H:%M:%S`). All 4 files are parsed explicitly with `errors="raise"` to prevent silent day/month swaps.
- **10× DC scaling difference:** On active rows (`AC_POWER > 0`), Plant 1's median `DC_POWER / AC_POWER` ratio (`10.220`) is **10.0× higher** than Plant 2's (`1.022`), indicating a unit/scaling discrepancy in raw `DC_POWER`. Both `DC_POWER` columns are strictly excluded from forecasting features to prevent target leakage.
- **Why Plant 2 is noisier:** **17.30%** of Plant 2's daylight records report `AC_POWER == 0` (versus **4.05%** at Plant 1). Those frequent daytime inverter dropouts/outages cannot be predicted from weather alone and explain the lower R² on Plant 2.
- **Defensive many-to-one merge:** Weather `SOURCE_KEY` is renamed to `WEATHER_SOURCE_KEY` before joining on `["DATE_TIME", "PLANT_ID"]` with `validate="many_to_one"`, keeping `SOURCE_KEY` unambiguously as the inverter ID.

---

## Architecture & Folder Structure

```mermaid
flowchart LR
    A["data/raw/*.csv"] --> B["src/eda_and_prepare.py"]
    B --> C["data/processed/plant*_clean.csv"]
    C --> D["src/train.py"]
    D --> E["models/plant*_best_model.joblib\nmodels/metrics.json"]
    C --> F["src/anomaly.py"]
    E --> F
    F --> G["data/processed/plant*_anomalies.csv\nmodels/anomaly_summary.json"]
    E --> H["src/explain.py"]
    G --> H
    H --> I["models/shap_summary.json\ndata/processed/shap_plots/*.png"]
    E --> J["api/main.py (FastAPI)"]
    G --> J
    I --> J
    J --> K["dashboard/app.py (Streamlit + Plotly)"]
    J --> L["tests/test_pipeline.py (pytest)"]
```

```text
SolarIQ/
├── api/
│   └── main.py                         # FastAPI backend (6 endpoints, lifespan caching, Pydantic validation)
├── dashboard/
│   └── app.py                          # 4-tab Streamlit + Plotly UI consuming FastAPI
├── data/
│   ├── raw/                            # Original Kaggle CSVs (gitignored, keep .gitkeep)
│   └── processed/
│       ├── shap_plots/                 # Saved global SHAP bar chart PNGs
│       ├── plant1_clean.csv            # Cleaned & merged Plant 1 telemetry (gitignored)
│       ├── plant2_clean.csv            # Cleaned & merged Plant 2 telemetry (gitignored)
│       ├── plant1_anomalies.csv        # Annotated Plant 1 anomaly & INR dataset (gitignored)
│       └── plant2_anomalies.csv        # Annotated Plant 2 anomaly & INR dataset (gitignored)
├── models/
│   ├── plant1_best_model.joblib        # Saved best model for Plant 1 (gitignored)
│   ├── plant2_best_model.joblib        # Saved best model for Plant 2 (gitignored)
│   ├── metrics.json                    # Verified Stage 4 evaluation metrics & feature schema
│   ├── anomaly_summary.json            # Verified Stage 5 severity, cause & INR summary
│   └── shap_summary.json               # Verified Stage 6 global & sample local SHAP results
├── src/
│   ├── __init__.py
│   ├── eda_and_prepare.py              # Stage 3: audit, timestamp parsing, merge, peer baseline
│   ├── train.py                        # Stage 4: leak-free chronological 80/20 model benchmarking
│   ├── anomaly.py                      # Stage 5: dual anomaly detection, diagnostics & INR impact
│   └── explain.py                      # Stage 6: TreeSHAP global/local explainability & PNG plots
├── tests/
│   └── test_pipeline.py                # Stage 9: 14 pytest checks (artifacts, leakage, API, physics)
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Chronological Daylight Test Results

- **Target:** `AC_POWER`
- **Leak-free features (7):** `IRRADIATION`, `AMBIENT_TEMPERATURE`, `MODULE_TEMPERATURE`, `temp_diff`, `hour_sin`, `hour_cos`, `irrad_x_temp` (`SOURCE_KEY` is intentionally omitted so chronically underperforming inverters do not teach the model to expect low output.)
- **Excluded leakage columns:** `DC_POWER`, `DAILY_YIELD`, `TOTAL_YIELD`, `peer_median_ac`
- **Split strategy:** Chronological **80/20 split by unique daylight timestamps (`IRRADIATION > 0`)** — no random shuffling and no nighttime zeros inflating R².
- **Selection criterion:** Lowest RMSE (equivalent to highest R² on the identical test set).

### Plant 1 (`4135001`)
Train: `30,654` rows (`1,403` timestamps, `2020-05-15 05:45:00` → `2020-06-11 10:00:00`) · Test: `7,722` rows (`351` timestamps, `2020-06-11 10:15:00` → `2020-06-17 18:45:00`)

| Model | MAE | RMSE | R² | Eval Rows |
| --- | ---: | ---: | ---: | ---: |
| Persistence Baseline (`t - 24h`) | 159.5325 | 236.5743 | 0.5509 | 7,722 |
| Linear Regression | 30.9946 | 68.9415 | 0.9619 | 7,722 |
| Random Forest | 30.6609 | 70.8308 | 0.9597 | 7,722 |
| **XGBoost (Selected)** | **29.0711** | **68.8228** | **0.9620** | **7,722** |

### Plant 2 (`4136001`)
Train: `30,516` rows (`1,489` timestamps, `2020-05-15 05:45:00` → `2020-06-11 07:30:00`) · Test: `8,206` rows (`373` timestamps, `2020-06-11 07:45:00` → `2020-06-17 18:45:00`)

| Model | MAE | RMSE | R² | Eval Rows |
| --- | ---: | ---: | ---: | ---: |
| Persistence Baseline (`t - 24h`) | 195.3888 | 300.1150 | -0.0539 | 8,206 |
| Linear Regression | 119.6724 | 209.7543 | 0.4852 | 8,206 |
| Random Forest | 103.5349 | 201.1917 | 0.5264 | 8,206 |
| **XGBoost (Selected)** | **102.5311** | **198.8778** | **0.5372** | **8,206** |

*Why is Plant 2 R² `0.5372` vs. Plant 1's `0.9620`?* Plant 2 has **17.30%** daytime zero-output dropouts/outages (4.3× Plant 1's **4.05%**). Those equipment-side dropouts cannot be explained by weather features alone, so the model's residuals naturally highlight them as anomalies.

---

## Anomaly Detection & Estimated Financial Impact Summary

SolarIQ combines two complementary detectors on daylight rows (`IRRADIATION > 0`):
- **Rule-Based Flag:** `predicted_ac > 50` AND (`residual < -150` OR `peer_ratio < 0.75`).
- **Isolation Forest:** `IsolationForest(contamination=0.05, random_state=42)` on `[residual, peer_diff, MODULE_TEMPERATURE, IRRADIATION, hour_sin]`.
- **Severity Tiers:** `Critical` (both agree), `Moderate` (only one flags), `Normal` (neither flags).
- **Financial Assumption:** `0.25 h` interval × **₹6.00/kWh** commercial Indian solar tariff on underperforming flagged anomalies (`max(0, predicted_ac - AC_POWER)`).

### Severity & Financial Totals

| Metric | Plant 1 (`4135001`) | Plant 2 (`4136001`) |
| --- | ---: | ---: |
| Daylight Rows Analyzed | 38,376 | 38,722 |
| Normal | 36,452 (94.99%) | 33,693 (87.01%) |
| Moderate | 1,433 (3.73%) | 3,508 (9.06%) |
| Critical | 491 (1.28%) | 1,521 (3.93%) |
| Rule-Based / Isolation Forest Flags | 496 / 1,919 | 4,619 / 1,931 |
| **Est. Lost Energy (All Flagged)** | **50,951.80 kWh** | **660,470.50 kWh** |
| **Est. Revenue Loss (All Flagged, ₹6.00/kWh)** | **₹305,710.81** | **₹3,962,823.01** |
| Est. Lost Energy (Critical Only) | 36,270.02 kWh | 250,993.00 kWh |
| Est. Revenue Loss (Critical Only, ₹6.00/kWh) | ₹217,620.13 | ₹1,505,957.99 |

### Probable Cause Breakdown (Flagged Anomalies Only)

**Plant 1 (`4135001`)**
| Probable Cause (Deviation for Investigation) | Count | % of Anomalies | Est. Lost kWh | Est. Loss (₹) |
| --- | ---: | ---: | ---: | ---: |
| General Generation Deviation | 1,106 | 57.48% | 5,351.49 | ₹32,108.96 |
| Thermal Derating / High Module Temp | 549 | 28.53% | 19,906.06 | ₹119,436.34 |
| Localized Underperformance (Shading / String Loss) | 145 | 7.54% | 9,495.53 | ₹56,973.16 |
| Severe Inverter / String Dropout (vs. Peers) | 63 | 3.27% | 13,716.03 | ₹82,296.19 |
| Plant-Wide Drop (Possible Cloud / Weather Sensor Drift) | 61 | 3.17% | 2,482.69 | ₹14,896.16 |

**Plant 2 (`4136001`)**
| Probable Cause (Deviation for Investigation) | Count | % of Anomalies | Est. Lost kWh | Est. Loss (₹) |
| --- | ---: | ---: | ---: | ---: |
| Severe Inverter / String Dropout (vs. Peers) | 3,351 | 66.63% | 549,396.09 | ₹3,296,376.55 |
| Localized Underperformance (Shading / String Loss) | 757 | 15.05% | 57,357.53 | ₹344,145.17 |
| General Generation Deviation | 453 | 9.01% | 4,323.65 | ₹25,941.92 |
| Thermal Derating / High Module Temp | 329 | 6.54% | 37,682.15 | ₹226,092.91 |
| Plant-Wide Drop (Possible Cloud / Weather Sensor Drift) | 139 | 2.76% | 11,711.08 | ₹70,266.47 |

### Top 5 Inverters by Estimated Revenue Loss (₹)

| Rank | Plant 1 Inverter | Anom / Crit | Est. Loss (₹) | Plant 2 Inverter | Anom / Crit | Est. Loss (₹) |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| 1 | `bvBOhCH3iADSZry` | 198 / 84 | ₹65,770.87 | `LYwnQax7tkwH5Cb` | 362 / 110 | ₹333,849.53 |
| 2 | `1BY6WEcLGh8j5v7` | 191 / 89 | ₹63,127.73 | `Et9kgGMDl729KT4` | 386 / 129 | ₹326,718.12 |
| 3 | `z9Y9gH1T5YWrNuG` | 100 / 31 | ₹20,784.53 | `Quc1TzYxW2pYoWX` | 417 / 122 | ₹324,869.28 |
| 4 | `WRmjgnKYAwPKWDb` | 129 / 39 | ₹16,525.94 | `rrq4fwE8jgrTyWY` | 335 / 93 | ₹287,838.04 |
| 5 | `pkci93gMrogZuBj` | 106 / 30 | ₹13,780.85 | `81aHJ1q11NBPMrL` | 317 / 130 | ₹263,830.31 |

*Note:* Because Plant 2's weather-only model has lower R² (`0.5372`), treat its ₹ totals as **estimated revenue-at-risk** pending field verification.

---

## Explainable AI (SHAP) Highlights

Global feature importance was computed with `shap.TreeExplainer` on `2,000` random daylight rows (`random_state=42`) per plant using the saved XGBoost models.

| Feature | Plant 1 Mean \|SHAP\| (kW) | Plant 1 Share | Plant 2 Mean \|SHAP\| (kW) | Plant 2 Share |
| --- | ---: | ---: | ---: | ---: |
| `IRRADIATION` | 318.4373 | **90.46%** | 221.8966 | **66.62%** |
| `irrad_x_temp` | 9.9325 | 2.82% | 24.7386 | 7.43% |
| `hour_sin` | 7.5186 | 2.14% | 14.1893 | 4.26% |
| `AMBIENT_TEMPERATURE` | 5.3942 | 1.53% | 30.8503 | 9.26% |
| `hour_cos` | 4.7994 | 1.36% | 7.7314 | 2.32% |
| `MODULE_TEMPERATURE` | 3.1088 | 0.88% | 13.3229 | 4.00% |
| `temp_diff` | 2.8430 | 0.81% | 20.3514 | 6.11% |

- **Baseline average `E[f(X)]`:** Plant 1 = `562.0034 kW` · Plant 2 = `439.7349 kW`
- **Sample Plant 1 Critical Anomaly (`2020-06-14 14:00:00`, inverter `bvBOhCH3iADSZry`):**
  - Actual `0.00 kW` vs. Predicted `1,258.70 kW` (Peer Median `1,394.36 kW`, Residual `-1,258.70 kW`, Est. Loss `₹1,888.04`)
  - Probable cause: *Severe Inverter / String Dropout (vs. Peers)*
  - Local SHAP explanation: *"IRRADIATION (1.22) pushed expected power up by +679.17 kW, while hour_sin (-0.50) pulled it down by -4.61 kW. Starting from the baseline average of 562.00 kW, the model expects 1258.70 kW under these conditions."*
- **Sample Plant 2 Critical Anomaly (`2020-05-31 13:15:00`, inverter `WcxssY2VbP4hApt`):**
  - Actual `0.00 kW` vs. Predicted `1,149.46 kW` (Peer Median `1,227.05 kW`, Residual `-1,149.46 kW`, Est. Loss `₹1,724.19`)
  - Probable cause: *Severe Inverter / String Dropout (vs. Peers)*
  - Local SHAP explanation: *"IRRADIATION (0.96) pushed expected power up by +393.75 kW, while temp_diff (28.16) pulled it down by -3.12 kW. Starting from the baseline average of 439.74 kW, the model expects 1149.46 kW under these conditions."*

---

## How to Run Locally (Windows PowerShell)

### 1. Setup Virtual Environment & Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Place Raw Data & Run the ML Pipeline (Stages 3–6)
Place the 4 Kaggle CSV files in `data/raw/`, then run:
```powershell
python src/eda_and_prepare.py   # Cleans & merges raw CSVs -> data/processed/*_clean.csv
python src/train.py             # Trains/evaluates 4 models -> models/*.joblib, metrics.json
python src/anomaly.py           # Detects anomalies & INR loss -> *_anomalies.csv, anomaly_summary.json
python src/explain.py           # Computes TreeSHAP summaries & PNG bar plots
```

### 3. Run the FastAPI Backend (Terminal 1)
```powershell
uvicorn api.main:app --reload
```
Interactive Swagger docs: http://127.0.0.1:8000/docs

Endpoints: `GET /health`, `GET /metrics`, `GET /anomalies/summary`, `GET /anomalies/records`, `GET /explain/global`, `POST /predict`.

### 4. Launch the Streamlit Dashboard (Terminal 2)
```powershell
streamlit run dashboard/app.py
```

### 5. Run Automated Tests
```powershell
pytest -v
```

---

## Limitations & Future Improvements

- **Short time horizon (34 days):** The dataset covers May–June 2020 only, without monsoon, winter, or multi-year degradation coverage. Models should not be extrapolated to other seasons without retraining.
- **Static tariff assumption (₹6.00/kWh):** Real-world solar revenue depends on PPA terms, time-of-day tariffs, curtailment rules, and regional net-metering policies.
- **No ground-truth hardware fault labels:** Because maintenance logs are unavailable, anomaly flags and `probable_cause` labels represent *probable performance deviations for investigation*, not confirmed electrical or mechanical faults.
- **Single weather sensor per plant:** Plant-wide cloud transients can create spatial mismatch between irradiance sensor location and distant inverter strings.
- **Future improvements:**
  - Validate and retrain on multi-year, multi-season public telemetry such as **NREL PVDAQ**.
  - Integrate inverter maintenance logs for supervised fault classification alongside Isolation Forest.
  - Add configurable per-plant tariffs, automated alerting webhooks (email/Slack), and Docker deployment for FastAPI + Streamlit.

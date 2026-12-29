"""
SolarIQ - Stage 3: Dataset Inspection, Cleaning, and Exploratory Data Analysis (EDA)

Reads the 4 raw CSV files from `data/raw/` (never modifying them), audits data
quality, parses timestamps with verified file-specific formats, compares the
DC_POWER / AC_POWER ratio across Plant 1 and Plant 2, merges generation with
weather telemetry, engineers baseline columns, saves cleaned CSVs to
`data/processed/`, and prints a concise summary report.
"""

from pathlib import Path
import pandas as pd


# ---------------------------------------------------------------------------
# Paths & verified timestamp formats
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Formats verified directly by inspecting head/tail lines of each raw CSV:
#   - Plant_1_Generation_Data.csv     -> "15-05-2020 00:00"     (%d-%m-%Y %H:%M)
#   - Plant_1_Weather_Sensor_Data.csv -> "2020-05-15 00:00:00"  (%Y-%m-%d %H:%M:%S)
#   - Plant_2_Generation_Data.csv     -> "2020-05-15 00:00:00"  (%Y-%m-%d %H:%M:%S)
#   - Plant_2_Weather_Sensor_Data.csv -> "2020-05-15 00:00:00"  (%Y-%m-%d %H:%M:%S)
RAW_FILES = {
    "plant1_gen": ("Plant_1_Generation_Data.csv", "%d-%m-%Y %H:%M", "generation"),
    "plant1_weather": ("Plant_1_Weather_Sensor_Data.csv", "%Y-%m-%d %H:%M:%S", "weather"),
    "plant2_gen": ("Plant_2_Generation_Data.csv", "%Y-%m-%d %H:%M:%S", "generation"),
    "plant2_weather": ("Plant_2_Weather_Sensor_Data.csv", "%Y-%m-%d %H:%M:%S", "weather"),
}


# ---------------------------------------------------------------------------
# Step 1: Load raw CSV and parse DATE_TIME strictly
# ---------------------------------------------------------------------------
def load_and_parse(filename: str, dt_format: str) -> pd.DataFrame:
    """Load a raw CSV (read-only) and parse DATE_TIME with an explicit format."""
    filepath = RAW_DIR / filename
    if not filepath.exists():
        raise FileNotFoundError(f"Expected raw file not found: {filepath}")

    df = pd.read_csv(filepath)

    # Explicit format avoids silent day/month swaps (e.g., 05-06 vs 06-05).
    df["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"], format=dt_format, errors="raise")
    return df


# ---------------------------------------------------------------------------
# Step 2: Audit data quality, duplicates, date range, and sampling interval
# ---------------------------------------------------------------------------
def audit_dataframe(df: pd.DataFrame, name: str, dataset_kind: str) -> None:
    """Print schema, missingness, duplicate checks, date range, and 15-min interval audit."""
    print(f"\n--- Audit: {name} ({dataset_kind}) ---")
    print(f"Rows: {len(df):,} | Columns: {len(df.columns)}")
    print(f"Column names: {list(df.columns)}")

    # Missing values
    null_counts = df.isna().sum()
    total_nulls = int(null_counts.sum())
    if total_nulls == 0:
        print("Missing values: 0 (none)")
    else:
        print("Missing values:")
        print(null_counts[null_counts > 0].to_string())

    # Duplicate checks
    exact_dups = int(df.duplicated().sum())
    raw_ts_dups = int(df["DATE_TIME"].duplicated().sum())
    unique_ts = int(df["DATE_TIME"].nunique())
    unique_sources = int(df["SOURCE_KEY"].nunique())

    print(f"Exact duplicate rows: {exact_dups:,}")
    print(f"Unique SOURCE_KEY values: {unique_sources:,}")
    print(f"Unique timestamps: {unique_ts:,} (repeated DATE_TIME rows: {raw_ts_dups:,})")

    if dataset_kind == "generation":
        # Multiple inverters legitimately share the same DATE_TIME, so check (DATE_TIME, SOURCE_KEY).
        key_dups = int(df.duplicated(subset=["DATE_TIME", "SOURCE_KEY"]).sum())
        print(f"Duplicate (DATE_TIME, SOURCE_KEY) pairs: {key_dups:,}")
    else:
        # Weather has one sensor per plant, so DATE_TIME itself should be unique.
        key_dups = int(df.duplicated(subset=["DATE_TIME"]).sum())
        print(f"Duplicate DATE_TIME entries (weather sensor): {key_dups:,}")

    # Date range and sampling interval check on sorted unique timestamps
    sorted_ts = pd.Series(df["DATE_TIME"].drop_duplicates().sort_values())
    print(f"Date range: {sorted_ts.iloc[0]}  ->  {sorted_ts.iloc[-1]}")

    diffs = sorted_ts.diff().dropna()
    top_intervals = diffs.value_counts().head(5)
    print("Top timestamp intervals (unique timestamps):")
    for interval, count in top_intervals.items():
        print(f"  {interval}: {count:,} occurrences")

    non_15_min = int((diffs != pd.Timedelta(minutes=15)).sum())
    print(f"Gaps / non-15-min intervals: {non_15_min:,}")


# ---------------------------------------------------------------------------
# Step 3: Timestamp overlap & DC/AC power ratio check
# ---------------------------------------------------------------------------
def check_timestamp_overlap(gen_df: pd.DataFrame, weather_df: pd.DataFrame, plant_label: str) -> None:
    """Compare unique DATE_TIME sets between generation and weather files."""
    gen_ts = set(gen_df["DATE_TIME"].unique())
    weather_ts = set(weather_df["DATE_TIME"].unique())
    shared = gen_ts & weather_ts
    gen_only = gen_ts - weather_ts
    weather_only = weather_ts - gen_ts

    print(f"\n--- Timestamp Overlap: {plant_label} ---")
    print(f"Generation unique timestamps : {len(gen_ts):,}")
    print(f"Weather unique timestamps    : {len(weather_ts):,}")
    print(f"Shared timestamps            : {len(shared):,}")
    print(f"Generation-only (no weather) : {len(gen_only):,}")
    print(f"Weather-only (no generation) : {len(weather_only):,}")


def check_dc_ac_ratio(gen_df: pd.DataFrame, plant_label: str) -> float:
    """Inspect DC_POWER / AC_POWER on active generation rows (AC_POWER > 0)."""
    active = gen_df[gen_df["AC_POWER"] > 0].copy()
    active["dc_ac_ratio"] = active["DC_POWER"] / active["AC_POWER"]
    stats = active["dc_ac_ratio"].describe(percentiles=[0.25, 0.5, 0.75])

    print(f"\n--- DC_POWER / AC_POWER Ratio: {plant_label} (rows with AC_POWER > 0: {len(active):,}) ---")
    print(
        f"Mean: {stats['mean']:.3f} | Median: {stats['50%']:.3f} | "
        f"Min: {stats['min']:.3f} | P25: {stats['25%']:.3f} | "
        f"P75: {stats['75%']:.3f} | Max: {stats['max']:.3f}"
    )
    return float(stats["50%"])


# ---------------------------------------------------------------------------
# Step 4 & 5: Merge generation + weather and engineer baseline columns
# ---------------------------------------------------------------------------
def merge_and_prepare(
    gen_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    plant_label: str,
) -> pd.DataFrame:
    """
    Merge generation and weather on (DATE_TIME, PLANT_ID) and add baseline columns:
      - hour: hour of day (0-23)
      - day: day of month (1-31)
      - is_daylight: 1 if IRRADIATION > 0, else 0
      - temp_diff: MODULE_TEMPERATURE - AMBIENT_TEMPERATURE
      - peer_median_ac: median AC_POWER across all inverters at same plant & timestamp
    """
    # Drop any exact duplicates on join keys defensively before merging.
    gen_clean = gen_df.drop_duplicates(subset=["DATE_TIME", "PLANT_ID", "SOURCE_KEY"]).copy()
    weather_clean = weather_df.drop_duplicates(subset=["DATE_TIME", "PLANT_ID"]).copy()

    # Rename weather SOURCE_KEY so inverter ID remains unambiguous as SOURCE_KEY.
    weather_clean = weather_clean.rename(columns={"SOURCE_KEY": "WEATHER_SOURCE_KEY"})

    # Inner join keeps only timestamps with both generation and weather measurements.
    # validate="many_to_one" guarantees weather has at most 1 row per (DATE_TIME, PLANT_ID).
    merged = pd.merge(
        gen_clean,
        weather_clean,
        on=["DATE_TIME", "PLANT_ID"],
        how="inner",
        validate="many_to_one",
    )

    dropped_gen = len(gen_clean) - len(merged)
    print(f"\n--- Merge: {plant_label} ---")
    print(f"Merged rows: {len(merged):,} (dropped {dropped_gen:,} generation rows without matching weather)")

    # Sort chronologically and by inverter for clean, reproducible output.
    merged = merged.sort_values(["DATE_TIME", "SOURCE_KEY"]).reset_index(drop=True)

    # Baseline engineered columns
    merged["hour"] = merged["DATE_TIME"].dt.hour
    merged["day"] = merged["DATE_TIME"].dt.day
    merged["is_daylight"] = (merged["IRRADIATION"] > 0).astype(int)
    merged["temp_diff"] = merged["MODULE_TEMPERATURE"] - merged["AMBIENT_TEMPERATURE"]

    # Peer benchmark: median output across sibling inverters at the exact same moment.
    # Median is used instead of mean so a single faulty inverter does not skew the benchmark.
    merged["peer_median_ac"] = merged.groupby(["PLANT_ID", "DATE_TIME"])["AC_POWER"].transform("median")

    return merged


# ---------------------------------------------------------------------------
# Step 6 & 7: Inverter benchmarking summary & final EDA report
# ---------------------------------------------------------------------------
def compute_inverter_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-inverter (SOURCE_KEY) performance metrics relative to peers."""
    daylight = df[df["is_daylight"] == 1].copy()

    # Compute % of peer output only where peers are actively generating (peer_median_ac > 0).
    peer_active = daylight[daylight["peer_median_ac"] > 0].copy()
    peer_active["pct_of_peer"] = (peer_active["AC_POWER"] / peer_active["peer_median_ac"]) * 100.0

    summary = (
        daylight.groupby("SOURCE_KEY")
        .agg(
            daylight_rows=("AC_POWER", "count"),
            mean_ac=("AC_POWER", "mean"),
            median_ac=("AC_POWER", "median"),
            max_ac=("AC_POWER", "max"),
            daylight_zero_ac=("AC_POWER", lambda s: int((s == 0).sum())),
        )
        .reset_index()
    )
    summary["zero_ac_pct"] = (summary["daylight_zero_ac"] / summary["daylight_rows"]) * 100.0

    peer_stats = (
        peer_active.groupby("SOURCE_KEY")["pct_of_peer"]
        .mean()
        .reset_index()
        .rename(columns={"pct_of_peer": "mean_pct_of_peer"})
    )

    summary = summary.merge(peer_stats, on="SOURCE_KEY", how="left")
    summary = summary.sort_values("mean_ac", ascending=False).reset_index(drop=True)
    return summary


def print_plant_report(df: pd.DataFrame, plant_label: str) -> None:
    """Print concise summary findings: day/night zeros, correlations, top/bottom inverters."""
    print("\n" + "=" * 72)
    print(f"SUMMARY REPORT: {plant_label}")
    print("=" * 72)
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Columns: {list(df.columns)}")
    print(f"Date range: {df['DATE_TIME'].min()}  ->  {df['DATE_TIME'].max()}")
    print(f"Unique inverters: {df['SOURCE_KEY'].nunique()}")

    # Daytime vs. nighttime zero AC_POWER counts
    day_df = df[df["is_daylight"] == 1]
    night_df = df[df["is_daylight"] == 0]
    day_zeros = int((day_df["AC_POWER"] == 0).sum())
    night_zeros = int((night_df["AC_POWER"] == 0).sum())
    day_zero_pct = (day_zeros / len(day_df) * 100.0) if len(day_df) else 0.0
    night_nonzero = len(night_df) - night_zeros

    print("\nDaytime vs. Nighttime AC_POWER Zero Counts:")
    print(f"  Daylight  (IRRADIATION > 0) : {len(day_df):,} rows | AC_POWER == 0: {day_zeros:,} ({day_zero_pct:.2f}%)")
    print(f"  Nighttime (IRRADIATION == 0): {len(night_df):,} rows | AC_POWER == 0: {night_zeros:,} | AC_POWER > 0: {night_nonzero:,}")

    # Correlation matrix with AC_POWER
    corr_cols = [
        "AC_POWER",
        "DC_POWER",
        "DAILY_YIELD",
        "IRRADIATION",
        "MODULE_TEMPERATURE",
        "AMBIENT_TEMPERATURE",
        "temp_diff",
        "hour",
        "is_daylight",
        "peer_median_ac",
    ]
    corr_matrix = df[corr_cols].corr(numeric_only=True)
    print("\nCorrelation with AC_POWER (sorted by absolute value):")
    ac_corr = corr_matrix["AC_POWER"].reindex(
        corr_matrix["AC_POWER"].abs().sort_values(ascending=False).index
    )
    print(ac_corr.round(4).to_string())

    # Full compact correlation matrix (key sensor/target columns)
    compact_cols = ["AC_POWER", "IRRADIATION", "MODULE_TEMPERATURE", "AMBIENT_TEMPERATURE", "temp_diff", "peer_median_ac"]
    print("\nKey Feature Correlation Matrix:")
    print(df[compact_cols].corr(numeric_only=True).round(3).to_string())

    # Inverter-level benchmarking
    inv_summary = compute_inverter_summary(df)
    print(f"\nInverter Summary (all {len(inv_summary)} inverters, ranked by daylight mean AC_POWER):")
    print(inv_summary.round(2).to_string(index=False))

    print("\nTop 3 Inverters:")
    print(inv_summary.head(3).round(2).to_string(index=False))

    print("\nBottom 3 Inverters:")
    print(inv_summary.tail(3).round(2).to_string(index=False))


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 72)
    print("SolarIQ - Stage 3: Dataset Inspection, Cleaning & EDA")
    print("=" * 72)

    # 1. Load all 4 raw CSVs (read-only)
    loaded = {}
    for key, (filename, dt_format, kind) in RAW_FILES.items():
        loaded[key] = load_and_parse(filename, dt_format)

    # 2. Audit each raw CSV
    for key, (filename, _, kind) in RAW_FILES.items():
        audit_dataframe(loaded[key], filename, kind)

    # 3. Check timestamp overlap and DC/AC scaling ratio
    check_timestamp_overlap(loaded["plant1_gen"], loaded["plant1_weather"], "Plant 1 (4135001)")
    check_timestamp_overlap(loaded["plant2_gen"], loaded["plant2_weather"], "Plant 2 (4136001)")

    p1_ratio = check_dc_ac_ratio(loaded["plant1_gen"], "Plant 1 (4135001)")
    p2_ratio = check_dc_ac_ratio(loaded["plant2_gen"], "Plant 2 (4136001)")

    ratio_scale_factor = p1_ratio / p2_ratio if p2_ratio > 0 else float("nan")
    print(f"\nRatio comparison (Plant 1 median / Plant 2 median): {ratio_scale_factor:.2f}x")
    if 8.0 <= ratio_scale_factor <= 12.0:
        print(
            "NOTE: Plant 1 DC_POWER appears ~10x larger relative to AC_POWER than Plant 2. "
            "No scaling change was applied yet so you can confirm the fix for Stage 4."
        )
    elif ratio_scale_factor > 1.2 or ratio_scale_factor < 0.8:
        print(
            "NOTE: Notable DC/AC ratio difference detected between Plant 1 and Plant 2. "
            "Review before modeling."
        )
    else:
        print("NOTE: DC/AC ratios are consistent across Plant 1 and Plant 2.")

    # 4 & 5. Merge and prepare cleaned plant datasets
    plant1_clean = merge_and_prepare(loaded["plant1_gen"], loaded["plant1_weather"], "Plant 1 (4135001)")
    plant2_clean = merge_and_prepare(loaded["plant2_gen"], loaded["plant2_weather"], "Plant 2 (4136001)")

    # 6. Save cleaned datasets to data/processed/
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    p1_out = PROCESSED_DIR / "plant1_clean.csv"
    p2_out = PROCESSED_DIR / "plant2_clean.csv"

    plant1_clean.to_csv(p1_out, index=False)
    plant2_clean.to_csv(p2_out, index=False)
    print(f"\nSaved cleaned datasets:")
    print(f"  - {p1_out}")
    print(f"  - {p2_out}")

    # 7. Print summary EDA reports
    print_plant_report(plant1_clean, "Plant 1 (4135001)")
    print_plant_report(plant2_clean, "Plant 2 (4136001)")

    print("\nStage 3 script finished. Original files in data/raw/ were not modified.")


if __name__ == "__main__":
    main()

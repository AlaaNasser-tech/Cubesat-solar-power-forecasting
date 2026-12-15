"""
Role 1 - Data Understanding, Cleaning & Integration
CubeSat Solar Power (May 2024) + GOES Space Weather (5-min)

Run order for the whole project:
    1) DataCleaning_Preprocessing.py
    2) FeatureEngineering.py
    3) ModelDevelopment.py
    4) Evaluation_Stats.py
    5) SP_BonusAnalysis.py

Inputs  : Raw Data/RAW_Satellite_Power_Panel1_Panel2_May2024.csv
          Raw Data/All_spaceweather_5M.xlsx  (sheet: goess_part_flux_P5M)
Outputs : processed_data/cleaned_integrated_5m_may2024.csv   (used by the next scripts)
          processed_data/before_after_summary.csv
          processed_data/variables_table.csv
          processed_data/voltage_consistency.csv
          processed_data/satellite_outlier_checks.csv
          processed_data/sw_sentinel_checks.csv
          processed_data/merged_gap_report.csv
          outputs/figures/fig1_data_cleaning_before_after.png
          outputs/figures/fig1b_power_distribution.png
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# 0. Paths (relative to this script; "Raw Data" is a sibling folder)
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "Raw Data"
OUT_DIR = BASE_DIR / "processed_data"
FIG_DIR = BASE_DIR / "outputs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

sat_path = RAW_DIR / "RAW_Satellite_Power_Panel1_Panel2_May2024.csv"
sw_path = RAW_DIR / "All_spaceweather_5M.xlsx"

STEP = pd.Timedelta(minutes=5)
MAX_FILL = pd.Timedelta(minutes=30)   # max age of a forward-filled space-weather value
SUNLIT_THR = 0.5                      # W, only used for reporting here (confirm from the histogram)

# ----------------------------------------------------------------------------
# 1. Load both raw datasets without modifying their contents
# ----------------------------------------------------------------------------
sat_raw = pd.read_csv(sat_path)

xls = pd.ExcelFile(sw_path)
print("Sheet names:", xls.sheet_names)
sw_raw = pd.read_excel(sw_path, sheet_name="goess_part_flux_P5M")

# ----------------------------------------------------------------------------
# 2. Structure, dtypes, missing values, duplicates
# ----------------------------------------------------------------------------
print("\n=== SATELLITE RAW ===")
print("Shape:", sat_raw.shape)
print("Columns:", list(sat_raw.columns))
print(sat_raw.dtypes)
print("\nMissing values:\n", sat_raw.isna().sum())
print("Duplicate full rows:", sat_raw.duplicated().sum())

print("\n=== SPACE WEATHER RAW ===")
print("Shape:", sw_raw.shape)
print(sw_raw.dtypes)
print("\nMissing values:\n", sw_raw.isna().sum())
print("Duplicate full rows:", sw_raw.duplicated().sum())

# ----------------------------------------------------------------------------
# 3. Timestamp consistency
# ----------------------------------------------------------------------------
sat_ts = pd.to_datetime(sat_raw["timestamp"], utc=True, errors="coerce")
sw_time_col = sw_raw.columns[0]
sw_ts = pd.to_datetime(sw_raw[sw_time_col], utc=True, errors="coerce")
n_nat_sw = int(sw_ts.isna().sum())

print("\n=== TIME CHECKS ===")
print("Sat NaT count:", sat_ts.isna().sum(), "| Duplicate ts:", sat_ts.duplicated().sum())
print("Sat min/max:", sat_ts.min(), "->", sat_ts.max())
print("Sat time diffs:\n", sat_ts.sort_values().diff().value_counts().head(5))

print("\nSW NaT count:", n_nat_sw, "| Duplicate ts:", sw_ts.duplicated().sum())
print("SW min/max:", sw_ts.dropna().min(), "->", sw_ts.dropna().max())
print("SW time diffs:\n", sw_ts.dropna().sort_values().diff().value_counts().head(5))

# Are NaT rows clustered (e.g. at the end of the month) or scattered?
nat_pos = np.where(sw_ts.isna().to_numpy())[0]
if len(nat_pos) > 0:
    print(f"SW NaT row positions: first={nat_pos.min()}, last={nat_pos.max()}, "
          f"contiguous block={'yes' if (nat_pos.max() - nat_pos.min() + 1) == len(nat_pos) else 'no (scattered)'}")

# ----------------------------------------------------------------------------
# 4. Sentinel / invalid values in Space Weather (before cleaning)
# ----------------------------------------------------------------------------
print("\n=== SPACE WEATHER SENTINEL & RANGE CHECKS ===")
sentinel_rows = []
for col in sw_raw.columns[1:]:
    s = pd.to_numeric(sw_raw[col], errors="coerce")
    row = {
        "column": col,
        "min": s.min(),
        "max": s.max(),
        "n_nan": int(s.isna().sum()),
        "n_-100000": int((s == -100000.0).sum()),
        "n_-999.9": int((s == -999.9).sum()),
        "n_-1000": int((s == -1000.0).sum()),
        "n_negative": int((s < 0).sum()),
    }
    sentinel_rows.append(row)
    if row["n_-100000"] or row["n_-999.9"] or row["n_-1000"] or row["n_negative"]:
        print(f"{col}: min={row['min']:.4f}, max={row['max']:.4f}, "
              f"==-100000: {row['n_-100000']}, ==-999.9: {row['n_-999.9']}, ==-1000: {row['n_-1000']}")
pd.DataFrame(sentinel_rows).to_csv(OUT_DIR / "sw_sentinel_checks.csv", index=False)

# ----------------------------------------------------------------------------
# 5. Satellite physical / unit consistency
# ----------------------------------------------------------------------------
print("\n=== SATELLITE PHYSICAL CONSISTENCY CHECKS ===")
consistency_rows = []


def ratio_report(raw_col, ref_col):
    """Ratio raw_col / ref_col on samples where the reference is > 0, with an automatic interpretation."""
    if raw_col not in sat_raw.columns or ref_col not in sat_raw.columns:
        print(f"{raw_col}/{ref_col}: column missing, skipped")
        return
    ref = sat_raw[ref_col]
    mask = ref > 0
    r = (sat_raw.loc[mask, raw_col] / ref[mask]).round(4)
    uniq = r.unique()
    if len(uniq) == 1 and abs(uniq[0] - 1.0) < 1e-6:
        verdict = "IDENTICAL (duplicate column -> redundant, safe to drop)"
    elif len(uniq) == 1:
        verdict = f"CONSTANT scale factor = {uniq[0]} (unit/scaling difference, same information)"
    elif r.nunique() <= 5:
        verdict = f"FEW distinct ratios {uniq[:5]} (check calibration changes)"
    else:
        verdict = f"VARYING ratio (min={r.min()}, max={r.max()}) -> independent signals, investigate"
    print(f"{raw_col} / {ref_col}: unique ratios (first 5) = {uniq[:5]} -> {verdict}")
    consistency_rows.append({"check": f"{raw_col}/{ref_col}", "result": verdict})


ratio_report("v_in_0", "Panel1_Voltage_V")
ratio_report("v_in_1", "Panel2_Voltage_V")

p1_diff = (sat_raw["Panel1_Power_W"] - sat_raw["Panel1_Voltage_V"] * sat_raw["Panel1_Current_A"]).abs()
p2_diff = (sat_raw["Panel2_Power_W"] - sat_raw["Panel2_Voltage_V"] * sat_raw["Panel2_Current_A"]).abs()
tot_diff = ((sat_raw["Panel1_Power_W"] + sat_raw["Panel2_Power_W"]) - sat_raw["Total_Solar_Power_W"]).abs()
for nm, d in [("|P1 - V1*I1|", p1_diff), ("|P2 - V2*I2|", p2_diff), ("|(P1+P2) - Total|", tot_diff)]:
    print(f"{nm}: max={d.max():.6g}, mean={d.mean():.6g}")
    consistency_rows.append({"check": nm, "result": f"max={d.max():.6g}, mean={d.mean():.6g}"})
pd.DataFrame(consistency_rows).to_csv(OUT_DIR / "voltage_consistency.csv", index=False)

# ----------------------------------------------------------------------------
# 5b. Satellite outlier / range checks
# ----------------------------------------------------------------------------
print("\n=== SATELLITE OUTLIER / RANGE CHECKS ===")
sat_num_cols = [c for c in sat_raw.columns if c != "timestamp" and pd.api.types.is_numeric_dtype(sat_raw[c])]
out_rows = []
for col in sat_num_cols:
    s = sat_raw[col]
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = int(((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)).sum())
    row = {
        "column": col, "min": s.min(), "max": s.max(), "mean": s.mean(),
        "p99.9": s.quantile(0.999), "n_negative": int((s < 0).sum()),
        "n_zero": int((s == 0).sum()), "n_IQRx3_outliers": n_out,
    }
    out_rows.append(row)
    print(f"{col:22s} min={row['min']:.4f} max={row['max']:.4f} p99.9={row['p99.9']:.4f} "
          f"neg={row['n_negative']} zeros={row['n_zero']} IQRx3_out={n_out}")
pd.DataFrame(out_rows).to_csv(OUT_DIR / "satellite_outlier_checks.csv", index=False)
print("Note: power columns are bimodal (eclipse ~0 W vs sunlit), so IQR outliers must be read with care; "
      "zeros are physical eclipse samples, not errors.")

# Eclipse / sunlit split (helps choose the sunlit threshold used later)
tp = sat_raw["Total_Solar_Power_W"]
print("\nTotal_Solar_Power_W share below threshold:")
for thr in [0.05, 0.1, 0.25, 0.5, 1.0]:
    print(f"  < {thr:4.2f} W : {(tp < thr).mean() * 100:5.2f} %")
print(f"Chosen SUNLIT_THR = {SUNLIT_THR} W -> eclipse fraction = {(tp <= SUNLIT_THR).mean() * 100:.2f} %")

# ----------------------------------------------------------------------------
# 6. Clean Space Weather: timestamps, sentinels
# ----------------------------------------------------------------------------
sw_clean = sw_raw.copy()
sw_clean["timestamp_utc"] = pd.to_datetime(sw_clean[sw_time_col], utc=True, errors="coerce")

rows_before_sw = len(sw_clean)
sw_clean = sw_clean.dropna(subset=["timestamp_utc"]).drop(columns=[sw_time_col])
sw_clean = (sw_clean.sort_values("timestamp_utc")
            .drop_duplicates(subset=["timestamp_utc"])
            .reset_index(drop=True))

flux_cols = [
    "P1 (Protons/cm^2 - s^-1 - sr)",
    "P5 (Protons/cm^2 - s^-1 - sr)",
    "P10 (Protons/cm^2 - s^-1 - sr)",
    "P30 (Protons/cm^2 - s^-1 - sr)",
    "P50 (Protons/cm^2 - s^-1 - sr)",
    "P100 (Protons/cm^2 - s^-1 - sr)",
    "E_8 (Electrons/cm^2 - s^-1 - sr)",
    "E2_0 (Electrons/cm^2 - s^-1 - sr)",
    "E4_0 (Electrons/cm^2 - s^-1 - sr)",
]
DENS_COL = "Proton density (particles/cm³)"
TEMP_COL = "Proton Temp (Kelvin)"

sw_clean[flux_cols] = sw_clean[flux_cols].replace(-100000.0, np.nan)
sw_clean[DENS_COL] = sw_clean[DENS_COL].replace(-999.9, np.nan)
sw_clean[TEMP_COL] = sw_clean[TEMP_COL].replace(-1000.0, np.nan)

print("\n=== SPACE WEATHER AFTER SENTINEL CLEANING ===")
print(f"Rows before: {rows_before_sw} -> Rows after dropping NaT/duplicates: {len(sw_clean)}")
missing_pct = (sw_clean.isna().mean() * 100).round(2)
print("Missing percentage per column after sentinel replacement:\n", missing_pct[missing_pct > 0])

# ----------------------------------------------------------------------------
# 7. Drop dead channels; align 1-min satellite to the 5-min space-weather grid
# ----------------------------------------------------------------------------
dead_cols = [c for c in sw_clean.columns if c != "timestamp_utc" and sw_clean[c].isna().all()]
print("\nDead (100% missing) channels dropped:", dead_cols)
sw_prepared = sw_clean.drop(columns=dead_cols).copy()

sat_prep = sat_raw.copy()
sat_prep["timestamp_utc"] = pd.to_datetime(sat_prep["timestamp"], utc=True, errors="coerce")
sat_prep = (sat_prep.dropna(subset=["timestamp_utc"])
            .sort_values("timestamp_utc")
            .drop_duplicates(subset=["timestamp_utc"])
            .set_index("timestamp_utc"))

# Trailing 5-min window (past samples only, closed on the right) of total power
sat_5m_stats = pd.DataFrame({
    "Total_Power_5m_Mean_W": sat_prep["Total_Solar_Power_W"].rolling("5min").mean(),
    "Total_Power_5m_Max_W": sat_prep["Total_Solar_Power_W"].rolling("5min").max(),
})

sat_keep = [
    "Panel1_Voltage_V", "Panel1_Current_A", "Panel1_Power_W",
    "Panel2_Voltage_V", "Panel2_Current_A", "Panel2_Power_W",
    "Total_Solar_Power_W",
]
sat_aligned = sat_prep[sat_keep].join(sat_5m_stats).reset_index()

merged_df = (pd.merge(sw_prepared, sat_aligned, on="timestamp_utc", how="inner")
             .sort_values("timestamp_utc")
             .reset_index(drop=True))
print(f"\nMerged (inner) shape before gap filling: {merged_df.shape}")

# ----------------------------------------------------------------------------
# 8. Fill short Space-Weather gaps WITHOUT using future values
#    (forward-fill limited to 30 min of real time; no interpolation, no bfill)
# ----------------------------------------------------------------------------
sat_cols = ["timestamp_utc"] + sat_keep + list(sat_5m_stats.columns)
sw_num_cols = [c for c in merged_df.columns if c not in sat_cols]

na_before = int(merged_df[sw_num_cols].isna().sum().sum())
ts = merged_df["timestamp_utc"]
for c in sw_num_cols:
    last_valid_ts = ts.where(merged_df[c].notna()).ffill()
    age = ts - last_valid_ts
    filled = merged_df[c].ffill().where(age <= MAX_FILL)
    merged_df[c] = filled
na_after_fill = int(merged_df[sw_num_cols].isna().sum().sum())

rows_before_drop = len(merged_df)
merged_df = merged_df.dropna(subset=sw_num_cols).reset_index(drop=True)
rows_dropped_unfillable = rows_before_drop - len(merged_df)

print("\n=== MERGED & GAP-FILLED SUMMARY ===")
print("Merged shape:", merged_df.shape)
print("NaNs in SW numeric cols before fill:", na_before)
print("NaNs in SW numeric cols after causal ffill (<=30 min):", na_after_fill)
print("Rows dropped because a gap was longer than 30 min (or at series start):", rows_dropped_unfillable)
print("Total NaNs in final dataset:", int(merged_df.isna().sum().sum()))

# ----------------------------------------------------------------------------
# 8b. Time-step / gap report of the FINAL merged dataset (matters for lag features)
# ----------------------------------------------------------------------------
print("\n=== MERGED TIME-STEP DISTRIBUTION ===")
dt = merged_df["timestamp_utc"].diff()
print(dt.value_counts().head(10))

gap_mask = dt > STEP
gap_report = pd.DataFrame({
    "gap_start": merged_df["timestamp_utc"].shift(1)[gap_mask],
    "gap_end": merged_df.loc[gap_mask, "timestamp_utc"],
    "gap_minutes": (dt[gap_mask].dt.total_seconds() / 60).astype(int),
})
gap_report["missing_steps"] = (gap_report["gap_minutes"] / 5 - 1).astype(int)
gap_report.to_csv(OUT_DIR / "merged_gap_report.csv", index=False)

lag18_span = merged_df["timestamp_utc"] - merged_df["timestamp_utc"].shift(18)
broken_lag18 = int(((lag18_span != pd.Timedelta(minutes=90)) & lag18_span.notna()).sum())
print(f"Gaps larger than 5 min: {len(gap_report)} | total missing steps: {int(gap_report['missing_steps'].sum())}")
if len(gap_report):
    print(f"Largest gap: {gap_report['gap_minutes'].max()} min")
print(f"Rows where shift(18) is NOT exactly 90 min (needs reindex to full grid before lagging): {broken_lag18}")
print(f"Coverage: {merged_df['timestamp_utc'].min()} -> {merged_df['timestamp_utc'].max()}")

# ----------------------------------------------------------------------------
# 9. Save cleaned dataset
# ----------------------------------------------------------------------------
out_csv_path = OUT_DIR / "cleaned_integrated_5m_may2024.csv"
merged_df.to_csv(out_csv_path, index=False)

# ----------------------------------------------------------------------------
# 10. Variables / units table
# ----------------------------------------------------------------------------
KNOWN_UNITS = {
    "timestamp": "UTC datetime", "SYM_H": "nT", "SYM_D": "nT", "ASY_H": "nT", "ASY_D": "nT",
}


def guess_unit(name):
    m = re.search(r"\(([^)]*)\)", name)
    if m:
        return m.group(1)
    if name in KNOWN_UNITS:
        return KNOWN_UNITS[name]
    if name.endswith("_V") or name.startswith("v_in"):
        return "V (check scaling)" if name.startswith("v_in") else "V"
    if name.endswith("_A"):
        return "A"
    if name.endswith("_W"):
        return "W"
    return "verify manually"


def status_of(src, name):
    if src == "satellite":
        if name in sat_keep or name == "timestamp":
            return "used"
        return "checked (see voltage_consistency.csv); not merged"
    if name == sw_time_col:
        return "used as timestamp"
    if name in dead_cols:
        return "dropped (100% missing)"
    return "used"


var_rows = []
for c in sat_raw.columns:
    var_rows.append({"variable": c, "source": "satellite", "dtype": str(sat_raw[c].dtype),
                     "unit_guess": guess_unit(c), "status": status_of("satellite", c)})
for c in sw_raw.columns:
    var_rows.append({"variable": c, "source": "space_weather", "dtype": str(sw_raw[c].dtype),
                     "unit_guess": guess_unit(c), "status": status_of("space_weather", c)})
pd.DataFrame(var_rows).to_csv(OUT_DIR / "variables_table.csv", index=False)

# ----------------------------------------------------------------------------
# 11. Before vs. After summary table
# ----------------------------------------------------------------------------
sw_sentinel_cells = int(
    (sw_raw[flux_cols] == -100000.0).sum().sum()
    + (sw_raw[DENS_COL] == -999.9).sum()
    + (sw_raw[TEMP_COL] == -1000.0).sum()
)

before_after_summary = pd.DataFrame([
    {
        "Dataset": "Satellite Telemetry (Raw)",
        "Rows": sat_raw.shape[0],
        "Columns": sat_raw.shape[1],
        "Missing_or_Sentinel_Cells": int(sat_raw.isna().sum().sum()),
        "Sampling_Resolution": "1 minute (regular)",
    },
    {
        "Dataset": "Space Weather (Raw)",
        "Rows": sw_raw.shape[0],
        "Columns": sw_raw.shape[1],
        "Missing_or_Sentinel_Cells": int(sw_raw.isna().sum().sum()) + sw_sentinel_cells,
        "Sampling_Resolution": f"5 minutes ({n_nat_sw} NaT rows)",
    },
    {
        "Dataset": "Integrated & Cleaned (Final)",
        "Rows": merged_df.shape[0],
        "Columns": merged_df.shape[1],
        "Missing_or_Sentinel_Cells": int(merged_df.isna().sum().sum()),
        "Sampling_Resolution": "5 minutes (UTC aligned, gaps documented)",
    },
])

print("\n=== BEFORE VS. AFTER TABLE ===")
print(before_after_summary.to_string(index=False))
before_after_summary.to_csv(OUT_DIR / "before_after_summary.csv", index=False)
print(f"Saved cleaned dataset to: {out_csv_path}")

# ----------------------------------------------------------------------------
# 12. Figure 1: before vs. after + daily mean power
# ----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

check_cols = [
    ("P1 (Protons/cm^2 - s^-1 - sr)", "P1 Flux", -100000.0),
    ("E_8 (Electrons/cm^2 - s^-1 - sr)", "E_8 (Dropped)", -100000.0),
    (DENS_COL, "Proton Dens.", -999.9),
    (TEMP_COL, "Proton Temp.", -1000.0),
    ("SYM_H", "SYM_H", None),
]
before_rates, after_rates, labels = [], [], []
for col, lbl, sent in check_cols:
    labels.append(lbl)
    s_raw = sw_raw[col]
    inv_raw = s_raw.isna().sum() + ((s_raw == sent).sum() if sent is not None else 0)
    before_rates.append(inv_raw / len(sw_raw) * 100.0)
    after_rates.append(merged_df[col].isna().sum() / len(merged_df) * 100.0 if col in merged_df.columns else 0.0)

x = np.arange(len(labels))
w = 0.36
axes[0].bar(x - w / 2, before_rates, width=w, color="#c0392b",
            label=f"Before Cleaning (Raw SW, n={len(sw_raw):,})")
axes[0].bar(x + w / 2, after_rates, width=w, color="#2980b9",
            label=f"After Cleaning & Merge (n={len(merged_df):,})")
axes[0].set_xticks(x)
axes[0].set_xticklabels(labels, rotation=20, ha="right")
axes[0].set_ylabel("Missing / Sentinel Rate (%)")
axes[0].set_title("Data Quality: Before vs. After Cleaning")
axes[0].set_ylim(0, 112)
axes[0].legend(fontsize=8)
axes[0].grid(axis="y", linestyle="--", alpha=0.4)

daily_p = merged_df.set_index("timestamp_utc")["Total_Solar_Power_W"].resample("1D").mean()
overall_mean = merged_df["Total_Solar_Power_W"].mean()
axes[1].plot(daily_p.index, daily_p.values, marker="o", markersize=4, color="#16a085",
             linewidth=1.6, label="Daily Mean Total Power (W)")
axes[1].axhline(overall_mean, color="#2c3e50", linestyle="--", linewidth=1.1,
                label=f"Overall Mean ({overall_mean:.2f} W)")
axes[1].set_xlabel("Date (May 2024, UTC)")
axes[1].set_ylabel("Total Solar Power (W)")
axes[1].set_title("Daily Mean Solar Array Power (May 2024)")
axes[1].tick_params(axis="x", rotation=25)
axes[1].legend(fontsize=8)
axes[1].grid(True, linestyle="--", alpha=0.35)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig1_data_cleaning_before_after.png", dpi=150)
plt.close()

# ----------------------------------------------------------------------------
# 13. Figure 1b: power distribution (justifies the sunlit/eclipse threshold)
#     + time-step distribution of the merged data (justifies grid handling)
# ----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

axes[0].hist(sat_raw["Total_Solar_Power_W"], bins=80, color="#2b8cbe")
axes[0].axvline(SUNLIT_THR, color="#e74c3c", linestyle="--", label=f"Sunlit threshold = {SUNLIT_THR} W")
axes[0].set_yscale("log")
axes[0].set_xlabel("Total Solar Power (W)")
axes[0].set_ylabel("Count (log scale)")
axes[0].set_title("Total Power Distribution (raw 1-min telemetry)")
axes[0].legend(fontsize=8)
axes[0].grid(True, linestyle="--", alpha=0.35)

step_counts = (dt.dropna().dt.total_seconds() / 60).round().astype(int).value_counts().sort_index()
axes[1].bar(step_counts.index.astype(str), step_counts.values, color="#1b9e77")
axes[1].set_yscale("log")
axes[1].set_xlabel("Time step between consecutive merged rows (min)")
axes[1].set_ylabel("Count (log scale)")
axes[1].set_title("Merged Dataset: Time-Step Distribution")
axes[1].grid(axis="y", linestyle="--", alpha=0.35)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig1b_power_distribution.png", dpi=150)
plt.close()

print("\nDone. Figures saved to:", FIG_DIR)

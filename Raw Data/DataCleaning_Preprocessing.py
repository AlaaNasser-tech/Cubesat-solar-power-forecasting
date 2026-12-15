from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Resolve paths relative to this script's location ("Raw Data" is a sibling folder inside the project directory)
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "Raw Data"

sat_path = RAW_DIR / "RAW_Satellite_Power_Panel1_Panel2_May2024.csv"
sw_path = RAW_DIR / "All_spaceweather_5M.xlsx"

# 1. Load both raw datasets without modifying their contents
sat_raw = pd.read_csv(sat_path)

# Inspect available Excel sheets before loading the target sheet
xls = pd.ExcelFile(sw_path)
print("Sheet names:", xls.sheet_names)
sw_raw = pd.read_excel(sw_path, sheet_name="goess_part_flux_P5M")

# 2. Inspect dataset dimensions, data types, missing values, and duplicate rows
print("\n=== SATELLITE RAW ===")
print("Shape:", sat_raw.shape)
print(sat_raw.dtypes)
print("\nMissing values:\n", sat_raw.isna().sum())
print("Duplicate full rows:", sat_raw.duplicated().sum())

print("\n=== SPACE WEATHER RAW ===")
print("Shape:", sw_raw.shape)
print(sw_raw.dtypes)
print("\nMissing values:\n", sw_raw.isna().sum())
print("Duplicate full rows:", sw_raw.duplicated().sum())

# 3. Parse timestamps to UTC and inspect invalid timestamps, duplicates, and time steps
sat_ts = pd.to_datetime(sat_raw["timestamp"], utc=True, errors="coerce")
sw_time_col = sw_raw.columns[0]
sw_ts = pd.to_datetime(sw_raw[sw_time_col], utc=True, errors="coerce")

print("\n=== TIME CHECKS ===")
print("Sat NaT count:", sat_ts.isna().sum(), "| Duplicate ts:", sat_ts.duplicated().sum())
print("Sat min/max:", sat_ts.min(), "->", sat_ts.max())
print("Sat time diffs:\n", sat_ts.sort_values().diff().value_counts().head(5))

print("\nSW NaT count:", sw_ts.isna().sum(), "| Duplicate ts:", sw_ts.duplicated().sum())
print("SW min/max:", sw_ts.dropna().min(), "->", sw_ts.dropna().max())
print("SW time diffs:\n", sw_ts.dropna().sort_values().diff().value_counts().head(5))

# 4. Inspect sentinel/invalid values in Space Weather before cleaning
print("\n=== SPACE WEATHER SENTINEL & RANGE CHECKS ===")
for col in sw_raw.columns[1:]:
    s = sw_raw[col]
    cnt_100k = (s == -100000.0).sum()
    cnt_999 = (s == -999.9).sum()
    cnt_1000 = (s == -1000.0).sum()
    if cnt_100k > 0 or cnt_999 > 0 or cnt_1000 > 0 or s.min() < 0:
        print(
            f"{col}: min={s.min():.4f}, max={s.max():.4f}, "
            f"==-100000: {cnt_100k}, ==-999.9: {cnt_999}, ==-1000: {cnt_1000}"
        )

# 5. Inspect physical and unit consistency in Satellite telemetry
print("\n=== SATELLITE PHYSICAL CONSISTENCY CHECKS ===")
v1_ratio = (sat_raw["v_in_0"] / sat_raw["Panel1_Voltage_V"]).round(4).unique()
v2_ratio = (sat_raw["v_in_1"] / sat_raw["Panel2_Voltage_V"]).round(4).unique()
p1_diff = (sat_raw["Panel1_Power_W"] - (sat_raw["Panel1_Voltage_V"] * sat_raw["Panel1_Current_A"])).abs().max()
p2_diff = (sat_raw["Panel2_Power_W"] - (sat_raw["Panel2_Voltage_V"] * sat_raw["Panel2_Current_A"])).abs().max()
tot_diff = ((sat_raw["Panel1_Power_W"] + sat_raw["Panel2_Power_W"]) - sat_raw["Total_Solar_Power_W"]).abs().max()

print("v_in_0 / Panel1_Voltage_V unique ratios:", v1_ratio)
print("v_in_1 / Panel2_Voltage_V unique ratios:", v2_ratio)
print("Max abs diff |P1 - V1*I1|:", p1_diff)
print("Max abs diff |P2 - V2*I2|:", p2_diff)
print("Max abs diff |(P1 + P2) - Total_Power|:", tot_diff)

# 6. Clean Space Weather timestamps and replace sentinel codes with NaN
sw_clean = sw_raw.copy()
sw_clean["timestamp_utc"] = pd.to_datetime(sw_clean[sw_time_col], utc=True, errors="coerce")

# Drop rows with missing timestamps and sort chronologically
rows_before_sw = len(sw_clean)
sw_clean = sw_clean.dropna(subset=["timestamp_utc"]).drop(columns=[sw_time_col])
sw_clean = sw_clean.sort_values("timestamp_utc").drop_duplicates(subset=["timestamp_utc"]).reset_index(drop=True)

# Replace known missing-data sentinel values with NaN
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
sw_clean[flux_cols] = sw_clean[flux_cols].replace(-100000.0, np.nan)
sw_clean["Proton density (particles/cm³)"] = sw_clean["Proton density (particles/cm³)"].replace(-999.9, np.nan)
sw_clean["Proton Temp (Kelvin)"] = sw_clean["Proton Temp (Kelvin)"].replace(-1000.0, np.nan)

print("\n=== SPACE WEATHER AFTER SENTINEL CLEANING ===")
print(f"Rows before: {rows_before_sw} -> Rows after dropping NaT: {len(sw_clean)}")
missing_pct = (sw_clean.isna().mean() * 100).round(2)
print("Missing percentage per column after sentinel replacement:\n", missing_pct[missing_pct > 0])

# 7. Drop 100%-missing electron channels and align Satellite telemetry (1-min) to Space Weather (5-min)
dead_cols = [
    "E_8 (Electrons/cm^2 - s^-1 - sr)",
    "E4_0 (Electrons/cm^2 - s^-1 - sr)",
]
sw_prepared = sw_clean.drop(columns=dead_cols).copy()

sat_prep = sat_raw.copy()
sat_prep["timestamp_utc"] = pd.to_datetime(sat_prep["timestamp"], utc=True, errors="coerce")
sat_prep = sat_prep.sort_values("timestamp_utc").drop_duplicates(subset=["timestamp_utc"]).set_index("timestamp_utc")

# Extract 5-min window aggregates for Total_Solar_Power_W and align with Space Weather timestamps
sat_5m_stats = pd.DataFrame({
    "Total_Power_5m_Mean_W": sat_prep["Total_Solar_Power_W"].rolling("5min").mean(),
    "Total_Power_5m_Max_W": sat_prep["Total_Solar_Power_W"].rolling("5min").max(),
})

sat_aligned = sat_prep[[
    "Panel1_Voltage_V",
    "Panel1_Current_A",
    "Panel1_Power_W",
    "Panel2_Voltage_V",
    "Panel2_Current_A",
    "Panel2_Power_W",
    "Total_Solar_Power_W",
]].join(sat_5m_stats).reset_index()

merged_df = pd.merge(sw_prepared, sat_aligned, on="timestamp_utc", how="inner").sort_values("timestamp_utc")

# 8. Time-aware interpolation for remaining short gaps in Space Weather numeric features
sat_cols = [
    "timestamp_utc",
    "Panel1_Voltage_V",
    "Panel1_Current_A",
    "Panel1_Power_W",
    "Panel2_Voltage_V",
    "Panel2_Current_A",
    "Panel2_Power_W",
    "Total_Solar_Power_W",
    "Total_Power_5m_Mean_W",
    "Total_Power_5m_Max_W",
]
sw_num_cols = [c for c in merged_df.columns if c not in sat_cols]

na_before_interp = merged_df[sw_num_cols].isna().sum().sum()
merged_df = merged_df.set_index("timestamp_utc")
merged_df[sw_num_cols] = merged_df[sw_num_cols].interpolate(method="time", limit=6).ffill().bfill()
merged_df = merged_df.reset_index()
na_after_interp = merged_df[sw_num_cols].isna().sum().sum()

print("\n=== MERGED & INTERPOLATED SUMMARY ===")
print("Merged shape:", merged_df.shape)
print("Total NaNs in SW numeric cols before interpolation:", na_before_interp)
print("Total NaNs in SW numeric cols after interpolation:", na_after_interp)

# 9. Save cleaned integrated dataset and print Before vs. After summary
OUT_DIR = BASE_DIR / "processed_data"
OUT_DIR.mkdir(parents=True, exist_ok=True)
out_csv_path = OUT_DIR / "cleaned_integrated_5m_may2024.csv"
merged_df.to_csv(out_csv_path, index=False)

print("\n=== BEFORE VS. AFTER SUMMARY ===")
print(f"Satellite raw shape: {sat_raw.shape} | missing values: {sat_raw.isna().sum().sum()}")
print(f"Space Weather raw shape: {sw_raw.shape} | missing values: {sw_raw.isna().sum().sum()}")
print(f"Final merged shape: {merged_df.shape} | total missing values: {merged_df.isna().sum().sum()}")
print(f"Saved cleaned dataset to: {out_csv_path}")

import matplotlib.pyplot as plt

# 10. Save Before vs. After summary table and diagnostic figure (Section 2 & Section 9)
FIG_DIR = BASE_DIR / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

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
        "Missing_or_Sentinel_Cells": int(
            sw_raw.isna().sum().sum()
            + (sw_raw[flux_cols] == -100000.0).sum().sum()
            + (sw_raw["Proton density (particles/cm³)"] == -999.9).sum()
            + (sw_raw["Proton Temp (Kelvin)"] == -1000.0).sum()
        ),
        "Sampling_Resolution": "5 minutes (with 868 NaT rows)",
    },
    {
        "Dataset": "Integrated & Cleaned (Final)",
        "Rows": merged_df.shape[0],
        "Columns": merged_df.shape[1],
        "Missing_or_Sentinel_Cells": int(merged_df.isna().sum().sum()),
        "Sampling_Resolution": "5 minutes (UTC aligned)",
    },
])

print("\n=== BEFORE VS. AFTER TABLE ===")
print(before_after_summary.to_string(index=False))
before_after_summary.to_csv(OUT_DIR / "before_after_summary.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

check_cols = [
    ("P1 (Protons/cm^2 - s^-1 - sr)", "P1 Flux", -100000.0),
    ("E_8 (Electrons/cm^2 - s^-1 - sr)", "E_8 (Dropped)", -100000.0),
    ("Proton density (particles/cm³)", "Proton Dens.", -999.9),
    ("Proton Temp (Kelvin)", "Proton Temp.", -1000.0),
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
axes[0].bar(x - w / 2, before_rates, width=w, label="Before Cleaning (Raw SW, n=8,641)", color="#c0392b")
axes[0].bar(x + w / 2, after_rates, width=w, label="After Cleaning & Merge (n=7,773)", color="#2980b9")
axes[0].set_xticks(x)
axes[0].set_xticklabels(labels, rotation=20, ha="right")
axes[0].set_ylabel("Missing / Sentinel Rate (%)")
axes[0].set_title("Data Quality: Before vs. After Cleaning")
axes[0].set_ylim(0, 112)
axes[0].legend(fontsize=8)
axes[0].grid(axis="y", linestyle="--", alpha=0.4)

daily_p = merged_df.set_index("timestamp_utc")["Total_Solar_Power_W"].resample("1D").mean()
axes[1].plot(daily_p.index, daily_p.values, marker="o", markersize=4, color="#16a085", linewidth=1.6, label="Daily Mean Total Power (W)")
axes[1].axhline(merged_df["Total_Solar_Power_W"].mean(), color="#2c3e50", linestyle="--", linewidth=1.1,
                label=f"Overall Mean ({merged_df['Total_Solar_Power_W'].mean():.2f} W)")
axes[1].set_xlabel("Date (May 2024, UTC)")
axes[1].set_ylabel("Total Solar Power (W)")
axes[1].set_title("Daily Mean Solar Array Power (May 2024)")
axes[1].tick_params(axis="x", rotation=25)
axes[1].legend(fontsize=8)
axes[1].grid(True, linestyle="--", alpha=0.35)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig1_data_cleaning_before_after.png", dpi=150)
plt.close()
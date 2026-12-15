import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import f_regression, mutual_info_regression

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "processed_data"
FIG_DIR = BASE_DIR / "outputs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Total_Solar_Power_W"
TRAIN_FRAC = 0.70  # same train share used in ModelDevelopment.py

t0 = time.perf_counter()
df = pd.read_csv(OUT_DIR / "cleaned_integrated_5m_may2024.csv")
df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
df = df.sort_values("timestamp_utc").reset_index(drop=True)

# put the data on a full 5-min grid so shift(n) really means n * 5 minutes
full_idx = pd.date_range(df["timestamp_utc"].min(), df["timestamp_utc"].max(), freq="5min", tz="UTC")
if not df["timestamp_utc"].isin(full_idx).all():
    raise ValueError("Some timestamps are not on a regular 5-min grid, check the cleaning step.")
n_obs = len(df)
df = df.set_index("timestamp_utc").reindex(full_idx).rename_axis("timestamp_utc").reset_index()
print(f"Observed rows: {n_obs} | full grid rows: {len(df)} | missing grid steps: {len(df) - n_obs}")

# 1. Orbital period, estimated from the training part only
train_part = df.iloc[: int(len(df) * TRAIN_FRAC)].dropna(subset=[TARGET])
t_min = (train_part["timestamp_utc"] - df["timestamp_utc"].iloc[0]).dt.total_seconds().to_numpy() / 60
y_c = train_part[TARGET].to_numpy() - train_part[TARGET].mean()


def amp(period):
    ph = 2 * np.pi * t_min / period
    return np.hypot((y_c * np.cos(ph)).sum(), (y_c * np.sin(ph)).sum())


coarse = np.arange(80.0, 105.0, 0.05)
best = coarse[np.argmax([amp(p) for p in coarse])]
fine = np.arange(best - 0.05, best + 0.05, 0.001)
ORBIT_MIN = round(float(fine[np.argmax([amp(p) for p in fine])]), 2)
print(f"Estimated orbital period: {ORBIT_MIN:.3f} min")
if ORBIT_MIN < 80.5 or ORBIT_MIN > 104.5:
    print("WARNING: the period is at the edge of the search range, check it manually.")
(OUT_DIR / "orbit_period.txt").write_text(f"{ORBIT_MIN:.4f}")

# 2. Time and orbit phase features
minutes_of_day = df["timestamp_utc"].dt.hour * 60 + df["timestamp_utc"].dt.minute
df["day_sin"] = np.sin(2 * np.pi * minutes_of_day / 1440.0)
df["day_cos"] = np.cos(2 * np.pi * minutes_of_day / 1440.0)

elapsed_min = (df["timestamp_utc"] - df["timestamp_utc"].iloc[0]).dt.total_seconds() / 60.0
# phase in minutes, rounded so tiny float errors cannot push a sample to the other side of an eclipse edge
phase_min = np.round(elapsed_min % ORBIT_MIN, 2) % ORBIT_MIN
df["orbit_sin"] = np.sin(2 * np.pi * phase_min / ORBIT_MIN)
df["orbit_cos"] = np.cos(2 * np.pi * phase_min / ORBIT_MIN)

# 3. Lagged / rolling power features (past values only)
for lag in [1, 2, 3, 6, 12, 18]:
    df[f"power_lag_{lag * 5}m"] = df[TARGET].shift(lag)

past = df[TARGET].shift(1)
df["power_roll_mean_30m"] = past.rolling(6, min_periods=6).mean()
df["power_roll_std_30m"] = past.rolling(6, min_periods=6).std()
df["power_roll_mean_90m"] = past.rolling(18, min_periods=18).mean()
df["power_diff_5m"] = df["power_lag_5m"] - df["power_lag_10m"]

# 4. Space weather features
df["IMF_B_total_nT"] = np.sqrt(
    df["BGSEc._1 (nT)"] ** 2 + df["BGSEc._2 (nT)"] ** 2 + df["BGSEc._3 (nT)"] ** 2
)
df["SW_dynamic_pressure_proxy"] = df["SW_density (p/cc)"] * df["SW_speed (km/s)"] ** 2 * 1e-6
df["SYM_H_lag_30m"] = df["SYM_H"].shift(6)
df["SW_speed_lag_30m"] = df["SW_speed (km/s)"].shift(6)

# rows next to a gap lose their lags, so they are dropped here
feat_df = df.dropna().reset_index(drop=True)
fe_elapsed = time.perf_counter() - t0
print(f"Rows after building features: {len(feat_df)} (lost {len(df) - len(feat_df)} to gaps/lags)")

# 5. Candidate pool: everything except the target and the same-time panel measurements
leak_cols = [
    "timestamp_utc", TARGET,
    "Panel1_Voltage_V", "Panel1_Current_A", "Panel1_Power_W",
    "Panel2_Voltage_V", "Panel2_Current_A", "Panel2_Power_W",
    "Total_Power_5m_Mean_W", "Total_Power_5m_Max_W",
]
candidates = [c for c in feat_df.columns if c not in leak_cols]

# 6. Feature selection on the training part only
t1 = time.perf_counter()
split_idx = int(len(feat_df) * TRAIN_FRAC)
X_train = feat_df[candidates].iloc[:split_idx]
y_train = feat_df[TARGET].iloc[:split_idx]
X_var = X_train.loc[:, X_train.nunique() > 1]  # constant columns carry no information

abs_corr = X_var.apply(lambda s: abs(s.corr(y_train)))
f_scores, _ = f_regression(X_var, y_train)
mi_scores = mutual_info_regression(X_var, y_train, random_state=42)

selection_df = pd.DataFrame({
    "feature": X_var.columns,
    "abs_pearson_r": abs_corr.values,
    "f_score": f_scores,
    "mutual_info": mi_scores,
}).sort_values("mutual_info", ascending=False).reset_index(drop=True)
fs_elapsed = time.perf_counter() - t1

print("\nTop 15 features by mutual information (train only):")
print(selection_df.head(15).to_string(index=False))

selected = [
    "power_lag_90m", "power_lag_5m", "power_lag_10m", "power_lag_15m",
    "power_lag_30m", "power_lag_60m", "power_diff_5m",
    "power_roll_mean_30m", "power_roll_std_30m", "power_roll_mean_90m",
    "orbit_sin", "orbit_cos", "day_sin", "day_cos",
    "SYM_H", "SW_speed (km/s)", "IMF_B_total_nT",
]

# 7. Redundancy among the selected features
corr_mat = X_train[selected].corr().abs()
print("\nHighly correlated pairs among selected features (|r| > 0.9):")
found = False
for i, a in enumerate(selected):
    for b in selected[i + 1:]:
        if corr_mat.loc[a, b] > 0.9:
            print(f"  {a} <-> {b}: {corr_mat.loc[a, b]:.3f}")
            found = True
if not found:
    print("  none")

vif = pd.Series(np.diag(np.linalg.pinv(X_train[selected].corr().to_numpy())), index=selected, name="VIF")
print("\nVariance inflation factors (VIF > 10 means strong redundancy):")
print(vif.sort_values(ascending=False).round(2).to_string())
vif.to_csv(OUT_DIR / "feature_vif.csv")

# 8. Skewness of the particle flux columns and the log decision
flux_like = [c for c in X_var.columns if "Protons" in c or "Electrons" in c]
skew_rows = []
for c in flux_like:
    s = X_train[c]
    skew_rows.append({
        "feature": c,
        "skew_raw": s.skew(),
        "skew_log1p": np.log1p(s.clip(lower=0)).skew(),
        "mutual_info": float(selection_df.loc[selection_df.feature == c, "mutual_info"].iloc[0]),
    })
skew_df = pd.DataFrame(skew_rows)
print("\nFlux skewness (raw vs log1p):")
print(skew_df.round(3).to_string(index=False))
skew_df.to_csv(OUT_DIR / "flux_skewness.csv", index=False)

# 9. Complexity numbers
mem_mb = feat_df.memory_usage(deep=True).sum() / 1024 ** 2
print("\nComplexity summary")
print(f"N={len(feat_df)} rows, D={len(candidates)} candidates, K={len(selected)} selected")
print(f"Feature engineering: {fe_elapsed:.4f} s, O(N*D) time, O(N*D) memory ({mem_mb:.2f} MB)")
print(f"Feature selection:   {fs_elapsed:.4f} s, Pearson/F-test O(N*D), mutual info (kNN) about O(D*N log N)")

# 10. Save outputs
selection_df.to_csv(OUT_DIR / "feature_selection_ranking.csv", index=False)
feat_df[["timestamp_utc", TARGET] + selected].to_csv(OUT_DIR / "engineered_features_5m_may2024.csv", index=False)
feat_df[["timestamp_utc", TARGET] + candidates].to_csv(OUT_DIR / "feature_candidates_all.csv", index=False)

# 11. Figures
top12 = selection_df.head(12).iloc[::-1]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
axes[0].barh(top12["feature"], top12["mutual_info"], color="#2b8cbe")
axes[0].set_xlabel("Mutual information")
axes[0].set_title("Top 12 features (mutual information)")
axes[0].grid(axis="x", linestyle="--", alpha=0.4)
axes[1].barh(top12["feature"], top12["abs_pearson_r"], color="#1b9e77")
axes[1].set_xlabel("|Pearson r| with total power")
axes[1].set_title("Linear correlation (same 12 features)")
axes[1].grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig3_feature_selection_comparison.png", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(9, 7.5))
im = ax.imshow(corr_mat.values, cmap="coolwarm", vmin=0, vmax=1)
ax.set_xticks(range(len(selected)))
ax.set_xticklabels(selected, rotation=90, fontsize=7)
ax.set_yticks(range(len(selected)))
ax.set_yticklabels(selected, fontsize=7)
plt.colorbar(im)
ax.set_title("Redundancy: |Pearson r| between selected features")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig3b_feature_redundancy.png", dpi=150)
plt.close()

# ACF of power and cross-correlation with space weather (training part only)
tr = df.iloc[: int(len(df) * TRAIN_FRAC)]
acf_lags = range(0, 61)
acf_vals = [tr[TARGET].autocorr(l) for l in acf_lags]
ccf_lags = range(0, 289, 6)
ccf_sym = [tr[TARGET].corr(tr["SYM_H"].shift(l)) for l in ccf_lags]
ccf_spd = [tr[TARGET].corr(tr["SW_speed (km/s)"].shift(l)) for l in ccf_lags]

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].stem([l * 5 for l in acf_lags], acf_vals)
axes[0].set_xlabel("Lag (min)")
axes[0].set_ylabel("ACF")
axes[0].set_title("Autocorrelation of total power")
axes[1].plot([l * 5 for l in ccf_lags], ccf_sym, label="SYM_H")
axes[1].plot([l * 5 for l in ccf_lags], ccf_spd, label="SW speed")
axes[1].axhline(0, color="k", linewidth=0.6)
axes[1].set_xlabel("Lag of space weather (min)")
axes[1].set_ylabel("Correlation with power")
axes[1].set_title("Cross-correlation with space weather")
axes[1].legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "fig3c_acf_ccf.png", dpi=150)
plt.close()

print("\nSaved engineered data and figures.")

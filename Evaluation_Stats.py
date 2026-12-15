from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "processed_data"
FIG_DIR = BASE_DIR / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Total_Solar_Power_W"
SUNLIT_THR = 0.5   # W, below this the panels are treated as in eclipse
BLOCK = 18         # 18 steps = 90 min, about one orbit
N_BOOT = 1000

df = pd.read_csv(OUT_DIR / "model_predictions_test.csv")
df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
y = df[TARGET].to_numpy()
preds = {c[5:]: df[c].to_numpy() for c in df.columns if c.startswith("pred_")}
errs = {k: np.abs(y - v) for k, v in preds.items()}
rng = np.random.default_rng(42)


def block_boot_mean(x, block=BLOCK, n_boot=N_BOOT):
    # resample whole blocks so that the autocorrelation of the errors is kept
    n = len(x)
    n_blocks = int(np.ceil(n / block))
    out = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n - block + 1, size=n_blocks)
        out[b] = np.concatenate([x[s:s + block] for s in starts])[:n].mean()
    return out


def dm_test(d, lags=BLOCK):
    # Diebold-Mariano with a Newey-West variance (handles autocorrelated loss differences)
    n, dc = len(d), d - d.mean()
    s = np.mean(dc * dc)
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * np.mean(dc[k:] * dc[:-k])
    stat = d.mean() / np.sqrt(s / n)
    return stat, 2 * stats.norm.sf(abs(stat))


# 1. Metrics with block-bootstrap confidence intervals
mean_power = y.mean()
sunlit_mean = y[y > SUNLIT_THR].mean()
rows = []
for name, p in preds.items():
    lo, hi = np.percentile(block_boot_mean(errs[name]), [2.5, 97.5])
    rows.append({
        "Model": name,
        "Test_MAE_W": round(errs[name].mean(), 4),
        "MAE_95CI_Low": round(lo, 4),
        "MAE_95CI_High": round(hi, 4),
        "Test_RMSE_W": round(root_mean_squared_error(y, p), 4),
        "Test_R2": round(r2_score(y, p), 4),
        "P95_AbsErr_W": round(np.percentile(errs[name], 95), 4),
        "MAE_pct_of_mean_power": round(errs[name].mean() / mean_power * 100, 2),
        "MAE_pct_of_sunlit_power": round(errs[name].mean() / sunlit_mean * 100, 2),
    })
eval_df = pd.DataFrame(rows)
print("=== TEST METRICS (95% CI from block bootstrap) ===")
print(eval_df.to_string(index=False))
print(f"Mean test power = {mean_power:.3f} W, mean sunlit power = {sunlit_mean:.3f} W")
eval_df.to_csv(OUT_DIR / "final_evaluation_metrics.csv", index=False)

# 2. Hypothesis tests. d = error(A) - error(B); positive d means B is better
print("\n=== STATISTICAL COMPARISON ===")
print("H0: mean absolute error of A and B is the same.  H1: they differ.")
pairs = [("Baseline_Ridge", "Advanced_HistGBDT"),
         ("Advanced_MLP_NeuralNet", "Advanced_HistGBDT"),
         ("Naive_Lag90m", "Advanced_HistGBDT"),
         ("Alt_RandomForest", "Advanced_HistGBDT"),
         ("Baseline_Ridge", "Advanced_MLP_NeuralNet")]
pairs = [(a, b) for a, b in pairs if a in errs and b in errs]

test_rows = []
for a, b in pairs:
    d = errs[a] - errs[b]
    t_stat, t_p = stats.ttest_rel(errs[a], errs[b])
    try:
        w_stat, w_p = stats.wilcoxon(errs[a], errs[b])
    except ValueError:
        w_stat, w_p = np.nan, np.nan
    dm_stat, dm_p = dm_test(d)
    lo, hi = np.percentile(block_boot_mean(d), [2.5, 97.5])
    test_rows.append({
        "A": a, "B": b,
        "mean_diff_W": round(d.mean(), 4),
        "diff_95CI_low": round(lo, 4), "diff_95CI_high": round(hi, 4),
        "error_reduction_pct": round(d.mean() / errs[a].mean() * 100, 1),
        "cohens_d": round(d.mean() / d.std(ddof=1), 3),
        "lag1_autocorr_of_d": round(pd.Series(d).autocorr(1), 3),
        "t_p": t_p, "wilcoxon_p": w_p, "DM_stat": round(dm_stat, 3), "DM_p": dm_p,
        "DM_p_bonferroni": min(1.0, dm_p * len(pairs)),
    })
tests_df = pd.DataFrame(test_rows)
with pd.option_context("display.float_format", "{:.3g}".format, "display.width", 250):
    print(tests_df.to_string(index=False))
print("\nNote: the t-test and Wilcoxon assume independent errors. The lag-1 autocorrelation above shows "
      "they are not, so their p-values are too optimistic. Trust the Diebold-Mariano p-value and the "
      "block-bootstrap interval instead.")
tests_df.to_csv(OUT_DIR / "stats_tests.csv", index=False)

# 3. Error by operating condition
main = [m for m in ["Baseline_Ridge", "Advanced_HistGBDT", "Advanced_MLP_NeuralNet"] if m in errs]
sun = y > SUNLIT_THR
step_ok = df["timestamp_utc"].diff() == pd.Timedelta(minutes=5)
trans = ((pd.Series(sun) != pd.Series(sun).shift(1)) & step_ok).to_numpy()
trans = trans | np.roll(trans, -1)  # the step before the change counts too

regimes = {
    "Quiet (SYM_H > -30)": df["SYM_H"].to_numpy() > -30,
    "Active (SYM_H <= -30)": df["SYM_H"].to_numpy() <= -30,
    "Sunlit": sun,
    "Eclipse": ~sun,
    "Eclipse transition": trans,
    "Steady state": ~trans,
}
reg_rows = []
for rname, mask in regimes.items():
    if mask.sum() == 0:
        continue
    row = {"Regime": rname, "n": int(mask.sum())}
    for m in errs:
        row[f"{m}_MAE_W"] = round(errs[m][mask].mean(), 4)
    reg_rows.append(row)
reg_df = pd.DataFrame(reg_rows)
print("\n=== MAE BY OPERATING CONDITION ===")
print(reg_df.to_string(index=False))
reg_df.to_csv(OUT_DIR / "regime_error_table.csv", index=False)

# error by orbital phase
phase = (np.arctan2(df["orbit_sin"], df["orbit_cos"]) + 2 * np.pi) % (2 * np.pi)
phase_bin = pd.cut(phase, np.linspace(0, 2 * np.pi, 13), labels=False, include_lowest=True)
phase_mae = pd.DataFrame({m: pd.Series(errs[m]).groupby(phase_bin).mean() for m in main})
print("\n=== MAE BY ORBITAL PHASE (12 bins) ===")
print(phase_mae.round(4).to_string())
phase_mae.to_csv(OUT_DIR / "phase_error_table.csv")

# worst cases of the best model
best = "Advanced_HistGBDT"
worst = df.assign(abs_err=errs[best], phase_deg=np.degrees(phase), transition=trans) \
    .nlargest(10, "abs_err")[["timestamp_utc", TARGET, f"pred_{best}", "abs_err", "SYM_H", "phase_deg", "transition"]]
print(f"\n=== 10 WORST PREDICTIONS ({best}) ===")
print(worst.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
worst.to_csv(OUT_DIR / "worst_cases_hgbr.csv", index=False)
print(f"Share of the 100 largest errors that fall on eclipse transitions: "
      f"{trans[np.argsort(errs[best])[-100:]].mean() * 100:.0f}%")

# 4. Figures
colors = {"Baseline_Ridge": "#7f8c8d", "Advanced_HistGBDT": "#1f77b4", "Advanced_MLP_NeuralNet": "#e67e22"}
labels = {"Baseline_Ridge": "Ridge", "Advanced_HistGBDT": "HistGBDT", "Advanced_MLP_NeuralNet": "MLP"}

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for m in main:
    axes[0].hist(errs[m], bins=35, alpha=0.6, label=labels[m], color=colors[m])
axes[0].set_xlabel("Absolute error (W)")
axes[0].set_ylabel("Count")
axes[0].set_title("Test absolute error distribution")
axes[0].legend(fontsize=8)
axes[0].grid(True, linestyle="--", alpha=0.35)

plot_reg = reg_df[reg_df["Regime"].isin(["Quiet (SYM_H > -30)", "Active (SYM_H <= -30)", "Sunlit",
                                         "Eclipse", "Eclipse transition"])]
x = np.arange(len(plot_reg))
w = 0.25
for i, m in enumerate(main):
    axes[1].bar(x + (i - 1) * w, plot_reg[f"{m}_MAE_W"], width=w, color=colors[m], label=labels[m])
axes[1].set_xticks(x)
axes[1].set_xticklabels([f"{r.Regime.split(' (')[0]}\n(n={r.n})" for r in plot_reg.itertuples()], fontsize=8)
axes[1].set_ylabel("MAE (W)")
axes[1].set_title("MAE by operating condition (test)")
axes[1].legend(fontsize=8)
axes[1].grid(axis="y", linestyle="--", alpha=0.35)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig5_error_and_regime_analysis.png", dpi=150)
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
p_best = preds[best]
axes[0].scatter(y, p_best, s=6, alpha=0.4)
lim = [0, max(y.max(), p_best.max())]
axes[0].plot(lim, lim, "r--")
axes[0].set_xlabel("Actual (W)")
axes[0].set_ylabel("Predicted (W)")
axes[0].set_title("HistGBDT: predicted vs actual")

axes[1].plot(df["timestamp_utc"], y - p_best, linewidth=0.6)
axes[1].axhline(0, color="k", linewidth=0.8)
axes[1].set_ylabel("Residual (W)")
axes[1].set_title("HistGBDT residuals over time")
axes[1].tick_params(axis="x", rotation=25)

for m in main:
    axes[2].plot(phase_mae.index, phase_mae[m], marker="o", color=colors[m], label=labels[m])
axes[2].set_xlabel("Orbital phase bin (12 bins)")
axes[2].set_ylabel("MAE (W)")
axes[2].set_title("MAE by orbital phase")
axes[2].legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig6_diagnostics.png", dpi=150)
plt.close()

print("\nSaved evaluation tables and figures.")

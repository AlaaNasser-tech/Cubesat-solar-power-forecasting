from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "processed_data"
FIG_DIR = BASE_DIR / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Total_Solar_Power_W"
SUNLIT_THR = 0.5     # W, same value as in the other scripts
STORM, ACTIVE = -100, -30
MARGIN_PCT = 2.0     # differences smaller than +-2% are treated as practically irrelevant
N_BOOT, N_PERM = 2000, 500

df = pd.read_csv(OUT_DIR / "cleaned_integrated_5m_may2024.csv")
df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
df = df.sort_values("timestamp_utc").reset_index(drop=True)

period_file = OUT_DIR / "orbit_period.txt"
PERIOD = float(period_file.read_text()) if period_file.exists() else 90.0

elapsed = (df["timestamp_utc"] - df["timestamp_utc"].iloc[0]).dt.total_seconds().to_numpy() / 60
df["orbit_block"] = np.floor(elapsed / PERIOD).astype(int)
df["phase_bin"] = np.floor((elapsed % PERIOD) / PERIOD * 36).astype(int)
df["sunlit"] = df[TARGET] > SUNLIT_THR
df["P2_over_P1"] = np.where(df["Panel1_Power_W"] > 0, df["Panel2_Power_W"] / df["Panel1_Power_W"], np.nan)
df["regime"] = pd.cut(df["SYM_H"], [-np.inf, STORM, ACTIVE, np.inf], labels=["Strong", "Moderate", "Quiet"])

print(f"Orbital period used: {PERIOD:.3f} min | min SYM_H = {df['SYM_H'].min():.1f} nT")

# 1. Does power differ between regimes? The eclipse share is checked first
#    because it can fake a difference
print("\n=== 1. POWER BY GEOMAGNETIC REGIME ===")
reg_rows = []
for name in ["Quiet", "Moderate", "Strong"]:
    g = df[df["regime"] == name]
    reg_rows.append({
        "regime": name, "n": len(g), "sunlit_share": round(g["sunlit"].mean(), 3),
        "mean_all_W": round(g[TARGET].mean(), 4), "median_all_W": round(g[TARGET].median(), 4),
        "mean_sunlit_W": round(g.loc[g["sunlit"], TARGET].mean(), 4),
    })
reg_table = pd.DataFrame(reg_rows)
print(reg_table.to_string(index=False))
reg_table.to_csv(OUT_DIR / "bonus_regime_table.csv", index=False)
print("Mean over all samples mixes eclipse and sunlight, so the sunlit-only numbers are the fair ones.")

groups = [df.loc[(df["regime"] == r) & df["sunlit"], TARGET] for r in ["Quiet", "Moderate", "Strong"]]
h, p_kw = stats.kruskal(*groups)
print(f"Kruskal-Wallis on sunlit power across the 3 regimes: H={h:.3f}, p={p_kw:.3g}")

sun = df[df["sunlit"]]
quiet = sun[sun["SYM_H"] > ACTIVE]
moderate = sun[(sun["SYM_H"] <= ACTIVE) & (sun["SYM_H"] > STORM)]
storm = sun[sun["SYM_H"] <= STORM]
storm_start, storm_end = storm["timestamp_utc"].min(), storm["timestamp_utc"].max()
near = quiet[(quiet["timestamp_utc"] >= storm_start - pd.Timedelta(days=3)) &
             (quiet["timestamp_utc"] <= storm_end + pd.Timedelta(days=3))]
print(f"Strong storm samples (sunlit): {len(storm)} between {storm_start} and {storm_end}")
print(f"Quiet reference: {len(quiet)} samples overall, {len(near)} within +-3 days of the storm")


def compare(ref, test, col):
    a, b = ref[col].dropna().to_numpy(), test[col].dropna().to_numpy()
    delta = b.mean() - a.mean()
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    _, p = stats.mannwhitneyu(a, b, alternative="two-sided")

    # block bootstrap over orbits, because neighbouring samples are not independent
    def block_sums(g):
        s = g.dropna(subset=[col]).groupby("orbit_block")[col].agg(["sum", "count"])
        return s["sum"].to_numpy(), s["count"].to_numpy()

    sa, ca = block_sums(ref)
    sb, cb = block_sums(test)
    rng = np.random.default_rng(42)
    boot = np.empty(N_BOOT)
    for i in range(N_BOOT):
        ia = rng.integers(0, len(sa), len(sa))
        ib = rng.integers(0, len(sb), len(sb))
        ma, mb = sa[ia].sum() / ca[ia].sum(), sb[ib].sum() / cb[ib].sum()
        boot[i] = (mb - ma) / ma * 100
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "variable": col, "ref_mean": round(a.mean(), 4), "test_mean": round(b.mean(), 4),
        "delta_pct": round(delta / a.mean() * 100, 2), "cohens_d": round(delta / pooled, 3),
        "MWU_p": p, "CI_low_pct": round(lo, 2), "CI_high_pct": round(hi, 2),
        "within_margin": bool(lo > -MARGIN_PCT and hi < MARGIN_PCT),
    }


# 2 and 3. Panels and V / I / P, strong storm vs quiet, sunlit samples only
variables = ["Total_Solar_Power_W", "Panel1_Power_W", "Panel2_Power_W",
             "Panel1_Voltage_V", "Panel1_Current_A", "Panel2_Voltage_V", "Panel2_Current_A", "P2_over_P1"]
comparisons = {
    "Strong storm vs all quiet": (quiet, storm),
    "Strong storm vs quiet +-3 days": (near, storm),
    "Moderate vs all quiet": (quiet, moderate),
}
all_rows = []
for label, (ref, test) in comparisons.items():
    print(f"\n=== 2/3. {label.upper()} (sunlit only, margin +-{MARGIN_PCT}%) ===")
    if len(ref) < 20 or len(test) < 20:
        print("Too few samples, skipped.")
        continue
    rows = [compare(ref, test, v) for v in variables]
    t = pd.DataFrame(rows)
    t.insert(0, "comparison", label)
    all_rows.append(t)
    with pd.option_context("display.float_format", "{:.4g}".format, "display.width", 220):
        print(t.drop(columns="comparison").to_string(index=False))
pd.concat(all_rows).to_csv(OUT_DIR / "bonus_group_tests.csv", index=False)

# same orbit phase only: storm minus quiet inside each of the 36 phase bins
diffs, weights = [], []
for pb, g in sun.groupby("phase_bin"):
    q, s = g[g["SYM_H"] > ACTIVE][TARGET], g[g["SYM_H"] <= STORM][TARGET]
    if len(q) >= 5 and len(s) >= 5:
        diffs.append(s.mean() - q.mean())
        weights.append(len(s))
if diffs:
    print(f"\nPhase-matched difference (storm - quiet, sunlit): {np.average(diffs, weights=weights):+.4f} W "
          f"over {len(diffs)} phase bins")

# by SYM_H level
print("\n=== Sunlit power by SYM_H level ===")
bins = [-np.inf, -250, -100, -30, np.inf]
names = ["<= -250", "-250..-100", "-100..-30", "> -30"]
lvl = pd.cut(sun["SYM_H"], bins, labels=names)
lvl_table = sun.groupby(lvl, observed=True)[TARGET].agg(["count", "mean", "std"]).round(4)
print(lvl_table.to_string())

# 4. Delayed relationships on the orbit-free residual of the sunlit power
full_idx = pd.date_range(df["timestamp_utc"].min(), df["timestamp_utc"].max(), freq="5min", tz="UTC")
g = df.set_index("timestamp_utc").reindex(full_idx)
g_elapsed = (g.index - g.index[0]).total_seconds().to_numpy() / 60
g["phase_bin"] = np.floor((g_elapsed % PERIOD) / PERIOD * 36).astype(int)
g_sun = g[TARGET] > SUNLIT_THR
clim = g.loc[g_sun].groupby("phase_bin")[TARGET].mean()
g["resid"] = np.where(g_sun, g[TARGET] - g["phase_bin"].map(clim), np.nan)

drivers = {
    "SYM_H": g["SYM_H"],
    "SW_speed": g["SW_speed (km/s)"],
    "log P10 flux": np.log1p(g["P10 (Protons/cm^2 - s^-1 - sr)"].clip(lower=0)),
}
lags = [0, 1, 3, 6, 12, 36, 72, 144, 288]  # 0 to 24 hours
rng = np.random.default_rng(42)
x = g["resid"].to_numpy()
corr_rows = []
for dname, series in drivers.items():
    for lag in lags:
        yv = series.shift(lag).to_numpy()
        m = ~np.isnan(x) & ~np.isnan(yv)
        r = np.corrcoef(x[m], yv[m])[0, 1]
        # null distribution from circularly shifted drivers (keeps their autocorrelation)
        null = []
        for _ in range(N_PERM):
            ys = np.roll(yv, int(rng.integers(300, len(yv) - 300)))
            mm = ~np.isnan(x) & ~np.isnan(ys)
            null.append(np.corrcoef(x[mm], ys[mm])[0, 1])
        p = (np.sum(np.abs(null) >= abs(r)) + 1) / (N_PERM + 1)
        corr_rows.append({"driver": dname, "lag_min": lag * 5, "r": round(r, 4), "perm_p": round(p, 3)})
corr_df = pd.DataFrame(corr_rows)
print("\n=== 4. RESIDUAL (orbit pattern removed) vs SPACE WEATHER AT DIFFERENT DELAYS ===")
print(corr_df.pivot(index="lag_min", columns="driver", values="r").to_string())
print("\nPermutation p-values:")
print(corr_df.pivot(index="lag_min", columns="driver", values="perm_p").to_string())
corr_df.to_csv(OUT_DIR / "bonus_lag_correlations.csv", index=False)

# inside the strong storm only
in_storm = (g["SYM_H"] <= STORM).to_numpy()
print("\nResidual vs SYM_H inside the strong-storm window only:")
for lag in [0, 6, 12]:
    yv = g["SYM_H"].shift(lag).to_numpy()
    m = in_storm & ~np.isnan(x) & ~np.isnan(yv)
    if m.sum() > 30:
        print(f"  lag {lag * 5:3d} min: r={np.corrcoef(x[m], yv[m])[0, 1]:+.4f} (n={m.sum()})")

# cumulative effect: daily sunlit mean vs daily minimum SYM_H
daily_p = sun.set_index("timestamp_utc")[TARGET].resample("1D").mean()
daily_s = df.set_index("timestamp_utc")["SYM_H"].resample("1D").min().reindex(daily_p.index)
ok = daily_p.notna() & daily_s.notna()
rho0, p0 = stats.spearmanr(daily_p[ok], daily_s[ok])
rho1, p1 = stats.spearmanr(daily_p.shift(-1)[ok & daily_p.shift(-1).notna()],
                           daily_s[ok & daily_p.shift(-1).notna()])
print(f"\nDaily sunlit power vs daily min SYM_H: rho={rho0:+.3f} (p={p0:.3f}), "
      f"next-day power: rho={rho1:+.3f} (p={p1:.3f}), n={int(ok.sum())} days")

# 5. Conclusion computed from the numbers above
main = pd.concat(all_rows)
ref_label = "Strong storm vs quiet +-3 days" if "Strong storm vs quiet +-3 days" in main["comparison"].values \
    else "Strong storm vs all quiet"
sel = main[main["comparison"] == ref_label].set_index("variable")
total = sel.loc["Total_Solar_Power_W"]
panels = sel.loc[["Panel1_Power_W", "Panel2_Power_W"]]
max_d = sel["cohens_d"].abs().max()
max_r = corr_df["r"].abs().max()
n_tests = len(corr_df)
min_p_adj = min(1.0, corr_df["perm_p"].min() * n_tests)
n_storm_orbits = storm["orbit_block"].nunique()

print("\n=== BONUS CONCLUSION (computed) ===")
print(f"Reference group: {ref_label} | storm orbits with sunlit data: {n_storm_orbits}")
print(f"Total power: change {total['delta_pct']:+.2f}% (95% CI {total['CI_low_pct']:+.2f} to {total['CI_high_pct']:+.2f}), "
      f"inside +-{MARGIN_PCT}%: {bool(total['within_margin'])}")
for v, r in panels.iterrows():
    print(f"{v}: change {r['delta_pct']:+.2f}% (95% CI {r['CI_low_pct']:+.2f} to {r['CI_high_pct']:+.2f}), "
          f"inside margin: {bool(r['within_margin'])}")
print(f"Largest |Cohen d| over all V/I/P variables = {max_d:.3f}")
print(f"Largest |r| between orbit-free residual and space weather = {max_r:.3f}; "
      f"smallest permutation p = {corr_df['perm_p'].min():.3f} (Bonferroni over {n_tests} tests: {min_p_adj:.2f})")

if bool(total["within_margin"]) and max_d < 0.2 and max_r < 0.1 and min_p_adj > 0.05:
    verdict = "No practically meaningful relationship between space weather and solar power in this data."
    if not bool(panels["within_margin"].all()):
        verdict += " One panel's interval is a little wider than the margin, so a change below about " \
                   f"{panels[['CI_low_pct', 'CI_high_pct']].abs().max().max():.1f}% cannot be excluded."
elif max_d < 0.5 and max_r < 0.3:
    verdict = "Weak or limited relationship, small compared with the orbital cycle."
elif max_d >= 0.5 or max_r >= 0.3:
    verdict = "Measurable relationship, needs a closer look."
else:
    verdict = "Insufficient evidence for a reliable conclusion."
print("Verdict:", verdict)
if min(p0, p1) < 0.05:
    print(f"Note: the daily-level correlation is significant (p={min(p0, p1):.3f}, only {int(ok.sum())} days). "
          "This can come from time-of-month effects and not from space weather.")
print(f"Caveat: there is one strong storm in the data ({n_storm_orbits} orbits with sunlit samples), "
      "so the intervals are wide and a larger study would be needed to exclude very small effects.")

# 6. Figures
fig, axes = plt.subplots(2, 1, figsize=(13, 6.8), sharex=True)
axes[0].plot(df["timestamp_utc"], df["SYM_H"], color="#8e44ad", linewidth=0.9, label="SYM_H (nT)")
axes[0].axhline(STORM, color="#e74c3c", linestyle="--", linewidth=1.0, label="Strong storm threshold (-100 nT)")
axes[0].set_ylabel("SYM_H (nT)")
axes[0].set_title("May 2024 geomagnetic activity vs solar array power")
axes[0].legend(loc="lower left", fontsize=8)
axes[0].grid(True, linestyle="--", alpha=0.35)
axes[1].plot(df["timestamp_utc"], df["Panel1_Power_W"], color="#1f77b4", linewidth=0.7, alpha=0.85, label="Panel 1")
axes[1].plot(df["timestamp_utc"], df["Panel2_Power_W"], color="#ff7f0e", linewidth=0.7, alpha=0.85, label="Panel 2")
axes[1].set_xlabel("Date (UTC)")
axes[1].set_ylabel("Panel power (W)")
axes[1].legend(loc="upper right", fontsize=8)
axes[1].grid(True, linestyle="--", alpha=0.35)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig2_bonus_storm_vs_panels.png", dpi=150)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
box_data = [quiet["Panel1_Power_W"], storm["Panel1_Power_W"], quiet["Panel2_Power_W"], storm["Panel2_Power_W"]]
bp = axes[0].boxplot(box_data, tick_labels=["P1 quiet", "P1 storm", "P2 quiet", "P2 storm"], patch_artist=True)
for patch, c in zip(bp["boxes"], ["#9ecae1", "#3182bd", "#fdd0a2", "#e6550d"]):
    patch.set_facecolor(c)
axes[0].set_ylabel("Sunlit panel power (W)")
axes[0].set_title("Sunlit power: quiet vs strong storm")
axes[0].grid(axis="y", linestyle="--", alpha=0.35)

for dname in drivers:
    sub = corr_df[corr_df["driver"] == dname]
    axes[1].plot(range(len(sub)), sub["r"], marker="o", label=dname)
axes[1].axhspan(-0.1, 0.1, color="gray", alpha=0.2, label="|r| < 0.1")
axes[1].axhline(0, color="k", linewidth=0.6)
axes[1].set_xticks(range(len(lags)))
axes[1].set_xticklabels([f"{l * 5}" for l in lags], rotation=45)
axes[1].set_xlabel("Delay of space weather (min)")
axes[1].set_ylabel("Correlation with orbit-free power residual")
axes[1].set_title("Delayed relationships (sunlit samples)")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig7_bonus_sunlit_and_lags.png", dpi=150)
plt.close()

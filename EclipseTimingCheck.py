from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "processed_data"
FIG_DIR = BASE_DIR / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Total_Solar_Power_W"
SUNLIT_THR = 0.5

period_file = OUT_DIR / "orbit_period.txt"
PERIOD = round(float(period_file.read_text()), 3) if period_file.exists() else 90.0

df = pd.read_csv(OUT_DIR / "cleaned_integrated_5m_may2024.csv", parse_dates=["timestamp_utc"])
df = df.sort_values("timestamp_utc").reset_index(drop=True)
t0 = df["timestamp_utc"].iloc[0]
df["elapsed_min"] = (df["timestamp_utc"] - t0).dt.total_seconds() / 60
df["sunlit"] = df[TARGET] > SUNLIT_THR
df["phase_min"] = np.mod(df["elapsed_min"], PERIOD)

# only look at consecutive rows that are exactly 5 min apart
step_ok = df["elapsed_min"].diff() == 5
prev_sun = df["sunlit"].shift(1)
entry = df[step_ok & (prev_sun == True) & (~df["sunlit"])].copy()   # first eclipse sample
exit_ = df[step_ok & (prev_sun == False) & (df["sunlit"])].copy()   # first sunlit sample
entry["event"], exit_["event"] = "eclipse_entry", "eclipse_exit"
ev = pd.concat([entry, exit_]).sort_values("timestamp_utc")[["timestamp_utc", "event", "phase_min"]]
ev["day"] = ev["timestamp_utc"].dt.floor("D")
ev.to_csv(OUT_DIR / "eclipse_timing.csv", index=False)

print(f"Period used: {PERIOD} min | events found: {len(entry)} entries, {len(exit_)} exits")
for name, g in ev.groupby("event"):
    print(f"\n{name}: phase (min within the orbit) at which it happens")
    print(g["phase_min"].round(1).value_counts().sort_index().to_string())
    daily = g.groupby("day")["phase_min"].agg(["mean", "std", "count"]).round(2)
    print("per-day mean / std of that phase (a drift shows up as a steady change in the mean):")
    print(daily.to_string())

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for name, c in [("eclipse_entry", "#c0392b"), ("eclipse_exit", "#2980b9")]:
    g = ev[ev["event"] == name]
    axes[0].scatter(g["timestamp_utc"], g["phase_min"], s=8, color=c, label=name, alpha=0.7)
axes[0].set_ylabel("Phase within orbit (min)")
axes[0].set_title("When eclipse entry / exit happens, orbit by orbit")
axes[0].tick_params(axis="x", rotation=25)
axes[0].legend(fontsize=8)
axes[0].grid(True, linestyle="--", alpha=0.35)

bins = np.arange(-2.5, PERIOD + 2.5, 5)
for name, c in [("eclipse_entry", "#c0392b"), ("eclipse_exit", "#2980b9")]:
    axes[1].hist(ev.loc[ev["event"] == name, "phase_min"], bins=bins, alpha=0.6, color=c, label=name)
axes[1].set_xlabel("Phase within orbit (min)")
axes[1].set_ylabel("Count")
axes[1].set_title("Distribution of the event phase")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig8_eclipse_timing.png", dpi=150)
plt.close()

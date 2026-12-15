import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "processed_data"
FIG_DIR = BASE_DIR / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Total_Solar_Power_W"

cand = pd.read_csv(OUT_DIR / "feature_candidates_all.csv", parse_dates=["timestamp_utc"])
sel = pd.read_csv(OUT_DIR / "engineered_features_5m_may2024.csv", parse_dates=["timestamp_utc"])
rank = pd.read_csv(OUT_DIR / "feature_selection_ranking.csv")

all_cands = [c for c in cand.columns if c not in ["timestamp_utc", TARGET]]
selected = [c for c in sel.columns if c not in ["timestamp_utc", TARGET]]
space_weather = [c for c in all_cands if not c.startswith(("power_", "orbit_", "day_"))]
ranked = [f for f in rank["feature"] if f in all_cands]

feature_sets = {
    "All candidates": all_cands,
    "Selected set": selected,
    "Selected without space weather": [c for c in selected if c not in space_weather],
    "Orbit + time only": [c for c in all_cands if c.startswith(("orbit_", "day_"))],
    "Power lags/rolling only": [c for c in all_cands if c.startswith("power_")],
    "Top 5 by MI": ranked[:5],
    "Top 10 by MI": ranked[:10],
}

# same chronological split as ModelDevelopment.py, ablation is judged on validation only
n = len(cand)
train = cand.iloc[: int(n * 0.70)]
val = cand.iloc[int(n * 0.70): int(n * 0.85)]

rows = []
for name, cols in feature_sets.items():
    t0 = time.perf_counter()
    hgb = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_depth=6,
                                        min_samples_leaf=20, random_state=42)
    hgb.fit(train[cols], train[TARGET])
    mae_h = mean_absolute_error(val[TARGET], np.clip(hgb.predict(val[cols]), 0, None))
    fit_s = time.perf_counter() - t0

    ridge = Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=1.0))])
    ridge.fit(train[cols], train[TARGET])
    mae_r = mean_absolute_error(val[TARGET], np.clip(ridge.predict(val[cols]), 0, None))

    rows.append({
        "feature_set": name,
        "n_features": len(cols),
        "Val_MAE_HistGBDT_W": round(mae_h, 4),
        "Val_MAE_Ridge_W": round(mae_r, 4),
        "HistGBDT_fit_s": round(fit_s, 3),
    })

res = pd.DataFrame(rows).sort_values("Val_MAE_HistGBDT_W").reset_index(drop=True)
print("=== FEATURE SET COMPARISON (validation MAE) ===")
print(res.to_string(index=False))
res.to_csv(OUT_DIR / "feature_ablation.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 4.5))
y = np.arange(len(res))
ax.barh(y - 0.2, res["Val_MAE_HistGBDT_W"], height=0.4, label="HistGBDT", color="#1f77b4")
ax.barh(y + 0.2, res["Val_MAE_Ridge_W"], height=0.4, label="Ridge", color="#7f8c8d")
ax.set_yticks(y)
ax.set_yticklabels([f"{r.feature_set} ({r.n_features})" for r in res.itertuples()], fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("Validation MAE (W)")
ax.set_title("Feature set comparison")
ax.legend()
ax.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig3d_feature_ablation.png", dpi=150)
plt.close()

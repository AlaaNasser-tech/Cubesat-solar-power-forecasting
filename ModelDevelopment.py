import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import ParameterGrid, TimeSeriesSplit, cross_val_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "processed_data"
FIG_DIR = BASE_DIR / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Total_Solar_Power_W"

df = pd.read_csv(OUT_DIR / "engineered_features_5m_may2024.csv")
df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
df = df.sort_values("timestamp_utc").reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in ["timestamp_utc", TARGET]]

# chronological 70 / 15 / 15 split, no shuffling
n = len(df)
train_end, val_end = int(n * 0.70), int(n * 0.85)
train_df, val_df, test_df = df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:]
X_train, y_train = train_df[feature_cols], train_df[TARGET]
X_val, y_val = val_df[feature_cols], val_df[TARGET]
X_test, y_test = test_df[feature_cols], test_df[TARGET]

print("Chronological split")
for nm, part in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
    print(f"  {nm}: {len(part)} rows, {part['timestamp_utc'].min()} -> {part['timestamp_utc'].max()}")


# small grid search on the validation set (test set is never touched here)
def make_ridge(alpha):
    return Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=alpha))])


def make_hgb(**p):
    return HistGradientBoostingRegressor(max_iter=250, random_state=42, **p)


def make_mlp(hidden_layer_sizes, alpha):
    # early stopping is off because sklearn shuffles its internal validation split,
    # which would ignore the time order
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", MLPRegressor(hidden_layer_sizes=hidden_layer_sizes, alpha=alpha,
                               max_iter=500, random_state=42)),
    ])


def make_rf():
    return RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=5,
                                 n_jobs=-1, random_state=42)


grids = {
    "Baseline_Ridge": (make_ridge, {"alpha": [0.01, 0.1, 1.0, 10.0, 100.0]}),
    "Advanced_HistGBDT": (make_hgb, {"learning_rate": [0.03, 0.05, 0.1],
                                     "max_depth": [4, 6, 8],
                                     "min_samples_leaf": [10, 20, 40]}),
    "Advanced_MLP_NeuralNet": (make_mlp, {"hidden_layer_sizes": [(32,), (64, 32)],
                                          "alpha": [1e-4, 1e-2]}),
}

best_params, tuning_rows = {}, []
for name, (maker, grid) in grids.items():
    best_mae = np.inf
    for params in ParameterGrid(grid):
        m = maker(**params).fit(X_train, y_train)
        mae = mean_absolute_error(y_val, np.clip(m.predict(X_val), 0, None))
        tuning_rows.append({"model": name, **{k: str(v) for k, v in params.items()}, "val_mae": round(mae, 4)})
        if mae < best_mae:
            best_mae, best_params[name] = mae, params
    print(f"Best {name}: {best_params[name]} (val MAE {best_mae:.4f} W)")
pd.DataFrame(tuning_rows).to_csv(OUT_DIR / "tuning_results.csv", index=False)

models = {name: grids[name][0](**best_params[name]) for name in grids}
models["Alt_RandomForest"] = make_rf()  # extra alternative, fixed settings

tscv = TimeSeriesSplit(n_splits=5)
results = []
val_preds_df = val_df[["timestamp_utc", TARGET, "SYM_H", "orbit_sin", "orbit_cos"]].copy()
test_preds_df = test_df[["timestamp_utc", TARGET, "SYM_H", "orbit_sin", "orbit_cos"]].copy()


def score_row(name, cv_mae, val_pred, test_pred, fit_time, infer_time):
    return {
        "Model": name,
        "CV_Train_MAE_W": round(cv_mae, 4) if cv_mae == cv_mae else np.nan,
        "Val_MAE_W": round(mean_absolute_error(y_val, val_pred), 4),
        "Val_RMSE_W": round(root_mean_squared_error(y_val, val_pred), 4),
        "Val_R2": round(r2_score(y_val, val_pred), 4),
        "Test_MAE_W": round(mean_absolute_error(y_test, test_pred), 4),
        "Test_RMSE_W": round(root_mean_squared_error(y_test, test_pred), 4),
        "Test_R2": round(r2_score(y_test, test_pred), 4),
        "Train_Time_s": round(fit_time, 4),
        "Test_Infer_ms": round(infer_time * 1000, 3),
    }


# no-learning baselines: repeat the last value, or the value one orbit ago
for name, col in [("Naive_Persistence_5m", "power_lag_5m"), ("Naive_Lag90m", "power_lag_90m")]:
    vp, tp = np.clip(X_val[col].to_numpy(), 0, None), np.clip(X_test[col].to_numpy(), 0, None)
    val_preds_df[f"pred_{name}"], test_preds_df[f"pred_{name}"] = vp, tp
    results.append(score_row(name, np.nan, vp, tp, 0.0, 0.0))

for name, est in models.items():
    cv_mae = -cross_val_score(est, X_train, y_train, cv=tscv, scoring="neg_mean_absolute_error").mean()

    t0 = time.perf_counter()
    est.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0

    val_pred = np.clip(est.predict(X_val), 0, None)
    t0 = time.perf_counter()
    test_pred = np.clip(est.predict(X_test), 0, None)
    infer_time = time.perf_counter() - t0

    val_preds_df[f"pred_{name}"], test_preds_df[f"pred_{name}"] = val_pred, test_pred
    results.append(score_row(name, cv_mae, val_pred, test_pred, fit_time, infer_time))

summary_df = pd.DataFrame(results)
print("\n=== MODEL COMPARISON (validation and test) ===")
print(summary_df.to_string(index=False))

summary_df.to_csv(OUT_DIR / "model_comparison_summary.csv", index=False)
val_preds_df.to_csv(OUT_DIR / "model_predictions_val.csv", index=False)
test_preds_df.to_csv(OUT_DIR / "model_predictions_test.csv", index=False)

# which features does HistGBDT really use? (permutation importance on validation)
imp = permutation_importance(models["Advanced_HistGBDT"], X_val, y_val, n_repeats=5, random_state=42,
                             scoring="neg_mean_absolute_error")
imp_df = pd.DataFrame({"feature": feature_cols, "mae_increase_W": imp.importances_mean,
                       "std": imp.importances_std}).sort_values("mae_increase_W", ascending=False)
print("\nPermutation importance (HistGBDT, validation):")
print(imp_df.round(4).to_string(index=False))
imp_df.to_csv(OUT_DIR / "permutation_importance_hgbr.csv", index=False)

top = imp_df.head(12).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(top["feature"], top["mae_increase_W"], xerr=top["std"], color="#1f77b4")
ax.set_xlabel("MAE increase when the feature is shuffled (W)")
ax.set_title("HistGBDT permutation importance (validation)")
ax.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig4b_permutation_importance.png", dpi=150)
plt.close()

# first 300 test steps (about 25 hours)
sample = test_preds_df.iloc[:300]
fig, ax = plt.subplots(figsize=(13, 4.8))
ax.plot(sample["timestamp_utc"], sample[TARGET], color="black", linewidth=1.4, label="Actual")
ax.plot(sample["timestamp_utc"], sample["pred_Baseline_Ridge"], "--", linewidth=1.1, label="Ridge")
ax.plot(sample["timestamp_utc"], sample["pred_Advanced_HistGBDT"], linewidth=1.2, label="HistGBDT")
ax.plot(sample["timestamp_utc"], sample["pred_Advanced_MLP_NeuralNet"], "-.", linewidth=1.2, label="MLP")
ax.set_xlabel("Date (test period, UTC)")
ax.set_ylabel("Total solar power (W)")
ax.set_title("Model predictions vs actual power (test window)")
ax.legend(fontsize=8)
ax.grid(True, linestyle="--", alpha=0.35)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig4_model_predictions_comparison.png", dpi=150)
plt.close()

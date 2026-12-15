# ORBITAL PULSE — CubeSat Solar Power & Space Weather Analysis

An end-to-end data engineering, feature selection, predictive modeling, and statistical validation pipeline analyzing Low Earth Orbit (LEO) CubeSat solar panel telemetry alongside GOES/OMNI space weather data during May 2024.

## Key Highlights
* **Data Integration & Hygiene:** Aligned 38,876 1-minute CubeSat telemetry records with 8,641 5-minute space weather observations into **7,766 clean UTC rows** (`5-min` cadence), removing sentinel flags and enforcing strict causal forward-filling.
* **Orbital & Feature Engineering:** Estimated the **90.0-minute** LEO orbital period strictly on the 70% training split and engineered 40 causal lag, rolling, cyclic orbital phase, and diurnal features.
* **Predictive Modeling:** Evaluated Ridge Regression, HistGBDT, Random Forest, and MLP Neural Networks on a strict chronological `70% / 15% / 15%` split (`n = 1,151` unseen test samples), achieving **0.3274 W** overall Test MAE with `HistGBDT` (**0.1350 W** in steady-state regimes) and reducing error by **33.7%** over Ridge (`DM = 12.41, p = 1.2e-34`).
* **Geomagnetic Storm Impact Study:** Demonstrated via sunlit-controlled testing and lag-correlation analysis (`0–1,440 min`) that the severe May 2024 geomagnetic storm (`SYM_H = -497 nT`) caused negligible change in mean sunlit solar power (**+0.29%**, `p = 0.558`).

## Repository Structure
* `DataCleaning_Preprocessing.py` — Timestamp alignment, sentinel/dead-channel filtering, physical power conservation checks, and causal 5-min resampling.
* `FeatureEngineering.py` — Training-set orbital period estimation, causal lag/rolling feature generation, and mutual information ranking.
* `FeatureAblation.py` — Systematic subset ablation evaluating orbital phase vs. space weather contributions.
* `ModelDevelopment.py` — Chronological splitting, `TimeSeriesSplit` hyperparameter tuning, and test predictions.
* `Evaluation_Stats.py` — Newey-West Diebold-Mariano tests, 90-min block bootstrap CIs, and operating regime/phase diagnostics.
* `EclipseTimingCheck.py` — Orbit-by-orbit eclipse entry/exit phase tracking across May 2024.
* `SP_BonusAnalysis.py` — Sunlit-controlled geomagnetic storm comparison and cross-lag residual correlations.
* `Decision_Log.md` — Full documentation of methodological safeguards and rejected alternatives.

## Team — ORBITAL PULSE
* **Ahmed Emad El-Din Ahmed** (`931260023`)
* **Alaa Nasser Gamal Abbas** (`931240039`)
* **Ehdaa Mohamed Ali El-Sayed Ahmed** (`931240056`)

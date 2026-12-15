# Technical Decision Log

Project: CubeSat solar power prediction and space-weather analysis (May 2024)
Team SHADOW SHIFT: Ahmed Emad El-Din Ahmed, Alaa Nasser Gamal Abbas, Ehdaa Mohamed Ali El-Sayed

Every decision below is implemented in the scripts named in the last column.

## 1. Data preparation

| # | Decision | Alternatives considered | Reason | Script |
|---|----------|-------------------------|--------|--------|
| 1 | Replace sentinels (-100000 in particle flux, -999.9 in proton density, -1000 in proton temperature) with NaN | Keep them as numbers; drop all affected rows | Sentinels are not measurements and would distort statistics; dropping rows would remove too much data | DataCleaning_Preprocessing.py |
| 2 | Drop channels that are 100% missing | Keep them as constant columns | They carry no information | DataCleaning_Preprocessing.py |
| 3 | Parse all timestamps as UTC; drop NaT rows and duplicate timestamps | Keep rows with invalid time | A row without a valid time cannot be aligned | DataCleaning_Preprocessing.py |
| 4 | Verify physical consistency: P vs V x I per panel, P1 + P2 vs total power, v_in_* vs panel voltages | Trust the raw columns | Detects unit, scaling and duplicate-column problems before modelling | DataCleaning_Preprocessing.py |
| 5 | Keep eclipse zeros; do not treat them as outliers | Remove IQR outliers | The power distribution is bimodal; zeros are physical eclipse samples | DataCleaning_Preprocessing.py |
| 6 | Sunlit threshold = 0.5 W | Other thresholds (0.05 to 1.0 W were compared) | Chosen from the bimodal histogram | DataCleaning_Preprocessing.py |
| 7 | Align 1-min telemetry to the 5-min space-weather grid using trailing (past-only) windows, inner merge | Centered windows; interpolate space weather to 1 min | Centered windows use future samples; inner merge keeps only real matches | DataCleaning_Preprocessing.py |
| 8 | Forward-fill space-weather gaps for at most 30 min | Linear interpolation; back-fill; long fills | Interpolation and back-fill use future values; long fills invent data | DataCleaning_Preprocessing.py |

## 2. Feature engineering

| # | Decision | Alternatives considered | Reason | Script |
|---|----------|-------------------------|--------|--------|
| 9 | Reindex to a full 5-min grid before building lags | shift() on the raw rows | A gap would silently turn shift(18) into more than 90 min | FeatureEngineering.py |
| 10 | Estimate the orbital period with a Fourier amplitude scan (80 to 105 min) on the training part only | Use the whole month; assume 90 min | Keeps the test set unseen | FeatureEngineering.py |
| 11 | Encode orbit phase and time of day as sin/cos | Raw phase value | The phase is circular; 89 min and 1 min are neighbours | FeatureEngineering.py |
| 12 | Lag and rolling features use past values only (rolling windows built on shift(1)) | Centered rolling windows | No future information | FeatureEngineering.py |
| 13 | Exclude same-time panel voltage, current, power and 5-min statistics from the candidates | Keep them | They are the target itself or derived from it (leakage) | FeatureEngineering.py |
| 14 | Feature selection (Pearson, F-test, mutual information, VIF) on the training part only | Use all rows | Avoids selection leakage | FeatureEngineering.py |
| 15 | Final set of 17 features, chosen with the ranking, redundancy check and ablation | All 40 candidates; top 5; top 10 | Interpretable and robust; the ablation shows orbit phase carries most of the signal and space weather adds less than 0.01 W | FeatureEngineering.py, FeatureAblation.py |
| 16 | Skewness of particle flux checked raw vs log1p | Always log-transform | Decision based on measured skewness and mutual information | FeatureEngineering.py |

## 3. Modelling and validation

| # | Decision | Alternatives considered | Reason | Script |
|---|----------|-------------------------|--------|--------|
| 17 | Chronological 70/15/15 split, no shuffling | Random split, random K-fold | Shuffling leaks the future into training | ModelDevelopment.py |
| 18 | Hyper-parameters tuned on the validation set only; test set used once at the end | Tune on test | Keeps the test estimate honest | ModelDevelopment.py |
| 19 | TimeSeriesSplit (5 folds) for training-part cross-validation | Standard K-fold | Respects time order | ModelDevelopment.py |
| 20 | Reference models: persistence (5 min), lag-90 min, Ridge | None | Show how much learning adds over trivial and linear solutions | ModelDevelopment.py |
| 21 | Advanced models: HistGradientBoosting and MLP; Random Forest as an extra alternative | LSTM/deep sequence models | Small dataset (about one month at 5 min); tree models handle step-like on/off behaviour and are fast | ModelDevelopment.py |
| 22 | MLP without early stopping | sklearn early stopping | Its internal validation split is shuffled and ignores time order | ModelDevelopment.py |
| 23 | Clip predictions at 0 W | No clipping | Power cannot be negative | ModelDevelopment.py |

## 4. Evaluation and statistics

| # | Decision | Alternatives considered | Reason | Script |
|---|----------|-------------------------|--------|--------|
| 24 | MAE as main metric, with RMSE, R2 and P95 error | R2 only | MAE is in watts and easy to interpret; RMSE shows large misses | Evaluation_Stats.py |
| 25 | Block bootstrap (18-step blocks, about one orbit) for confidence intervals | Ordinary bootstrap | Robust to autocorrelation | Evaluation_Stats.py |
| 26 | Diebold-Mariano test with Newey-West variance; Bonferroni over the compared pairs | Paired t-test, Wilcoxon | t-test and Wilcoxon assume independent errors; they are reported as cross-checks (lag-1 autocorrelation of the loss differences is only 0.01 to 0.05, so they agree with DM here, except Wilcoxon for Lag-90m vs HistGBDT) | Evaluation_Stats.py |
| 27 | Error analysed by regime: quiet/active, sunlit/eclipse, transition/steady, orbital phase | Overall MAE only | Shows where the model fails | Evaluation_Stats.py |
| 28 | Eclipse timing check | None | Explains why edge errors remain (see below) | EclipseTimingCheck.py |

## 5. Bonus: space weather vs solar power

| # | Decision | Alternatives considered | Reason | Script |
|---|----------|-------------------------|--------|--------|
| 29 | Compare sunlit samples only | All samples | The eclipse share differs by regime and would fake a difference | SP_BonusAnalysis.py |
| 30 | Block bootstrap by orbit, with a +-2% practical-equivalence margin | p-values only | Separates statistical from practical significance | SP_BonusAnalysis.py |
| 31 | Lagged correlation (0 to 24 h) on the orbit-free residual with a circular-shift permutation null | Plain correlation on raw power | Removes the orbital cycle and keeps the autocorrelation of the driver | SP_BonusAnalysis.py |
| 32 | Panels 1 and 2 and V, I, P analysed separately | Total power only | Checks that the evidence is consistent across measurements | SP_BonusAnalysis.py |

## Limitations

- One month of data and one strong storm: intervals are wide and very small effects cannot be excluded.
- 5-min sampling: eclipse entry and exit are ambiguous by one sample (entry at 45 or 50 min, exit at 0 or 5 min of the orbit, with no drift during the month), so part of the edge error cannot be removed.
- The test window (2024-05-23 22:30 to 2024-05-27 23:55) has only 109 geomagnetically active samples (SYM_H <= -30 nT) out of 1,151, and its minimum SYM_H is -53.6 nT. The strong storm therefore lies in the training period, and storm behaviour is judged only in the bonus analysis.
- Sunlit fluctuations of about 3.5 to 5.5 W are not tracked by the models, which predict a plateau near 4.4 W.

## Key results (from the exported tables)

- Test MAE (W) with 95% block-bootstrap CI: Persistence 0.655, Lag-90m 0.421, Ridge 0.494, HistGBDT 0.327 [0.303, 0.352], MLP 0.342, Random Forest 0.317.
- Ridge is worse than repeating the value from one orbit earlier.
- HistGBDT, MLP and Random Forest are statistically tied after Bonferroni correction (p = 0.41 and 0.25 against HistGBDT).
- Errors concentrate on eclipse transitions (about 1.0 W MAE vs 0.135 W in steady state); the 10 largest errors (3.9 to 4.8 W) are all transitions.
- The estimated orbital period is exactly 90.00 min; eclipse edges shift by one 5-min sample between orbits with no drift.
- Permutation importance (HistGBDT, validation): orbit_sin +1.99 W, power_lag_90m +0.061 W, SYM_H +0.0008 W, SW_speed +0.0018 W.
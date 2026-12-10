# Model card — Middlesex Hospital occupied beds

## Intended use
Historical weekly description and one-week-ahead prediction of reported staffed inpatient beds occupied at Middlesex Hospital (Middletown, CT). This is not a live monitor, not a clinical tool, and not a staffing or capacity recommendation.

## Target and horizon
Primary target: `inpatient_beds_used_7_day_avg`. Matching reported capacity: `inpatient_beds_7_day_avg`. Horizon: 1 week. Predictors are dated on or before the origin week. The model does not use the target week's occupied beds, either occupancy percentage, or a future capacity value.

The adult inpatient occupied and capacity series are a secondary comparison. They are not predictors of the staffed target.

## Splits
Model family is the fitted model with the lowest expanding-window MAE on target weeks before 2023-01-01, after at least 78 observed training targets. Persistence is always reported as A0 and is not eligible to be that family, because it cannot use the feature groups. Late pre-transition check: 2023-01-01 to 2023-09-24. Locked test: target weeks on or after 2023-10-08. The transition week 2023-10-01 is in neither scored window. Chosen fitted family: `ridge`. Seed: 42.

## This run
Selection: MAE 7.39, RMSE 9.26, R2 0.720, n 65

Post-transition test, full feature set (A5): MAE 8.12, RMSE 10.49, R2 -0.075, n 29

Post-transition test, target history only (A1): MAE 7.83, RMSE 10.21, R2 -0.017, n 29

Persistence (A0): MAE 7.67, RMSE 10.19, R2 -0.013, n 29

Late pre-transition, full feature set: MAE 6.41, RMSE 7.66, R2 0.161, n 39

Adult comparison on shared post-transition weeks, history only: staffed MAE 7.83, RMSE 10.21, R2 -0.017, n 29; adult MAE 7.79, RMSE 10.09, R2 0.007, n 29. Full feature set on that same shared sample: staffed MAE 8.12, RMSE 10.49, R2 -0.075, n 29; adult MAE 8.07, RMSE 10.45, R2 -0.066, n 29. Each model uses lags of its own target and that target's matching capacity series.

A4 and A5 use the same feature list. A5 does not add another eligible group. Deltas against A1 are predictive contribution under this protocol, not causal effects. R2 on these small windows is unstable.

## Residual band
Displayed interval: prediction plus the 10th to 90th percentile of selection-window residuals for A5 (-11.07 to 16.23 beds). It was not estimated on the test window.

## Limitations
215 weekly rows, three missing primary-target weeks, and no all-cause admission, discharge, length-of-stay, or staffing series. Reported capacity steps, including October 2023, are not explained by the file. Suppression sentinels are missing, not zero. The extract ends 2024-04-21.

## Software
{"numpy": "2.5.4", "pandas": "3.0.6", "scikit-learn": "1.10.0"}

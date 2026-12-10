# Middlesex Hospital digital twin

Weekly historical twin for Middlesex Hospital, Middletown, Connecticut.
The HHS extract has 215 Sunday collection weeks from 2020-03-15 through
2024-04-21. It is not a live feed.

The primary state is reported staffed inpatient beds
(`inpatient_beds_7_day_avg`) and staffed beds occupied
(`inpatient_beds_used_7_day_avg`). Occupancy is derived from those two
fields when both are present and capacity is positive. The adult inpatient
series is a secondary check.

The previous PMC simulation is in `legacy_pmc/` and is not imported here.

## Run

```bash
streamlit run healthcare_twin/app.py
python healthcare_twin/forecasting.py
python -m ablation.run --domain healthcare --seeds 1
```

`forecasting.py` rebuilds the modelling table from the raw extract and
writes `results/healthcare/`. It does not modify the raw CSV.

The one-week forecast compares persistence with ridge, random forest, and
gradient boosting on target weeks before 2023-01-01. Persistence stays the
baseline. The feature ablation uses the best of the three fitted models,
because persistence cannot show what an added feature does. The locked test
starts 2023-10-08. Deltas versus A1 are
predictive contribution under that protocol, not causal effects. The
October 2023 capacity step is shown without a stated cause.

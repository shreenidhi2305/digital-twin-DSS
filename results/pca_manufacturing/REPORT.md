# Manufacturing digital twin: PCA feature selection

PCA kept 9 components explaining 96.1% of the training variance.
Each component contributes the feature with its largest absolute loading that has not already been chosen.

| Component | Variance | Cumulative | Selected feature | Loading |
|---:|---:|---:|---|---:|
| PC1 | 0.422 | 0.422 | TP2_mean_5m | 0.287 |
| PC2 | 0.220 | 0.642 | Oil_temperature_std_5m | 0.326 |
| PC3 | 0.146 | 0.788 | Oil_temperature_mean_5m | 0.344 |
| PC4 | 0.057 | 0.845 | TP3_mean_5m | 0.449 |
| PC5 | 0.037 | 0.882 | DV_pressure_std_5m | 0.647 |
| PC6 | 0.029 | 0.911 | Oil_temperature | 0.324 |
| PC7 | 0.021 | 0.933 | Motor_current_std_5m | 0.689 |
| PC8 | 0.015 | 0.948 | d_TP3_per_s | 0.646 |
| PC9 | 0.013 | 0.961 | TP2_std_5m | -0.185 |

Test-period results, mean over 5 seed(s). Budget is the target alarm episodes per day.
AUROC and PR-AUC do not depend on the budget. Precision averages skip seeds with no alarm episodes.

| Budget | Metric | Without PCA (23) | With PCA (9) | Difference |
|---|---|---:|---:|---:|
| 0.5 | events_detected | 0.6000 | 0.2000 | -0.4000 |
| 0.5 | detected_E2 | 0.2000 | 0.0000 | -0.2000 |
| 0.5 | detected_E3 | 0.4000 | 0.0000 | -0.4000 |
| 0.5 | detected_E4 | 0.0000 | 0.2000 | +0.2000 |
| 0.5 | false_alarm_episodes_per_day | 0.2089 | 0.0536 | -0.1553 |
| 0.5 | episode_overlap_precision | 0.1061 | 0.0417 | -0.0644 |
| 0.5 | alarm_episodes | 16.2000 | 4.2000 | -12.0000 |
| 0.5 | threshold | 0.0328 | 0.0141 | -0.0187 |
| 1.0 | auroc | 0.9793 | 0.8025 | -0.1768 |
| 1.0 | pr_auc | 0.5411 | 0.0994 | -0.4417 |
| 1.0 | events_detected | 1.6000 | 1.4000 | -0.2000 |
| 1.0 | detected_E2 | 0.6000 | 0.4000 | -0.2000 |
| 1.0 | detected_E3 | 0.8000 | 0.2000 | -0.6000 |
| 1.0 | detected_E4 | 0.2000 | 0.8000 | +0.6000 |
| 1.0 | false_alarm_episodes_per_day | 0.2710 | 2.0780 | +1.8070 |
| 1.0 | episode_overlap_precision | 0.2113 | 0.0493 | -0.1620 |
| 1.0 | alarm_episodes | 25.2000 | 150.0000 | +124.8000 |
| 1.0 | threshold | 0.0261 | 0.0005 | -0.0256 |
| 2.0 | events_detected | 3.0000 | 1.6000 | -1.4000 |
| 2.0 | detected_E2 | 1.0000 | 0.4000 | -0.6000 |
| 2.0 | detected_E3 | 1.0000 | 0.4000 | -0.6000 |
| 2.0 | detected_E4 | 1.0000 | 0.8000 | -0.2000 |
| 2.0 | false_alarm_episodes_per_day | 1.5839 | 3.0351 | +1.4512 |
| 2.0 | episode_overlap_precision | 0.0700 | 0.0452 | -0.0249 |
| 2.0 | alarm_episodes | 117.8000 | 219.0000 | +101.2000 |
| 2.0 | threshold | 0.0053 | 0.0004 | -0.0049 |

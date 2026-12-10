# Ablation results

## Manufacturing

| Variant | Scenario | Metric | Mean | Std | Delta vs baseline |
|---|---|---|---:|---:|---:|
| full | 0.5 | alarm_episodes | 16.2000 | 4.5497 | 0.0000 |
| hidden_16 | 0.5 | alarm_episodes | 18.6000 | 14.0996 | 2.4000 |
| hidden_32 | 0.5 | alarm_episodes | 13.2000 | 8.6718 | -3.0000 |
| hidden_8 | 0.5 | alarm_episodes | 0.0000 | 0.0000 | -16.2000 |
| no_episode_merge | 0.5 | alarm_episodes | 278.6000 | 615.1478 | 262.4000 |
| signals_only | 0.5 | alarm_episodes | 34.4000 | 34.3846 | 18.2000 |
| full | 0.5 | episode_overlap_precision | 0.1061 | 0.1611 | 0.0000 |
| hidden_16 | 0.5 | episode_overlap_precision | 0.0093 | 0.0185 | -0.0968 |
| hidden_32 | 0.5 | episode_overlap_precision | 0.1362 | 0.0932 | 0.0302 |
| hidden_8 | 0.5 | episode_overlap_precision | -- | -- | -- |
| no_episode_merge | 0.5 | episode_overlap_precision | 0.0000 | 0.0000 | -0.1061 |
| signals_only | 0.5 | episode_overlap_precision | 0.0195 | 0.0192 | -0.0865 |
| full | 0.5 | events_detected | 0.6000 | 0.8944 | 0.0000 |
| hidden_16 | 0.5 | events_detected | 0.2000 | 0.4472 | -0.4000 |
| hidden_32 | 0.5 | events_detected | 1.4000 | 0.8944 | 0.8000 |
| hidden_8 | 0.5 | events_detected | 0.0000 | 0.0000 | -0.6000 |
| no_episode_merge | 0.5 | events_detected | 0.0000 | 0.0000 | -0.6000 |
| signals_only | 0.5 | events_detected | 0.6000 | 0.5477 | 0.0000 |
| full | 0.5 | false_alarm_episodes | 14.8000 | 5.6745 | 0.0000 |
| hidden_16 | 0.5 | false_alarm_episodes | 18.4000 | 13.9571 | 3.6000 |
| hidden_32 | 0.5 | false_alarm_episodes | 11.0000 | 6.8920 | -3.8000 |
| hidden_8 | 0.5 | false_alarm_episodes | 0.0000 | 0.0000 | -14.8000 |
| no_episode_merge | 0.5 | false_alarm_episodes | 278.6000 | 615.1478 | 263.8000 |
| signals_only | 0.5 | false_alarm_episodes | 33.6000 | 33.6497 | 18.8000 |
| full | 0.5 | false_alarm_episodes_per_day | 0.2089 | 0.0801 | 0.0000 |
| hidden_16 | 0.5 | false_alarm_episodes_per_day | 0.2598 | 0.1970 | 0.0508 |
| hidden_32 | 0.5 | false_alarm_episodes_per_day | 0.1553 | 0.0973 | -0.0536 |
| hidden_8 | 0.5 | false_alarm_episodes_per_day | 0.0000 | 0.0000 | -0.2089 |
| no_episode_merge | 0.5 | false_alarm_episodes_per_day | 3.9330 | 8.6840 | 3.7241 |
| signals_only | 0.5 | false_alarm_episodes_per_day | 0.4743 | 0.4750 | 0.2654 |
| full | 0.5 | false_alarm_rows | 1918.0000 | 2796.5701 | 0.0000 |
| hidden_16 | 0.5 | false_alarm_rows | 482.0000 | 470.3408 | -1436.0000 |
| hidden_32 | 0.5 | false_alarm_rows | 1647.6000 | 2148.2879 | -270.4000 |
| hidden_8 | 0.5 | false_alarm_rows | 0.0000 | 0.0000 | -1918.0000 |
| no_episode_merge | 0.5 | false_alarm_rows | 278.6000 | 615.1478 | -1639.4000 |
| signals_only | 0.5 | false_alarm_rows | 3358.0000 | 2163.9343 | 1440.0000 |
| full | 0.5 | raw_alarm_rows | 2089.0000 | 2662.0723 | 0.0000 |
| hidden_16 | 0.5 | raw_alarm_rows | 482.4000 | 470.7476 | -1606.6000 |
| hidden_32 | 0.5 | raw_alarm_rows | 2323.2000 | 2039.8708 | 234.2000 |
| hidden_8 | 0.5 | raw_alarm_rows | 0.0000 | 0.0000 | -2089.0000 |
| no_episode_merge | 0.5 | raw_alarm_rows | 278.6000 | 615.1478 | -1810.4000 |
| signals_only | 0.5 | raw_alarm_rows | 3502.0000 | 2033.5769 | 1413.0000 |
| full | 0.5 | threshold | 0.0328 | 0.0385 | 0.0000 |
| hidden_16 | 0.5 | threshold | 0.7358 | 0.3683 | 0.7030 |
| hidden_32 | 0.5 | threshold | 0.1342 | 0.0734 | 0.1014 |
| hidden_8 | 0.5 | threshold | 70.4927 | 22.9468 | 70.4599 |
| no_episode_merge | 0.5 | threshold | 0.1020 | 0.0990 | 0.0692 |
| signals_only | 0.5 | threshold | 0.0381 | 0.0433 | 0.0053 |
| full | 1.0 | alarm_episodes | 25.2000 | 12.4780 | 0.0000 |
| hidden_16 | 1.0 | alarm_episodes | 41.0000 | 38.7814 | 15.8000 |
| hidden_32 | 1.0 | alarm_episodes | 36.2000 | 13.3304 | 11.0000 |
| hidden_8 | 1.0 | alarm_episodes | 0.0000 | 0.0000 | -25.2000 |
| no_episode_merge | 1.0 | alarm_episodes | 384.8000 | 602.0164 | 359.6000 |
| signals_only | 1.0 | alarm_episodes | 51.6000 | 63.6459 | 26.4000 |
| full | 1.0 | episode_overlap_precision | 0.2113 | 0.1542 | 0.0000 |
| hidden_16 | 1.0 | episode_overlap_precision | 0.0109 | 0.0217 | -0.2004 |
| hidden_32 | 1.0 | episode_overlap_precision | 0.2091 | 0.1381 | -0.0021 |
| hidden_8 | 1.0 | episode_overlap_precision | -- | -- | -- |
| no_episode_merge | 1.0 | episode_overlap_precision | 0.0000 | 0.0000 | -0.2113 |
| signals_only | 1.0 | episode_overlap_precision | 0.0152 | 0.0174 | -0.1961 |
| full | 1.0 | events_detected | 1.6000 | 0.5477 | 0.0000 |
| hidden_16 | 1.0 | events_detected | 0.2000 | 0.4472 | -1.4000 |
| hidden_32 | 1.0 | events_detected | 2.0000 | 0.0000 | 0.4000 |
| hidden_8 | 1.0 | events_detected | 0.0000 | 0.0000 | -1.6000 |
| no_episode_merge | 1.0 | events_detected | 0.0000 | 0.0000 | -1.6000 |
| signals_only | 1.0 | events_detected | 0.6000 | 0.5477 | -1.0000 |
| full | 1.0 | false_alarm_episodes | 19.2000 | 7.1554 | 0.0000 |
| hidden_16 | 1.0 | false_alarm_episodes | 40.6000 | 38.7273 | 21.4000 |
| hidden_32 | 1.0 | false_alarm_episodes | 29.2000 | 13.6272 | 10.0000 |
| hidden_8 | 1.0 | false_alarm_episodes | 0.0000 | 0.0000 | -19.2000 |
| no_episode_merge | 1.0 | false_alarm_episodes | 384.8000 | 602.0164 | 365.6000 |
| signals_only | 1.0 | false_alarm_episodes | 50.8000 | 62.9103 | 31.6000 |
| full | 1.0 | false_alarm_episodes_per_day | 0.2710 | 0.1010 | 0.0000 |
| hidden_16 | 1.0 | false_alarm_episodes_per_day | 0.5731 | 0.5467 | 0.3021 |
| hidden_32 | 1.0 | false_alarm_episodes_per_day | 0.4122 | 0.1924 | 0.1412 |
| hidden_8 | 1.0 | false_alarm_episodes_per_day | 0.0000 | 0.0000 | -0.2710 |
| no_episode_merge | 1.0 | false_alarm_episodes_per_day | 5.4322 | 8.4986 | 5.1612 |
| signals_only | 1.0 | false_alarm_episodes_per_day | 0.7171 | 0.8881 | 0.4461 |
| full | 1.0 | false_alarm_rows | 3349.8000 | 3330.0342 | 0.0000 |
| hidden_16 | 1.0 | false_alarm_rows | 794.8000 | 548.4699 | -2555.0000 |
| hidden_32 | 1.0 | false_alarm_rows | 3431.6000 | 3357.9922 | 81.8000 |
| hidden_8 | 1.0 | false_alarm_rows | 0.0000 | 0.0000 | -3349.8000 |
| no_episode_merge | 1.0 | false_alarm_rows | 384.8000 | 602.0164 | -2965.0000 |
| signals_only | 1.0 | false_alarm_rows | 4163.6000 | 2066.4344 | 813.8000 |
| full | 1.0 | raw_alarm_rows | 4698.2000 | 2100.3747 | 0.0000 |
| hidden_16 | 1.0 | raw_alarm_rows | 795.8000 | 549.7860 | -3902.4000 |
| hidden_32 | 1.0 | raw_alarm_rows | 5516.0000 | 2328.2927 | 817.8000 |
| hidden_8 | 1.0 | raw_alarm_rows | 0.0000 | 0.0000 | -4698.2000 |
| no_episode_merge | 1.0 | raw_alarm_rows | 384.8000 | 602.0164 | -4313.4000 |
| signals_only | 1.0 | raw_alarm_rows | 4320.2000 | 2215.5396 | -378.0000 |
| full | 1.0 | threshold | 0.0261 | 0.0345 | 0.0000 |
| hidden_16 | 1.0 | threshold | 0.7121 | 0.3844 | 0.6861 |
| hidden_32 | 1.0 | threshold | 0.0891 | 0.0450 | 0.0630 |
| hidden_8 | 1.0 | threshold | 70.4927 | 22.9468 | 70.4667 |
| no_episode_merge | 1.0 | threshold | 0.0985 | 0.1025 | 0.0724 |
| signals_only | 1.0 | threshold | 0.0371 | 0.0442 | 0.0110 |
| full | 2.0 | alarm_episodes | 117.8000 | 85.8994 | 0.0000 |
| hidden_16 | 2.0 | alarm_episodes | 125.4000 | 40.2405 | 7.6000 |
| hidden_32 | 2.0 | alarm_episodes | 128.2000 | 31.8387 | 10.4000 |
| hidden_8 | 2.0 | alarm_episodes | 0.0000 | 0.0000 | -117.8000 |
| no_episode_merge | 2.0 | alarm_episodes | 384.8000 | 602.0164 | 267.0000 |
| signals_only | 2.0 | alarm_episodes | 149.0000 | 91.3783 | 31.2000 |
| full | 2.0 | episode_overlap_precision | 0.0700 | 0.0468 | 0.0000 |
| hidden_16 | 2.0 | episode_overlap_precision | 0.0063 | 0.0088 | -0.0637 |
| hidden_32 | 2.0 | episode_overlap_precision | 0.0483 | 0.0176 | -0.0217 |
| hidden_8 | 2.0 | episode_overlap_precision | -- | -- | -- |
| no_episode_merge | 2.0 | episode_overlap_precision | 0.0000 | 0.0000 | -0.0700 |
| signals_only | 2.0 | episode_overlap_precision | 0.0139 | 0.0133 | -0.0562 |
| full | 2.0 | events_detected | 3.0000 | 0.0000 | 0.0000 |
| hidden_16 | 2.0 | events_detected | 0.4000 | 0.5477 | -2.6000 |
| hidden_32 | 2.0 | events_detected | 2.8000 | 0.4472 | -0.2000 |
| hidden_8 | 2.0 | events_detected | 0.0000 | 0.0000 | -3.0000 |
| no_episode_merge | 2.0 | events_detected | 0.0000 | 0.0000 | -3.0000 |
| signals_only | 2.0 | events_detected | 1.4000 | 1.1402 | -1.6000 |
| full | 2.0 | false_alarm_episodes | 112.2000 | 85.8003 | 0.0000 |
| hidden_16 | 2.0 | false_alarm_episodes | 124.8000 | 40.3819 | 12.6000 |
| hidden_32 | 2.0 | false_alarm_episodes | 122.2000 | 31.6812 | 10.0000 |
| hidden_8 | 2.0 | false_alarm_episodes | 0.0000 | 0.0000 | -112.2000 |
| no_episode_merge | 2.0 | false_alarm_episodes | 384.8000 | 602.0164 | 272.6000 |
| signals_only | 2.0 | false_alarm_episodes | 147.0000 | 90.5953 | 34.8000 |
| full | 2.0 | false_alarm_episodes_per_day | 1.5839 | 1.2112 | 0.0000 |
| hidden_16 | 2.0 | false_alarm_episodes_per_day | 1.7618 | 0.5701 | 0.1779 |
| hidden_32 | 2.0 | false_alarm_episodes_per_day | 1.7251 | 0.4472 | 0.1412 |
| hidden_8 | 2.0 | false_alarm_episodes_per_day | 0.0000 | 0.0000 | -1.5839 |
| no_episode_merge | 2.0 | false_alarm_episodes_per_day | 5.4322 | 8.4986 | 3.8483 |
| signals_only | 2.0 | false_alarm_episodes_per_day | 2.0752 | 1.2789 | 0.4913 |
| full | 2.0 | false_alarm_rows | 11885.6000 | 8795.7375 | 0.0000 |
| hidden_16 | 2.0 | false_alarm_rows | 2670.8000 | 860.4567 | -9214.8000 |
| hidden_32 | 2.0 | false_alarm_rows | 10670.0000 | 7639.2783 | -1215.6000 |
| hidden_8 | 2.0 | false_alarm_rows | 0.0000 | 0.0000 | -11885.6000 |
| no_episode_merge | 2.0 | false_alarm_rows | 384.8000 | 602.0164 | -11500.8000 |
| signals_only | 2.0 | false_alarm_rows | 6272.4000 | 839.5792 | -5613.2000 |
| full | 2.0 | raw_alarm_rows | 23237.8000 | 13018.2858 | 0.0000 |
| hidden_16 | 2.0 | raw_alarm_rows | 2784.4000 | 1015.7856 | -20453.4000 |
| hidden_32 | 2.0 | raw_alarm_rows | 24592.4000 | 13204.9903 | 1354.6000 |
| hidden_8 | 2.0 | raw_alarm_rows | 0.0000 | 0.0000 | -23237.8000 |
| no_episode_merge | 2.0 | raw_alarm_rows | 384.8000 | 602.0164 | -22853.0000 |
| signals_only | 2.0 | raw_alarm_rows | 6593.2000 | 1048.7358 | -16644.6000 |
| full | 2.0 | threshold | 0.0053 | 0.0063 | 0.0000 |
| hidden_16 | 2.0 | threshold | 0.4237 | 0.0306 | 0.4184 |
| hidden_32 | 2.0 | threshold | 0.0268 | 0.0342 | 0.0215 |
| hidden_8 | 2.0 | threshold | 70.4927 | 22.9468 | 70.4874 |
| no_episode_merge | 2.0 | threshold | 0.0985 | 0.1025 | 0.0932 |
| signals_only | 2.0 | threshold | 0.0049 | 0.0029 | -0.0004 |
| full | none | auroc | 0.9793 | 0.0165 | 0.0000 |
| hidden_16 | none | auroc | 0.9603 | 0.0163 | -0.0191 |
| hidden_32 | none | auroc | 0.9838 | 0.0123 | 0.0045 |
| hidden_8 | none | auroc | 0.9850 | 0.0022 | 0.0057 |
| no_episode_merge | none | auroc | 0.9793 | 0.0165 | 0.0000 |
| signals_only | none | auroc | 0.9829 | 0.0016 | 0.0036 |
| full | none | pr_auc | 0.5411 | 0.2674 | 0.0000 |
| hidden_16 | none | pr_auc | 0.2964 | 0.0885 | -0.2447 |
| hidden_32 | none | pr_auc | 0.5763 | 0.2261 | 0.0352 |
| hidden_8 | none | pr_auc | 0.5068 | 0.0325 | -0.0343 |
| no_episode_merge | none | pr_auc | 0.5411 | 0.2674 | 0.0000 |
| signals_only | none | pr_auc | 0.4630 | 0.0104 | -0.0781 |

## Healthcare occupied-bed forecast

Deltas are against A1 on the same window. A negative MAE delta is a lower error. This is predictive contribution under the locked protocol, not a causal effect.

| Variant | Scenario | Metric | Mean | Std | Delta vs baseline |
|---|---|---|---:|---:|---:|
| A1 | adult_comparison | forecast_mae | 7.8346 | 0.0000 | 0.0000 |
| A1_adult | adult_comparison | forecast_mae | 7.7873 | 0.0000 | -0.0473 |
| A5 | adult_comparison | forecast_mae | 8.1185 | 0.0000 | 0.2839 |
| A5_adult | adult_comparison | forecast_mae | 8.0708 | 0.0000 | 0.2363 |
| A1 | adult_comparison | forecast_r2 | -0.0168 | 0.0000 | 0.0000 |
| A1_adult | adult_comparison | forecast_r2 | 0.0069 | 0.0000 | 0.0238 |
| A5 | adult_comparison | forecast_r2 | -0.0745 | 0.0000 | -0.0577 |
| A5_adult | adult_comparison | forecast_r2 | -0.0664 | 0.0000 | -0.0496 |
| A1 | adult_comparison | forecast_rmse | 10.2067 | 0.0000 | 0.0000 |
| A1_adult | adult_comparison | forecast_rmse | 10.0866 | 0.0000 | -0.1201 |
| A5 | adult_comparison | forecast_rmse | 10.4922 | 0.0000 | 0.2855 |
| A5_adult | adult_comparison | forecast_rmse | 10.4527 | 0.0000 | 0.2459 |
| A1 | adult_comparison | n_test | 29.0000 | 0.0000 | 0.0000 |
| A1_adult | adult_comparison | n_test | 29.0000 | 0.0000 | 0.0000 |
| A5 | adult_comparison | n_test | 29.0000 | 0.0000 | 0.0000 |
| A5_adult | adult_comparison | n_test | 29.0000 | 0.0000 | 0.0000 |
| A0 | late_pre | forecast_mae | 7.0744 | 0.0000 | 0.5376 |
| A1 | late_pre | forecast_mae | 6.5368 | 0.0000 | 0.0000 |
| A2 | late_pre | forecast_mae | 6.4519 | 0.0000 | -0.0849 |
| A2_no_regime | late_pre | forecast_mae | 6.4519 | 0.0000 | -0.0849 |
| A3 | late_pre | forecast_mae | 6.3123 | 0.0000 | -0.2245 |
| A4 | late_pre | forecast_mae | 6.4061 | 0.0000 | -0.1306 |
| A5 | late_pre | forecast_mae | 6.4061 | 0.0000 | -0.1306 |
| A0 | late_pre | forecast_r2 | -0.0813 | 0.0000 | -0.1574 |
| A1 | late_pre | forecast_r2 | 0.0761 | 0.0000 | 0.0000 |
| A2 | late_pre | forecast_r2 | 0.1519 | 0.0000 | 0.0758 |
| A2_no_regime | late_pre | forecast_r2 | 0.1519 | 0.0000 | 0.0758 |
| A3 | late_pre | forecast_r2 | 0.1678 | 0.0000 | 0.0917 |
| A4 | late_pre | forecast_r2 | 0.1614 | 0.0000 | 0.0852 |
| A5 | late_pre | forecast_r2 | 0.1614 | 0.0000 | 0.0852 |
| A0 | late_pre | forecast_rmse | 8.6968 | 0.0000 | 0.6580 |
| A1 | late_pre | forecast_rmse | 8.0388 | 0.0000 | 0.0000 |
| A2 | late_pre | forecast_rmse | 7.7020 | 0.0000 | -0.3368 |
| A2_no_regime | late_pre | forecast_rmse | 7.7020 | 0.0000 | -0.3368 |
| A3 | late_pre | forecast_rmse | 7.6296 | 0.0000 | -0.4092 |
| A4 | late_pre | forecast_rmse | 7.6590 | 0.0000 | -0.3798 |
| A5 | late_pre | forecast_rmse | 7.6590 | 0.0000 | -0.3798 |
| A0 | late_pre | n_test | 39.0000 | 0.0000 | 0.0000 |
| A1 | late_pre | n_test | 39.0000 | 0.0000 | 0.0000 |
| A2 | late_pre | n_test | 39.0000 | 0.0000 | 0.0000 |
| A2_no_regime | late_pre | n_test | 39.0000 | 0.0000 | 0.0000 |
| A3 | late_pre | n_test | 39.0000 | 0.0000 | 0.0000 |
| A4 | late_pre | n_test | 39.0000 | 0.0000 | 0.0000 |
| A5 | late_pre | n_test | 39.0000 | 0.0000 | 0.0000 |
| A0 | post_test | forecast_mae | 7.6655 | 0.0000 | -0.1691 |
| A1 | post_test | forecast_mae | 7.8346 | 0.0000 | 0.0000 |
| A2 | post_test | forecast_mae | 8.5169 | 0.0000 | 0.6823 |
| A2_no_regime | post_test | forecast_mae | 8.6575 | 0.0000 | 0.8229 |
| A3 | post_test | forecast_mae | 8.1975 | 0.0000 | 0.3629 |
| A4 | post_test | forecast_mae | 8.1185 | 0.0000 | 0.2839 |
| A5 | post_test | forecast_mae | 8.1185 | 0.0000 | 0.2839 |
| A0 | post_test | forecast_r2 | -0.0126 | 0.0000 | 0.0042 |
| A1 | post_test | forecast_r2 | -0.0168 | 0.0000 | 0.0000 |
| A2 | post_test | forecast_r2 | -0.1158 | 0.0000 | -0.0990 |
| A2_no_regime | post_test | forecast_r2 | -0.1795 | 0.0000 | -0.1626 |
| A3 | post_test | forecast_r2 | -0.0883 | 0.0000 | -0.0715 |
| A4 | post_test | forecast_r2 | -0.0745 | 0.0000 | -0.0577 |
| A5 | post_test | forecast_r2 | -0.0745 | 0.0000 | -0.0577 |
| A0 | post_test | forecast_rmse | 10.1854 | 0.0000 | -0.0213 |
| A1 | post_test | forecast_rmse | 10.2067 | 0.0000 | 0.0000 |
| A2 | post_test | forecast_rmse | 10.6920 | 0.0000 | 0.4852 |
| A2_no_regime | post_test | forecast_rmse | 10.9926 | 0.0000 | 0.7859 |
| A3 | post_test | forecast_rmse | 10.5594 | 0.0000 | 0.3527 |
| A4 | post_test | forecast_rmse | 10.4922 | 0.0000 | 0.2855 |
| A5 | post_test | forecast_rmse | 10.4922 | 0.0000 | 0.2855 |
| A0 | post_test | n_test | 29.0000 | 0.0000 | 0.0000 |
| A1 | post_test | n_test | 29.0000 | 0.0000 | 0.0000 |
| A2 | post_test | n_test | 29.0000 | 0.0000 | 0.0000 |
| A2_no_regime | post_test | n_test | 29.0000 | 0.0000 | 0.0000 |
| A3 | post_test | n_test | 29.0000 | 0.0000 | 0.0000 |
| A4 | post_test | n_test | 29.0000 | 0.0000 | 0.0000 |
| A5 | post_test | n_test | 29.0000 | 0.0000 | 0.0000 |

## Architecture capability matrix

| Domain | Question | Model only | Full twin |
|---|---|---:|---:|
| manufacturing | reconstruction anomaly score | 1 | 1 |
| manufacturing | row-level AUROC and PR-AUC | 1 | 1 |
| manufacturing | false-alarm budget set on validation episodes | 0 | 1 |
| manufacturing | 30-minute alarm episodes | 0 | 1 |
| manufacturing | reported-event detection | 0 | 1 |
| manufacturing | episode-overlap precision | 0 | 1 |
| manufacturing | false-alarm episodes per observed day | 0 | 1 |
| healthcare | one-week occupied-bed forecast (MAE, R2) | 1 | 1 |
| healthcare | reported occupied beds and staffed capacity | 0 | 1 |
| healthcare | derived occupancy, labelled as derived | 0 | 1 |
| healthcare | October 2023 capacity step shown without a cause | 0 | 1 |
| healthcare | hypothetical capacity scenario | 0 | 1 |
| healthcare | feature-group ablation on a shared chronological test | 0 | 1 |
| healthcare | adult versus staffed target comparison | 0 | 1 |

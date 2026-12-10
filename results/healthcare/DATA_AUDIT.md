# Middlesex Hospital data audit

Hospital: MIDDLESEX HOSPITAL, MIDDLETOWN, CT.
Rows: 215. Weekly collection dates 2020-03-15 through 2024-04-21.
Corrected weeks retained: 9.
Raw extract SHA-256: `7bab3a5f805a63ac4bd92bf34c444bb435d5b34a3963c3ff277e9875da4ae85b`.

The raw extract is not imputed. Suppression sentinels are missing only in the modelling table.
Staffed occupancy is occupied staffed beds divided by reported staffed beds, and only when both are present and capacity is positive. It is a derived value.
Adult inpatient occupancy is derived the same way and is a secondary series.

On 198 weeks where both occupied-bed series are present, the maximum absolute difference is 2.30 beds.
On those weeks the maximum absolute capacity difference is 9.20 beds.

Reported staffed capacity changes on the week of 2023-10-01. The extract does not establish whether that step is operational, definitional, or administrative. 29 later weeks stay at the new level.

## Field coverage

| Field | Reported weeks | Missing or suppressed | Of which suppressed | Blank |
|---|---:|---:|---:|---:|
| `inpatient_beds_7_day_avg` | 212 | 3 | 0 | 3 |
| `inpatient_beds_used_7_day_avg` | 212 | 3 | 0 | 3 |
| `all_adult_hospital_inpatient_beds_7_day_avg` | 198 | 17 | 0 | 17 |
| `all_adult_hospital_inpatient_bed_occupied_7_day_avg` | 198 | 17 | 0 | 17 |
| `total_icu_beds_7_day_avg` | 215 | 0 | 0 | 0 |
| `icu_beds_used_7_day_avg` | 198 | 17 | 0 | 17 |
| `previous_day_admission_adult_covid_confirmed_7_day_sum` | 186 | 29 | 12 | 17 |
| `previous_day_total_ed_visits_7_day_sum` | 198 | 17 | 0 | 17 |

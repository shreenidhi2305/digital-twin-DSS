"""Paths and locked forecasting choices for the Middlesex Hospital twin."""

from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
RAW_PATH = DATA_DIR / "middlesex_hospital_raw_215.csv"
MODELING_PATH = DATA_DIR / "middlesex_hospital_modeling.csv"
RESULTS_DIR = APP_DIR.parent / "results" / "healthcare"

HOSPITAL_NAME = "MIDDLESEX HOSPITAL"
CITY = "MIDDLETOWN"
STATE = "CT"

TARGET = "inpatient_beds_used_7_day_avg"
CAPACITY = "inpatient_beds_7_day_avg"
ADULT_TARGET = "all_adult_hospital_inpatient_bed_occupied_7_day_avg"
ADULT_CAPACITY = "all_adult_hospital_inpatient_beds_7_day_avg"
ICU_CAPACITY = "total_icu_beds_7_day_avg"
ICU_USED = "icu_beds_used_7_day_avg"
COVID_ADMISSIONS = "previous_day_admission_adult_covid_confirmed_7_day_sum"
ED_VISITS = "previous_day_total_ed_visits_7_day_sum"

PRIMARY_OCCUPANCY = "staffed_occupancy_pct_derived"
ADULT_OCCUPANCY = "adult_occupancy_pct_derived"

SERIES_START = "2020-03-15"
SERIES_END = "2024-04-21"
EXPECTED_ROWS = 215
EXPECTED_RAW_COLUMNS = 106
SUPPRESSION_SENTINEL = -999999
TRANSITION_WEEK = "2023-10-01"

HORIZON_WEEKS = 1
TARGET_LAGS = (1, 2, 4)
MIN_TRAIN_OBSERVED = 78
SEED = 42

SELECTION_END = "2023-01-01"
LATE_PRE_START = "2023-01-01"
LATE_PRE_END = "2023-09-24"
POST_TEST_START = "2023-10-08"

RIDGE_ALPHA = 1.0
RF_TREES = 200
RF_DEPTH = 4
RF_MIN_LEAF = 5
GB_TREES = 100
GB_DEPTH = 2
GB_LEARNING_RATE = 0.05

OCCUPANCY_WARNING = 85.0
OCCUPANCY_CRITICAL = 95.0
OCCUPANCY_SCORE_FLOOR = 50.0
OCCUPANCY_SCORE_CEILING = 100.0
RESIDUAL_LOW_Q = 0.10
RESIDUAL_HIGH_Q = 0.90

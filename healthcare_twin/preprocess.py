"""
Rebuild the Middlesex modelling table from the raw extract.

The raw CSV is read and hashed. This module never writes it. Suppression
sentinels become missing only in the modelling table. Occupancy percentages
are computed here and are not treated as reported measurements.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

import config

VALUE_FIELDS = (
    config.CAPACITY,
    config.TARGET,
    config.ADULT_CAPACITY,
    config.ADULT_TARGET,
    config.ICU_CAPACITY,
    config.ICU_USED,
    config.COVID_ADMISSIONS,
    config.ED_VISITS,
)

# Counts from the data dictionary, checked on every load.
EXPECTED_MISSING_OR_SUPPRESSED = {
    config.CAPACITY: 3,
    config.TARGET: 3,
    config.ADULT_CAPACITY: 17,
    config.ADULT_TARGET: 17,
    config.ICU_CAPACITY: 0,
    config.ICU_USED: 17,
    config.ED_VISITS: 17,
}
EXPECTED_COVID_BLANK = 17
EXPECTED_COVID_SUPPRESSED = 12
EXPECTED_SUPPRESSED = {
    "total_adult_patients_hospitalized_confirmed_and_suspected_covid_7_day_avg": 33,
    "total_adult_patients_hospitalized_confirmed_covid_7_day_avg": 43,
    config.COVID_ADMISSIONS: 12,
    "previous_day_admission_adult_covid_suspected_7_day_sum": 21,
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fail(message: str) -> None:
    raise ValueError(f"Middlesex validation failed: {message}")


def parse_numeric(series: pd.Series, field: str) -> tuple[pd.Series, pd.Series]:
    """Return (values, suppressed). Sentinels and blanks become missing."""
    text = series.fillna("").astype(str).str.strip()
    compact = text.str.replace(",", "", regex=False)
    suppressed = compact.isin({str(config.SUPPRESSION_SENTINEL), f"{config.SUPPRESSION_SENTINEL}.0"})
    blank = text.eq("") | text.str.lower().isin({"nan", "none", "null"})
    convertible = ~(suppressed | blank)
    parsed = pd.to_numeric(compact.where(convertible), errors="coerce")
    junk = convertible & parsed.isna() & compact.ne("")
    if junk.any():
        sample = text.loc[junk].unique()[:5].tolist()
        _fail(f"{field} has non-numeric values that are not the suppression sentinel: {sample}")
    if (parsed == config.SUPPRESSION_SENTINEL).any():
        _fail(f"{field} still contains the suppression sentinel after parsing")
    return parsed.astype(float), suppressed


def derived_occupancy(occupied: pd.Series, capacity: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=occupied.index, dtype=float)
    valid = occupied.notna() & capacity.notna() & (capacity > 0)
    out.loc[valid] = occupied.loc[valid] / capacity.loc[valid] * 100.0
    return out


def load_raw(path: Path | None = None) -> pd.DataFrame:
    path = Path(path or config.RAW_PATH)
    if not path.is_file():
        _fail(f"raw extract not found at {path}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if frame.shape != (config.EXPECTED_ROWS, config.EXPECTED_RAW_COLUMNS):
        _fail(
            f"raw extract must be {config.EXPECTED_ROWS} rows by "
            f"{config.EXPECTED_RAW_COLUMNS} columns, found {frame.shape}"
        )
    names = set(frame["hospital_name"].str.strip().unique())
    if names != {config.HOSPITAL_NAME}:
        _fail(f"raw extract must contain only {config.HOSPITAL_NAME}, found {names}")
    return frame


def _assert_calendar(dates: pd.Series) -> None:
    if dates.duplicated().any():
        _fail("collection_week has duplicate dates")
    if not dates.is_monotonic_increasing:
        _fail("collection_week is not sorted")
    if str(dates.iloc[0].date()) != config.SERIES_START or str(dates.iloc[-1].date()) != config.SERIES_END:
        _fail(
            f"date range must be {config.SERIES_START} to {config.SERIES_END}, "
            f"found {dates.iloc[0].date()} to {dates.iloc[-1].date()}"
        )
    gaps = dates.diff().dt.days.iloc[1:]
    if not (gaps == 7).all():
        _fail(f"dates are not spaced by 7 days; gap counts {gaps.value_counts().to_dict()}")
    if not (dates.dt.dayofweek == 6).all():
        _fail("collection weeks must fall on Sunday")


def _assert_capacity_step(frame: pd.DataFrame) -> None:
    lookup = frame.set_index("collection_week")[config.CAPACITY]
    checks = {
        pd.Timestamp("2023-09-24"): (160.0, 175.0),
        pd.Timestamp("2023-10-01"): (190.0, 210.0),
        pd.Timestamp("2023-10-08"): (210.0, 230.0),
    }
    for day, (low, high) in checks.items():
        if day not in lookup.index or pd.isna(lookup.loc[day]):
            _fail(f"staffed capacity is missing on {day.date()}, so the capacity step cannot be checked")
        value = float(lookup.loc[day])
        if not low <= value <= high:
            _fail(
                f"staffed capacity on {day.date()} is {value}, outside the expected "
                f"reported-capacity step range {low} to {high}"
            )


def _assert_occupancy(occupied: pd.Series, capacity: pd.Series, occupancy: pd.Series, label: str) -> None:
    should = occupied.notna() & capacity.notna() & (capacity > 0)
    if not occupancy.notna().equals(should):
        _fail(f"{label} must be present exactly when both inputs are present and capacity is positive")
    leaked = occupancy.notna() & (capacity.isna() | occupied.isna() | (capacity <= 0))
    if leaked.any():
        _fail(f"{label} was filled when an input was missing or capacity was not positive")


def build_modeling_frame(raw: pd.DataFrame) -> pd.DataFrame:
    dates = pd.to_datetime(raw["collection_week"], format="%m/%d/%Y", errors="coerce")
    if dates.isna().any():
        _fail("collection_week contains a date that is not MM/DD/YYYY")
    _assert_calendar(dates)

    out = pd.DataFrame({
        "hospital_pk": raw["hospital_pk"].str.strip(),
        "hospital_name": raw["hospital_name"].str.strip(),
        "collection_week": dates,
        "state": raw["state"].str.strip(),
        "city": raw["city"].str.strip(),
        "ccn": raw["ccn"].str.strip(),
        "is_corrected": raw["is_corrected"].str.strip().str.lower().eq("true"),
    })
    if int(out["is_corrected"].sum()) != 9:
        _fail(f"expected 9 corrected weeks, found {int(out['is_corrected'].sum())}")
    if set(out["hospital_pk"].unique()) != {"070020"} or set(out["ccn"].unique()) != {"070020"}:
        _fail("hospital_pk and ccn must both be the text value 070020 on every row")
    if not (out["city"] == config.CITY).all() or not (out["state"] == config.STATE).all():
        _fail("city or state is not Middlesex Hospital's Middletown, CT identity")

    for field in VALUE_FIELDS:
        if field not in raw.columns:
            _fail(f"raw extract is missing {field}")
        values, suppressed = parse_numeric(raw[field], field)
        out[field] = values
        out[f"{field}_missing"] = values.isna().astype(int)
        out[f"{field}_suppressed"] = suppressed.astype(int)
        if not (out[f"{field}_missing"] == values.isna().astype(int)).all():
            _fail(f"missing indicator does not match nulls for {field}")

    for field, expected in EXPECTED_MISSING_OR_SUPPRESSED.items():
        found = int(out[field].isna().sum())
        if found != expected:
            _fail(f"{field} should have {expected} missing modelling values, found {found}")

    covid_suppressed = int(out[f"{config.COVID_ADMISSIONS}_suppressed"].sum())
    covid_blank = int((out[config.COVID_ADMISSIONS].isna() & ~out[f"{config.COVID_ADMISSIONS}_suppressed"].astype(bool)).sum())
    if covid_suppressed != EXPECTED_COVID_SUPPRESSED or covid_blank != EXPECTED_COVID_BLANK:
        _fail(
            f"COVID admissions should have {EXPECTED_COVID_BLANK} blanks and "
            f"{EXPECTED_COVID_SUPPRESSED} suppressed weeks, found {covid_blank} and {covid_suppressed}"
        )

    for field, expected in EXPECTED_SUPPRESSED.items():
        _, suppressed = parse_numeric(raw[field], field)
        found = int(suppressed.sum())
        if found != expected:
            _fail(f"{field} should still show {expected} suppression sentinels in the raw file, found {found}")

    out[config.PRIMARY_OCCUPANCY] = derived_occupancy(out[config.TARGET], out[config.CAPACITY])
    out[config.ADULT_OCCUPANCY] = derived_occupancy(out[config.ADULT_TARGET], out[config.ADULT_CAPACITY])
    _assert_occupancy(out[config.TARGET], out[config.CAPACITY], out[config.PRIMARY_OCCUPANCY], config.PRIMARY_OCCUPANCY)
    _assert_occupancy(out[config.ADULT_TARGET], out[config.ADULT_CAPACITY], out[config.ADULT_OCCUPANCY], config.ADULT_OCCUPANCY)
    if int(out[config.PRIMARY_OCCUPANCY].notna().sum()) != 212:
        _fail("staffed occupancy should be defined on 212 weeks")
    if int(out[config.ADULT_OCCUPANCY].notna().sum()) != 198:
        _fail("adult occupancy should be defined on 198 weeks")

    transition = pd.Timestamp(config.TRANSITION_WEEK)
    out["capacity_regime"] = np.where(
        out["collection_week"].eq(transition),
        "transition_week_2023_10_01",
        np.where(out["collection_week"].gt(transition), "post_transition", "pre_transition"),
    )
    # 1 from the transition week onward, including every later week. It is not a one-week spike.
    out["capacity_transition_flag"] = out["collection_week"].ge(transition).astype(int)
    _assert_capacity_step(out)

    numeric = out.select_dtypes(include="number")
    if (numeric == config.SUPPRESSION_SENTINEL).any().any():
        _fail("a suppression sentinel remained in a numeric modelling column")
    return out


def write_modeling_table(frame: pd.DataFrame, path: Path | None = None) -> Path:
    path = Path(path or config.MODELING_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    exported = frame.copy()
    exported["collection_week"] = exported["collection_week"].dt.strftime("%Y-%m-%d")
    exported.to_csv(path, index=False)
    return path


def prepare(raw_path: Path | None = None, modeling_path: Path | None = None) -> pd.DataFrame:
    """Validate the raw extract, rebuild the modelling table, and write it."""
    raw_path = Path(raw_path or config.RAW_PATH)
    before = file_sha256(raw_path)
    raw = load_raw(raw_path)
    frame = build_modeling_frame(raw)
    write_modeling_table(frame, modeling_path)
    after = file_sha256(raw_path)
    if before != after:
        _fail("the raw extract changed while the modelling table was built")
    return frame

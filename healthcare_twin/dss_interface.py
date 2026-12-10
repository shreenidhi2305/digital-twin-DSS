"""Evidence packet for the fused DSS. No staffing recommendation is inferred."""

from __future__ import annotations

import math

import pandas as pd

import config
import data_loader


def occupancy_operational_score(occupancy_pct: float | None) -> float | None:
    """Headroom below full occupancy, on an assumed 50–100% scale.

    100 means derived occupancy is at or below 50%. 0 means it is at or above 100%.
    This is a fusion-layer input, not a measured readiness rating.
    """
    if occupancy_pct is None or not math.isfinite(occupancy_pct):
        return None
    if occupancy_pct <= config.OCCUPANCY_SCORE_FLOOR:
        return 100.0
    if occupancy_pct >= config.OCCUPANCY_SCORE_CEILING:
        return 0.0
    span = config.OCCUPANCY_SCORE_CEILING - config.OCCUPANCY_SCORE_FLOOR
    return 100.0 * (config.OCCUPANCY_SCORE_CEILING - occupancy_pct) / span


def _status(occupancy_pct: float | None) -> str:
    if occupancy_pct is None or not math.isfinite(occupancy_pct):
        return "Warning"
    if occupancy_pct >= config.OCCUPANCY_CRITICAL:
        return "Critical"
    if occupancy_pct >= config.OCCUPANCY_WARNING:
        return "Warning"
    return "Healthy"


def _metric(study: dict, variant: str, scenario: str, column: str):
    table = study["metrics"]
    row = table[(table["variant"] == variant) & (table["scenario"] == scenario)]
    if row.empty or pd.isna(row.iloc[0][column]):
        return None
    return float(row.iloc[0][column])


def build_evidence(frame: pd.DataFrame, study: dict) -> dict:
    end = frame.iloc[-1]
    occupied = data_loader.latest_reported(frame, config.TARGET)
    capacity = data_loader.latest_reported(frame, config.CAPACITY)
    occupancy = data_loader.latest_reported(frame, config.PRIMARY_OCCUPANCY)
    icu_used = data_loader.latest_reported(frame, config.ICU_USED)
    icu_capacity = data_loader.latest_reported(frame, config.ICU_CAPACITY)
    status = _status(occupancy)
    flags = [
        f"Historical weekly extract through {config.SERIES_END}. Not a live hospital feed.",
        "Reported staffed capacity steps on 2023-10-01. This file does not establish the cause.",
    ]
    if occupancy is None:
        flags.append("Staffed occupancy is not reported on the last week.")
    elif occupancy >= config.OCCUPANCY_WARNING:
        flags.append(
            f"Derived occupancy is above the assumed {config.OCCUPANCY_WARNING:.0f}% reference line used for this status."
        )
    mae = _metric(study, "A5", "post_test", "forecast_mae")
    if mae is not None:
        flags.append(
            f"One-week-ahead full-model MAE on the post-transition test is {mae:.1f} beds "
            f"({study['chosen_model']})."
        )
    recommendation = (
        "Read the latest reported occupied beds and reported staffed beds separately. "
        "Derived occupancy is their ratio and is not itself a reported measurement. "
        "The October 2023 capacity step is unexplained by this extract. "
        "The one-week forecast scores a historical model. It is not an instruction to open beds, "
        "close beds, or change staffing."
    )
    return {
        "domain": "healthcare",
        "twin_entity": config.HOSPITAL_NAME,
        "scenario": "historical",
        "as_of": str(end["collection_week"].date()),
        "status_hint": status,
        "occupied_staffed_beds": occupied,
        "reported_staffed_capacity": capacity,
        "derived_occupancy_pct": occupancy,
        "icu_beds_used": icu_used,
        "icu_capacity": icu_capacity,
        "operational_score_input": occupancy_operational_score(occupancy),
        "forecast_mae_beds": mae,
        "forecast_rmse_beds": _metric(study, "A5", "post_test", "forecast_rmse"),
        "forecast_r2": _metric(study, "A5", "post_test", "forecast_r2"),
        "forecast_n": _metric(study, "A5", "post_test", "n_test"),
        "forecast_horizon_weeks": config.HORIZON_WEEKS,
        "forecast_model": study["chosen_model"],
        "capacity_regime": end["capacity_regime"],
        "risk_flags": flags,
        "recommendation": recommendation,
        "notes": (
            "Occupied beds and capacity are reported HHS 7-day averages. "
            "Occupancy percentage is derived. Adult inpatient fields are a secondary check "
            "and are not the forecast target."
        ),
    }

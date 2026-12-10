"""Load and describe the Middlesex weekly extract."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import config
import preprocess


def load_modeling_frame(raw_path: Path | None = None, modeling_path: Path | None = None) -> pd.DataFrame:
    """Rebuild the modelling table from the raw extract and return it."""
    frame = preprocess.prepare(raw_path, modeling_path)
    frame["collection_week"] = pd.to_datetime(frame["collection_week"])
    return frame.sort_values("collection_week").reset_index(drop=True)


def latest_reported(frame: pd.DataFrame, column: str):
    series = frame[column]
    if series.iloc[-1] is None or pd.isna(series.iloc[-1]):
        return None
    return float(series.iloc[-1])


def quality_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for field in preprocess.VALUE_FIELDS:
        missing = int(frame[field].isna().sum())
        suppressed = int(frame[f"{field}_suppressed"].sum())
        rows.append({
            "field": field,
            "reported_weeks": int(frame[field].notna().sum()),
            "missing_or_suppressed_weeks": missing,
            "suppressed_weeks": suppressed,
            "blank_weeks": missing - suppressed,
        })
    return pd.DataFrame(rows)


def audit_summary(frame: pd.DataFrame) -> dict:
    occupied = frame[[config.TARGET, config.ADULT_TARGET]].dropna()
    capacity = frame[[config.CAPACITY, config.ADULT_CAPACITY]].dropna()
    occupied_gap = (occupied[config.TARGET] - occupied[config.ADULT_TARGET]).abs()
    capacity_gap = (capacity[config.CAPACITY] - capacity[config.ADULT_CAPACITY]).abs()
    return {
        "hospital": config.HOSPITAL_NAME,
        "city": config.CITY,
        "state": config.STATE,
        "rows": int(len(frame)),
        "start": str(frame["collection_week"].iloc[0].date()),
        "end": str(frame["collection_week"].iloc[-1].date()),
        "corrected_weeks": int(frame["is_corrected"].sum()),
        "staffed_occupancy_weeks": int(frame[config.PRIMARY_OCCUPANCY].notna().sum()),
        "adult_occupancy_weeks": int(frame[config.ADULT_OCCUPANCY].notna().sum()),
        "occupied_overlap_weeks": int(len(occupied)),
        "occupied_max_abs_diff": float(occupied_gap.max()) if len(occupied) else None,
        "capacity_max_abs_diff": float(capacity_gap.max()) if len(capacity) else None,
        "transition_week": config.TRANSITION_WEEK,
        "post_transition_weeks": int((frame["capacity_regime"] == "post_transition").sum()),
        "raw_sha256": preprocess.file_sha256(config.RAW_PATH),
    }


def write_audit(frame: pd.DataFrame, destination=None) -> None:
    destination = config.RESULTS_DIR if destination is None else destination
    destination.mkdir(parents=True, exist_ok=True)
    summary = audit_summary(frame)
    quality = quality_table(frame)
    quality.to_csv(destination / "data_quality.csv", index=False)
    lines = [
        "# Middlesex Hospital data audit",
        "",
        f"Hospital: {summary['hospital']}, {summary['city']}, {summary['state']}.",
        f"Rows: {summary['rows']}. Weekly collection dates {summary['start']} through {summary['end']}.",
        f"Corrected weeks retained: {summary['corrected_weeks']}.",
        f"Raw extract SHA-256: `{summary['raw_sha256']}`.",
        "",
        "The raw extract is not imputed. Suppression sentinels are missing only in the modelling table.",
        "Staffed occupancy is occupied staffed beds divided by reported staffed beds, and only when both are present and capacity is positive. It is a derived value.",
        "Adult inpatient occupancy is derived the same way and is a secondary series.",
        "",
        f"On {summary['occupied_overlap_weeks']} weeks where both occupied-bed series are present, the maximum absolute difference is {summary['occupied_max_abs_diff']:.2f} beds.",
        f"On those weeks the maximum absolute capacity difference is {summary['capacity_max_abs_diff']:.2f} beds.",
        "",
        f"Reported staffed capacity changes on the week of {summary['transition_week']}. The extract does not establish whether that step is operational, definitional, or administrative. {summary['post_transition_weeks']} later weeks stay at the new level.",
        "",
        "## Field coverage",
        "",
        "| Field | Reported weeks | Missing or suppressed | Of which suppressed | Blank |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in quality.itertuples(index=False):
        lines.append(
            f"| `{row.field}` | {row.reported_weeks} | {row.missing_or_suppressed_weeks} | {row.suppressed_weeks} | {row.blank_weeks} |"
        )
    lines.append("")
    (destination / "DATA_AUDIT.md").write_text("\n".join(lines), encoding="utf-8")

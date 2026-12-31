"""
Load the MetroPT-3 tables the published SAE was trained on.

The dashboard feature code in manufacturing_twin/dt/features/metropt3.py is a
later reconstruction (count-based windows, load duty from DV_eletric). It is
not bit-matched to the training table. This loader reads the training
package tables: features.parquet, eval_index.parquet, sensors_clean.parquet,
and failure_events.csv. Row order is the chronological order of those tables.

If those files are absent, features are rebuilt from the MetroPT-3 CSV with
the training-script rules (time-based trailing windows, load duty = fraction
of samples in the loaded operating state). Rebuilt features are checked
against the package when both are present.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ablation.paths import MANUFACTURING_DIR

FULL_FEATURES = (
    "TP2", "TP3", "H1", "DV_pressure", "Oil_temperature", "Motor_current",
    "COMP", "DV_eletric", "tp3_minus_h1", "d_TP3_per_s", "load_duty_30m",
    "TP2_mean_5m", "TP2_std_5m", "TP3_mean_5m", "TP3_std_5m",
    "H1_mean_5m", "H1_std_5m", "DV_pressure_mean_5m", "DV_pressure_std_5m",
    "Oil_temperature_mean_5m", "Oil_temperature_std_5m",
    "Motor_current_mean_5m", "Motor_current_std_5m",
)
SIGNAL_FEATURES = FULL_FEATURES[:8]
ANALOG = ("TP2", "TP3", "H1", "DV_pressure", "Oil_temperature", "Motor_current")

TRAIN_START = pd.Timestamp("2020-02-01")
VAL_START = pd.Timestamp("2020-04-18")
TEST_START = pd.Timestamp("2020-05-29")
SEGMENT_GAP_S = 30.0
BUFFER_H = 24

# Counts written into the published run_config.json. A mismatch means the
# tables are not the ones the frozen model was trained on.
EXPECTED_MODEL_VALID = 1_490_230
EXPECTED_TRAIN_FIT = 547_296
EXPECTED_VAL_FIT = 248_594


def split_of(timestamps: pd.Series) -> np.ndarray:
    """Chronological split. Train [1 Feb, 18 Apr), val [18 Apr, 29 May), else test."""
    ts = pd.to_datetime(timestamps)
    return np.select(
        [ts < VAL_START, ts < TEST_START],
        ["train", "validation"],
        default="test",
    )


def feature_names(mode: str | tuple[str, ...]) -> tuple[str, ...]:
    if isinstance(mode, tuple):
        unknown = [name for name in mode if name not in FULL_FEATURES]
        if unknown or not mode:
            raise ValueError(f"invalid feature subset: {mode}")
        return mode
    if mode == "full":
        return FULL_FEATURES
    if mode == "signals":
        return SIGNAL_FEATURES
    raise ValueError("features mode must be 'full' or 'signals'")


@dataclass
class MetroStudyData:
    """In-memory study tables. Built once and reused across variants."""

    timestamp: np.ndarray
    ts_s: np.ndarray
    segment: np.ndarray
    dt_prev: np.ndarray
    split: np.ndarray
    label: np.ndarray
    event_id: np.ndarray
    model_valid: np.ndarray
    values: np.ndarray  # float32, columns = FULL_FEATURES
    events: pd.DataFrame
    source: str

    def matrix(self, mode: str | tuple[str, ...]) -> np.ndarray:
        names = feature_names(mode)
        index = [FULL_FEATURES.index(name) for name in names]
        return self.values[:, index]


def _epoch_seconds(timestamps: pd.Series) -> np.ndarray:
    delta = pd.to_datetime(timestamps) - pd.Timestamp("1970-01-01")
    return delta.dt.total_seconds().to_numpy(np.float64)


def _package_files(data_dir: Path) -> dict[str, Path]:
    root = data_dir
    nested = data_dir / "data"
    base = nested if (nested / "features.parquet").is_file() else root
    return {
        "features": base / "features.parquet",
        "eval": base / "eval_index.parquet",
        "clean": base / "sensors_clean.parquet",
        "events": base / "failure_events.csv",
    }


def resolve_data_dir(data_dir: Path | None) -> Path | None:
    """Package directory, else METROPT_PACKAGE_DIR, else None (rebuild from CSV)."""
    if data_dir is not None:
        return Path(data_dir)
    env = os.environ.get("METROPT_PACKAGE_DIR")
    if env:
        return Path(env)
    candidate = MANUFACTURING_DIR / "data"
    if (candidate / "features.parquet").is_file() or (candidate / "data" / "features.parquet").is_file():
        return candidate
    return None


def _from_package(data_dir: Path) -> MetroStudyData:
    files = _package_files(data_dir)
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "MetroPT training tables are incomplete. Expected features.parquet, "
            "eval_index.parquet, sensors_clean.parquet, and failure_events.csv. Missing: "
            + ", ".join(missing)
        )
    features = pd.read_parquet(files["features"])
    evaluation = pd.read_parquet(files["eval"])
    clean = pd.read_parquet(files["clean"], columns=["timestamp", "dt_prev_s"])
    events = pd.read_csv(files["events"], parse_dates=["reported_start_time", "effective_end_time"])
    if not (len(features) == len(evaluation) == len(clean)):
        raise ValueError("feature, eval, and clean tables have different lengths")
    if not (
        np.array_equal(features["timestamp"].to_numpy(), evaluation["timestamp"].to_numpy())
        and np.array_equal(features["timestamp"].to_numpy(), clean["timestamp"].to_numpy())
    ):
        raise ValueError("training tables are not row-aligned on timestamp")
    values = features.loc[:, list(FULL_FEATURES)].to_numpy(np.float32)
    finite = np.isfinite(values).all(axis=1)
    model_valid = features["feat_valid"].to_numpy(dtype=bool) & finite
    labels = evaluation["label_class"].to_numpy()
    split = evaluation["split"].to_numpy()
    _check_counts(model_valid, split, labels)
    event_id = evaluation["event_id"].astype("object").where(evaluation["event_id"].notna(), None).to_numpy()
    return MetroStudyData(
        timestamp=features["timestamp"].to_numpy(),
        ts_s=_epoch_seconds(features["timestamp"]),
        segment=features["segment_id"].to_numpy(),
        dt_prev=clean["dt_prev_s"].to_numpy(np.float64),
        split=split,
        label=labels,
        event_id=event_id,
        model_valid=model_valid,
        values=values,
        events=events,
        source=str(files["features"]),
    )


def _check_counts(model_valid: np.ndarray, split: np.ndarray, labels: np.ndarray) -> None:
    train_fit = (split == "train") & model_valid & (labels == "outside_unverified")
    val_fit = (split == "validation") & model_valid & (labels == "outside_unverified")
    counts = (int(model_valid.sum()), int(train_fit.sum()), int(val_fit.sum()))
    expected = (EXPECTED_MODEL_VALID, EXPECTED_TRAIN_FIT, EXPECTED_VAL_FIT)
    if counts != expected:
        raise ValueError(
            f"Row counts {counts} do not match the published run "
            f"(model-valid, train-fit, val-fit) = {expected}. "
            "The ablation would not be comparable to the frozen model."
        )


def _csv_path() -> Path:
    from stream import resolve_data_path
    return resolve_data_path(None)


def rebuild_from_csv(csv_path: Path | None = None) -> MetroStudyData:
    """
    Training-script feature rules, applied to the MetroPT-3 CSV.

    load_duty_30m is the trailing 30-minute mean of the loaded state
    (motor current >= 1 A and COMP inactive), not the mean of DV_eletric.
    5-minute mean and sample std use a time window with at least 15 samples.
    """
    path = Path(csv_path) if csv_path is not None else _csv_path()
    raw = pd.read_csv(path, index_col=0)
    timestamps = pd.to_datetime(raw["timestamp"], format="%Y-%m-%d %H:%M:%S")
    frame = raw.drop(columns="timestamp").reset_index(drop=True)
    frame.insert(0, "timestamp", timestamps.to_numpy())
    dt = frame["timestamp"].diff().dt.total_seconds()
    frame["dt_prev_s"] = dt.astype("float32")
    frame["segment_id"] = (dt > SEGMENT_GAP_S).cumsum().astype("int32")
    loaded = np.where(frame["Motor_current"].to_numpy() < 1, 0, np.where(frame["COMP"].to_numpy() == 1, 0, 1))
    frame["loaded"] = loaded.astype("float32")
    frame["tp3_minus_h1"] = (frame["TP3"] - frame["H1"]).astype("float32")
    frame["d_TP3_per_s"] = (frame.groupby("segment_id")["TP3"].diff() / frame["dt_prev_s"]).astype("float32")
    indexed = frame.set_index("timestamp")
    for name in ANALOG:
        rolled = indexed.groupby("segment_id")[name].rolling("5min", min_periods=15)
        frame[f"{name}_mean_5m"] = rolled.mean().to_numpy(dtype=np.float32)
        frame[f"{name}_std_5m"] = rolled.std().to_numpy(dtype=np.float32)
    duty = indexed.groupby("segment_id")["loaded"].rolling("30min", min_periods=90).mean()
    frame["load_duty_30m"] = duty.to_numpy(dtype=np.float32)
    core = [f"{name}_{stat}_5m" for name in ANALOG for stat in ("mean", "std")] + ["d_TP3_per_s"]
    feat_valid = frame[core].notna().all(axis=1).to_numpy()
    values = frame.loc[:, list(FULL_FEATURES)].to_numpy(np.float32)
    model_valid = feat_valid & np.isfinite(values).all(axis=1)
    split = split_of(frame["timestamp"])
    labels, event_ids, events = _label_frame(frame["timestamp"])
    return MetroStudyData(
        timestamp=frame["timestamp"].to_numpy(),
        ts_s=_epoch_seconds(frame["timestamp"]),
        segment=frame["segment_id"].to_numpy(),
        dt_prev=frame["dt_prev_s"].to_numpy(np.float64),
        split=split,
        label=labels,
        event_id=event_ids,
        model_valid=model_valid,
        values=values,
        events=events,
        source=str(path),
    )


def _label_frame(timestamps: pd.Series):
    """Reported intervals and the 24 h exclusion buffer. Test events are labels, not inputs."""
    events = pd.DataFrame([
        {"event_id": "E1", "reported_start_time": "2020-04-18 00:00:00", "effective_end_time": "2020-04-18 23:59:59",
         "maintenance_time_parsed": pd.NaT, "observed_time_fraction": 0.9959, "largest_gap_inside_s": 352.0,
         "maintenance_notes": "", "split_period": "validation"},
        {"event_id": "E2", "reported_start_time": "2020-05-29 23:30:00", "effective_end_time": "2020-05-30 06:00:59",
         "maintenance_time_parsed": pd.NaT, "observed_time_fraction": 1.0, "largest_gap_inside_s": 0.0,
         "maintenance_notes": "Maintenance on 30Apr at 12:00", "split_period": "test"},
        {"event_id": "E3", "reported_start_time": "2020-06-05 10:00:00", "effective_end_time": "2020-06-07 14:30:59",
         "maintenance_time_parsed": "2020-06-08 16:00:00", "observed_time_fraction": 0.9077, "largest_gap_inside_s": 13622.0,
         "maintenance_notes": "Maintenance on 8Jun at 16:00", "split_period": "test"},
        {"event_id": "E4", "reported_start_time": "2020-07-15 14:30:00", "effective_end_time": "2020-07-15 19:00:59",
         "maintenance_time_parsed": "2020-07-16 00:00:00", "observed_time_fraction": 0.9915, "largest_gap_inside_s": 139.0,
         "maintenance_notes": "Maintenance on 16Jul at 00:00", "split_period": "test"},
    ])
    events["reported_start_time"] = pd.to_datetime(events["reported_start_time"])
    events["effective_end_time"] = pd.to_datetime(events["effective_end_time"])
    events["maintenance_time_parsed"] = pd.to_datetime(events["maintenance_time_parsed"])
    labels = np.full(len(timestamps), "outside_unverified", dtype=object)
    event_ids = np.empty(len(timestamps), dtype=object)
    ts = pd.to_datetime(timestamps)
    buf = pd.Timedelta(hours=BUFFER_H)
    for event in events.itertuples(index=False):
        start, end = event.reported_start_time, event.effective_end_time
        post_end = end + buf
        if pd.notna(event.maintenance_time_parsed):
            post_end = max(post_end, event.maintenance_time_parsed)
        pre = (ts >= start - buf) & (ts < start)
        post = (ts > end) & (ts <= post_end)
        inside = (ts >= start) & (ts <= end)
        labels[pre.to_numpy() | post.to_numpy()] = "buffer_excluded"
        labels[inside.to_numpy()] = "in_reported_interval"
        event_ids[pre.to_numpy() | post.to_numpy() | inside.to_numpy()] = event.event_id
    return labels, event_ids, events


def load_study_data(data_dir: Path | None = None, csv_path: Path | None = None) -> MetroStudyData:
    """Load the training package when it is available, otherwise rebuild from the CSV."""
    package = resolve_data_dir(data_dir)
    if package is not None and _package_files(package)["features"].is_file():
        return _from_package(package)
    return rebuild_from_csv(csv_path)

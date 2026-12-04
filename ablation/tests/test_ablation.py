"""Checks that do not retrain the autoencoder."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ablation.mfg_data import TEST_START, TRAIN_START, VAL_START, MetroStudyData, split_of
from ablation.mfg_eval import freeze_thresholds
from ablation.paths import PUBLISHED_MODEL_DIR, ensure_import_paths
from ablation.registry import variants
from ablation.seeding import set_seed
from dt.episodes import episode_ids, observed_seconds

ensure_import_paths()


def test_registry_lists_requested_variants():
    manufacturing = {item["name"] for item in variants("manufacturing")}
    assert manufacturing == {"full", "signals_only", "no_episode_merge", "hidden_8", "hidden_16", "hidden_32"}
    healthcare = {item["name"] for item in variants("healthcare")}
    assert {"full", "constant_outflow", "flat_demand"} <= healthcare
    forecast = {item["name"] for item in variants("forecast")}
    assert {"admissions_only", "admissions_plus_flu", "persistence", "same_hour_previous_day"} <= forecast


def test_splits_do_not_overlap():
    timestamps = pd.date_range("2020-02-01", "2020-09-01", freq="h")
    labels = split_of(timestamps)
    train = timestamps[labels == "train"]
    validation = timestamps[labels == "validation"]
    test = timestamps[labels == "test"]
    assert train.min() == TRAIN_START
    assert train.max() < VAL_START
    assert validation.min() == VAL_START
    assert validation.max() < TEST_START
    assert test.min() == TEST_START
    assert train.max() < validation.min() < test.min()


def test_published_episode_rules():
    timestamps = np.arange(0, 100) * 10.0
    segment = np.zeros(100, dtype=int)
    segment[60:] = 1
    alarm = np.zeros(100, dtype=bool)
    alarm[[5, 6, 7, 20, 58, 59, 60, 61]] = True
    eligible = np.ones(100, dtype=bool)
    eligible[40:45] = False
    assert episode_ids(alarm, eligible, segment, timestamps, 30 * 60)[1] == 3
    assert episode_ids(alarm, eligible, segment, timestamps, 5)[1] == 8
    eligible2 = np.ones(100, dtype=bool)
    eligible2[10:15] = False
    alarm2 = np.zeros(100, dtype=bool)
    alarm2[[8, 9, 15, 16]] = True
    assert episode_ids(alarm2, eligible2, np.zeros(100, dtype=int), timestamps, 1800)[1] == 2
    assert observed_seconds(eligible, segment, np.full(100, 10.0)) == 10.0 * (39 + 14 + 39)


def test_threshold_uses_validation_rows_only():
    n = 20
    scores = np.concatenate([np.linspace(0.1, 1.0, 10), np.full(10, 50.0)])
    data = MetroStudyData(
        timestamp=np.arange(n),
        ts_s=np.arange(n, dtype=float) * 10,
        segment=np.zeros(n, dtype=int),
        dt_prev=np.full(n, 10.0),
        split=np.array(["validation"] * 10 + ["test"] * 10),
        label=np.array(["outside_unverified"] * n, dtype=object),
        event_id=np.array([None] * n, dtype=object),
        model_valid=np.ones(n, dtype=bool),
        values=np.zeros((n, 23), np.float32),
        events=pd.DataFrame(columns=["split_period", "event_id"]),
        source="synthetic",
    )
    frozen = freeze_thresholds(scores, data, 30.0, budgets=(1.0,))
    assert frozen["frozen_before_test"] is True
    assert frozen["n_rows_used"] == 10
    assert frozen["thresholds"]["1.0"]["threshold"] < 50


def test_published_artifact_numbers_are_unchanged():
    false_alarms = pd.read_csv(PUBLISHED_MODEL_DIR / "test_false_alarm_summary.csv")
    primary = false_alarms.loc[false_alarms["budget"] == 1.0].iloc[0]
    assert primary["false_alarm_episodes"] == 19
    assert primary["false_alarm_episodes_per_obs_day"] == pytest.approx(0.26822223362326475)
    assert primary["episode_overlap_precision_LOWER_BOUND"] == pytest.approx(0.17391304347826086)
    events = pd.read_csv(PUBLISHED_MODEL_DIR / "test_event_results.csv")
    detected = events.loc[events["budget"] == 1.0, "detected"]
    assert detected.tolist() == [False, True, False]
    thresholds = json.loads((PUBLISHED_MODEL_DIR / "thresholds.json").read_text(encoding="utf-8"))
    assert thresholds["thresholds"]["1.0"]["threshold"] == pytest.approx(0.023753321729600516)
    assert thresholds["frozen_before_test"] is True


def test_full_model_occupancy_stays_inside_capacity():
    import config
    import data_loader
    import demand_intensity
    import digital_twin
    import hospital_profile
    import hospital_selector

    pmc = data_loader.load_pmc_infrastructure()
    profile = hospital_profile.build_profile(hospital_selector.get_facility(pmc))
    demand = demand_intensity.compute_simulated_demand(
        data_loader.load_operational_stream(), profile.total_beds, profile.monthly_footfall,
    )
    flat = demand_intensity.compute_simulated_demand(
        data_loader.load_operational_stream(), profile.total_beds, profile.monthly_footfall, pattern="flat",
    )
    assert flat["demand_intensity"].eq(1.0).all()
    assert demand["simulated_demand"].mean() == pytest.approx(flat["simulated_demand"].mean())
    for initial in config.SCENARIOS.values():
        sim = digital_twin.run_simulation(
            demand, profile.total_beds, profile.doctors, profile.nurses, profile.midwives, initial,
        )
        occupied = sim["occupied_beds"].to_numpy()
        assert occupied.min() >= -1e-9
        assert occupied.max() <= profile.total_beds + 1e-6
        constant = digital_twin.run_simulation(
            demand, profile.total_beds, profile.doctors, profile.nurses, profile.midwives, initial,
            outflow_mode="constant",
            constant_outflow=float(demand["hospital_baseline_admission_rate"].iloc[0]),
        )
        assert constant["occupied_beds"].min() >= -1e-9


def test_forecast_baselines_share_the_published_split():
    import data_loader
    import forecasting

    set_seed(42)
    result = forecasting.forecast_with_naive_baselines(data_loader.load_operational_stream())
    native = result["native"]["admissions_plus_flu"]["mae"]
    shared = result["shared_test"]["admissions_plus_flu"]["mae"]
    assert shared == pytest.approx(native)
    for name in ("admissions_only", "admissions_plus_flu", "persistence", "same_hour_previous_day"):
        stats = result["shared_test"][name]
        assert stats["n_test"] > 100
        assert np.isfinite(stats["mae"]) and np.isfinite(stats["r2"])


def test_seed42_baseline_file_when_present():
    path = ROOT / "results" / "ablation" / "baseline_reproduction.csv"
    if not path.is_file():
        pytest.skip("baseline rerun has not been written yet")
    frame = pd.read_csv(path)
    primary = frame[(frame["metric"] == "events_detected") & (frame["scenario"].astype(str).isin(["1.0", "1"]))]
    assert len(primary) == 1
    # Three reported test events. Allow a one-event swing for library-version noise.
    assert abs(primary["delta"].iloc[0]) <= 1

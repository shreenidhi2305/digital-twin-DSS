"""Middlesex validation, leakage, and the locked forecast windows."""

from __future__ import annotations

import pandas as pd
import pytest

from ablation.paths import ensure_import_paths

ensure_import_paths()

import config  # noqa: E402
import data_loader  # noqa: E402
import dss_interface  # noqa: E402
import forecasting  # noqa: E402
import preprocess  # noqa: E402


def test_raw_extract_validates_and_is_not_rewritten():
    before = preprocess.file_sha256(config.RAW_PATH)
    frame = data_loader.load_modeling_frame()
    after = preprocess.file_sha256(config.RAW_PATH)
    assert before == after
    assert len(frame) == 215
    assert frame["collection_week"].is_monotonic_increasing
    assert int(frame[config.TARGET].isna().sum()) == 3
    assert int(frame[config.ADULT_TARGET].isna().sum()) == 17
    assert int(frame[config.PRIMARY_OCCUPANCY].notna().sum()) == 212


def test_origin_features_do_not_read_the_target_week():
    frame = data_loader.load_modeling_frame()
    origins = forecasting.build_origin_frame(frame, config.TARGET, config.CAPACITY)
    position = 50
    mutated = frame.copy()
    mutated.loc[position + 1, config.TARGET] = 99999.0
    mutated.loc[position + 1, config.CAPACITY] = 88888.0
    mutated.loc[position + 1, config.ICU_USED] = 77777.0
    rebuilt = forecasting.build_origin_frame(mutated, config.TARGET, config.CAPACITY)
    for column in ("capacity", "y_lag1", "y_lag2", "y_lag4", "icu_used", "covid_admissions", "ed_visits", "regime_post"):
        left = origins.iloc[position][column]
        right = rebuilt.iloc[position][column]
        assert left == right or (pd.isna(left) and pd.isna(right))
    assert rebuilt.iloc[position]["y"] == 99999.0
    assert origins.iloc[position]["y"] != 99999.0


def test_evaluation_windows_do_not_overlap_and_skip_the_transition_week():
    frame = data_loader.load_modeling_frame()
    origins = forecasting.build_origin_frame(frame, config.TARGET, config.CAPACITY)
    selection = set(origins.loc[forecasting._window_mask(origins, "selection"), "target_date"])
    late_pre = set(origins.loc[forecasting._window_mask(origins, "late_pre"), "target_date"])
    post = set(origins.loc[forecasting._window_mask(origins, "post_test"), "target_date"])
    assert selection.isdisjoint(late_pre)
    assert selection.isdisjoint(post)
    assert late_pre.isdisjoint(post)
    transition = pd.Timestamp(config.TRANSITION_WEEK)
    assert transition not in selection | late_pre | post


def test_imputer_median_is_fit_on_the_training_rows_only():
    train = pd.DataFrame({"capacity": [10.0, None, 30.0]})
    missing = pd.DataFrame({"capacity": [None]})
    _, filled = forecasting._impute(train, missing, ["capacity"])
    assert filled[0, 0] == pytest.approx(20.0)
    observed = pd.DataFrame({"capacity": [1000.0]})
    _, kept = forecasting._impute(train, observed, ["capacity"])
    assert kept[0, 0] == pytest.approx(1000.0)


def test_evidence_packet_does_not_recommend_staffing():
    frame = data_loader.load_modeling_frame()
    study = {
        "chosen_model": "ridge",
        "metrics": pd.DataFrame([{
            "variant": "A5",
            "scenario": "post_test",
            "forecast_mae": 5.0,
            "forecast_rmse": 6.0,
            "forecast_r2": 0.1,
            "n_test": 28,
            "horizon_weeks": 1,
        }]),
    }
    evidence = dss_interface.build_evidence(frame, study)
    text = evidence["recommendation"].lower()
    assert "not an instruction" in text
    assert "surge staffing" not in text
    assert "nurse" not in text
    assert "hire" not in text
    assert evidence["derived_occupancy_pct"] is not None

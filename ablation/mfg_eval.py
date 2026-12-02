"""
Validation-only threshold freeze and test metrics.

The threshold is the lowest validation-score quantile whose merged-episode
rate on presumed-normal validation rows is within the budget at that
quantile and at every higher one. Test scores are not an argument of the
freeze. Ranking metrics (AUROC, PR-AUC) do not use the threshold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from ablation.mfg_data import MetroStudyData
from ablation.paths import ensure_import_paths

ensure_import_paths()
from dt.episodes import episode_ids, observed_seconds, pick_threshold  # noqa: E402

BUDGETS = (0.5, 1.0, 2.0)
GRID_POINTS = 2001


def freeze_thresholds(scores: np.ndarray, data: MetroStudyData, merge_minutes: float,
                      budgets: tuple[float, ...] = BUDGETS) -> dict:
    """
    Choose thresholds from validation presumed-normal rows only.

    `scores` may cover every split. Rows with split != 'validation' are
    discarded before the quantile grid and the episode-rate curve are built.
    """
    val = data.split == "validation"
    eligible = val & data.model_valid & (data.label == "outside_unverified")
    if not eligible.any():
        raise RuntimeError("no presumed-normal validation rows")
    # Slice to the validation period so later test rows cannot enter the grid.
    val_index = np.flatnonzero(val)
    local_eligible = eligible[val_index]
    local_scores = scores[val_index]
    grid = np.unique(np.quantile(local_scores[local_eligible], np.linspace(0.5, 1.0, GRID_POINTS)))
    days = observed_seconds(local_eligible, data.segment[val_index], data.dt_prev[val_index]) / 86400.0
    if days <= 0:
        raise RuntimeError("validation observed time is zero")
    rates = np.empty(len(grid), dtype=np.float64)
    counts = np.empty(len(grid), dtype=np.int64)
    merge_s = float(merge_minutes) * 60.0
    seg = data.segment[val_index]
    ts = data.ts_s[val_index]
    for i, tau in enumerate(grid):
        counts[i] = episode_ids(local_scores > tau, local_eligible, seg, ts, merge_s)[1]
        rates[i] = counts[i] / days
    chosen = {}
    for budget in budgets:
        index = pick_threshold(grid, rates, budget)
        if index is None:
            chosen[f"{budget:.1f}"] = {"threshold": None, "budget_per_day": budget}
            continue
        chosen[f"{budget:.1f}"] = {
            "threshold": float(grid[index]),
            "budget_per_day": budget,
            "val_episodes": int(counts[index]),
            "val_rate_per_obs_day": float(rates[index]),
            "val_observed_days": float(days),
        }
    return {
        "frozen_before_test": True,
        "merge_minutes": float(merge_minutes),
        "n_rows_used": int(local_eligible.sum()),
        "thresholds": chosen,
    }


def _episode_scopes(alarm: np.ndarray, eligible: np.ndarray, segment, ts_s, labels, event_ids,
                    merge_s: float) -> pd.DataFrame:
    ids, _n = episode_ids(alarm, eligible, segment, ts_s, merge_s)
    idx = np.flatnonzero(ids >= 0)
    if len(idx) == 0:
        return pd.DataFrame(columns=["ep", "label", "event_id"])
    order = np.argsort(ids[idx], kind="mergesort")
    first = idx[order][np.r_[True, ids[idx][order][1:] != ids[idx][order][:-1]]]
    return pd.DataFrame({
        "ep": ids[first],
        "label": labels[first],
        "event_id": event_ids[first],
    })


def ranking_metrics(scores: np.ndarray, data: MetroStudyData) -> dict[str, float]:
    """AUROC and PR-AUC of the score on test rows inside vs outside reported intervals."""
    test = data.split == "test"
    positive = test & data.model_valid & (data.label == "in_reported_interval")
    negative = test & data.model_valid & (data.label == "outside_unverified")
    mask = positive | negative
    y = positive[mask].astype(np.int8)
    s = scores[mask]
    if y.min() == y.max():
        return {"auroc": float("nan"), "pr_auc": float("nan"), "n_positive": int(y.sum()), "n_negative": int((y == 0).sum())}
    return {
        "auroc": float(roc_auc_score(y, s)),
        "pr_auc": float(average_precision_score(y, s)),
        "n_positive": int(y.sum()),
        "n_negative": int((y == 0).sum()),
    }


def evaluate_test(scores: np.ndarray, data: MetroStudyData, frozen: dict) -> list[dict]:
    """Test metrics for each frozen budget. Does not change the threshold."""
    if not frozen.get("frozen_before_test"):
        raise RuntimeError("refusing to score the test set before thresholds are frozen")
    test = np.flatnonzero(data.split == "test")
    labels = data.label[test]
    events = data.event_id[test]
    segment = data.segment[test]
    ts = data.ts_s[test]
    dt = data.dt_prev[test]
    valid = data.model_valid[test]
    local = scores[test]
    eligible = valid & np.isin(labels, ["outside_unverified", "in_reported_interval"])
    presumed = eligible & (labels == "outside_unverified")
    merge_s = float(frozen["merge_minutes"]) * 60.0
    rows = []
    test_events = data.events[data.events["split_period"] == "test"]
    for key, payload in frozen["thresholds"].items():
        tau = payload.get("threshold")
        record = {
            "budget": key,
            "threshold": tau,
            "val_episodes": payload.get("val_episodes"),
            "val_rate_per_obs_day": payload.get("val_rate_per_obs_day"),
        }
        if tau is None:
            rows.append(record)
            continue
        alarm = local > tau
        scopes = _episode_scopes(alarm, eligible, segment, ts, labels, events, merge_s)
        n_episodes = int(len(scopes))
        n_false = int((scopes["label"] == "outside_unverified").sum()) if n_episodes else 0
        n_event_episodes = int((scopes["label"] == "in_reported_interval").sum()) if n_episodes else 0
        days = observed_seconds(presumed, segment, dt) / 86400.0
        detected = 0
        for event in test_events.itertuples(index=False):
            hit = bool(((scopes["event_id"] == event.event_id).sum()) > 0) if n_episodes else False
            record[f"detected_{event.event_id}"] = int(hit)
            detected += int(hit)
        precision = (n_event_episodes / (n_event_episodes + n_false)) if (n_event_episodes + n_false) else float("nan")
        record.update({
            "events_detected": detected,
            "false_alarm_episodes": n_false,
            "false_alarm_episodes_per_day": n_false / days if days else float("nan"),
            "false_alarm_rows": int((alarm & presumed).sum()),
            "episode_overlap_precision": precision,
            "raw_alarm_rows": int((alarm & eligible).sum()),
            "alarm_episodes": n_episodes,
            "test_pn_observed_days": days,
        })
        rows.append(record)
    return rows

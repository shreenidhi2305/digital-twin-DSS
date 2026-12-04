"""
What the stateful twin adds beyond the predictive model (RQ3).

Model-only means the predictive output with no episode state and no
occupancy state. A metric that needs that state is omitted rather than
filled with a proxy.
"""

from __future__ import annotations

MANUFACTURING_CAPABILITIES = (
    ("reconstruction anomaly score", True, True),
    ("row-level AUROC and PR-AUC", True, True),
    ("false-alarm budget set on validation episodes", False, True),
    ("30-minute alarm episodes", False, True),
    ("reported-event detection", False, True),
    ("episode-overlap precision", False, True),
    ("false-alarm episodes per observed day", False, True),
)

HEALTHCARE_CAPABILITIES = (
    ("6-hour admission forecast (MAE, R2)", True, True),
    ("occupancy trajectory", False, True),
    ("peak and mean occupancy", False, True),
    ("capacity breaches", False, True),
    ("what-if initial occupancy 40/60/80%", False, True),
    ("outflow-law comparison", False, True),
    ("hourly vs flat demand comparison", False, True),
)


def capability_rows() -> list[dict]:
    rows = []
    for domain, table in (("manufacturing", MANUFACTURING_CAPABILITIES), ("healthcare", HEALTHCARE_CAPABILITIES)):
        for question, model_only, full_twin in table:
            rows.append({
                "domain": domain,
                "question": question,
                "model_only": int(model_only),
                "full_twin": int(full_twin),
            })
    return rows


def numeric_rows(tidy: list[dict]) -> list[dict]:
    """
    Metrics that exist in each mode, copied from the domain tidy rows.

    Manufacturing ranking metrics do not need episode state, so both modes
    get them. Episode metrics are written only for the full twin. Healthcare
    forecasts are available without the occupancy state; occupancy, breaches,
    and scenario comparison are not.
    """
    rank = {"auroc", "pr_auc"}
    episode = {
        "events_detected", "false_alarm_episodes_per_day", "episode_overlap_precision",
        "alarm_episodes", "raw_alarm_rows",
    }
    forecast = {"forecast_mae", "forecast_r2"}
    state = {"peak_occupancy", "mean_occupancy", "capacity_breaches", "rmse_vs_full"}
    rows = []
    for row in tidy:
        if row["domain"] == "manufacturing" and row["variant"] == "full":
            if row["metric"] in rank:
                for mode in ("model_only", "full_twin"):
                    rows.append({**row, "domain": "architecture", "variant": f"manufacturing_{mode}"})
            elif row["metric"] in episode:
                rows.append({**row, "domain": "architecture", "variant": "manufacturing_full_twin"})
        elif row["domain"] == "healthcare" and row["variant"] == "admissions_plus_flu" and row["metric"] in forecast:
            for mode in ("model_only", "full_twin"):
                rows.append({**row, "domain": "architecture", "variant": f"healthcare_{mode}"})
        elif row["domain"] == "healthcare" and row["variant"] == "full" and row["metric"] in state:
            rows.append({**row, "domain": "architecture", "variant": "healthcare_full_twin"})
    return rows

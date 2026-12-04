"""Healthcare ablations. The occupancy simulation is deterministic and runs once."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ablation.paths import ensure_import_paths

ensure_import_paths()

import config  # noqa: E402
import data_loader  # noqa: E402
import demand_intensity  # noqa: E402
import digital_twin  # noqa: E402
import forecasting  # noqa: E402
import hospital_profile  # noqa: E402
import hospital_selector  # noqa: E402
import metrics  # noqa: E402


def _profile():
    pmc = data_loader.load_pmc_infrastructure()
    row = hospital_selector.get_facility(pmc, config.DEFAULT_FACILITY)
    return hospital_profile.build_profile(row)


def _demand(profile, pattern: str) -> pd.DataFrame:
    ops = data_loader.load_operational_stream()
    return demand_intensity.compute_simulated_demand(
        ops, profile.total_beds, profile.monthly_footfall, pattern=pattern,
    )


def run_occupancy(variants: list[dict]) -> list[dict]:
    """H1 and H2 across the 40/60/80% initial-occupancy scenarios."""
    profile = _profile()
    baseline_rate = demand_intensity.hospital_baseline_admission_rate(profile.total_beds)
    demand_cache: dict[str, pd.DataFrame] = {}
    trajectories: dict[tuple[str, str], pd.Series] = {}
    records: list[dict] = []
    full_name = next(item["name"] for item in variants if item.get("baseline"))
    for variant in variants:
        pattern = variant["demand"]
        if pattern not in demand_cache:
            demand_cache[pattern] = _demand(profile, pattern)
        demand = demand_cache[pattern]
        started = time.perf_counter()
        for scenario, initial in config.SCENARIOS.items():
            kwargs = {}
            if variant["outflow"] == "constant":
                kwargs = {"outflow_mode": "constant", "constant_outflow": baseline_rate}
            sim = digital_twin.run_simulation(
                demand, profile.total_beds, profile.doctors, profile.nurses, profile.midwives,
                initial_occupancy_pct=initial, **kwargs,
            )
            summary = metrics.summarize_scenario(sim)
            trajectories[(variant["name"], scenario)] = sim["occupancy_rate"].reset_index(drop=True)
            records.append({
                "variant": variant["name"],
                "scenario": scenario,
                "initial_occupancy": float(initial),
                "peak_occupancy": summary["peak_occupancy"],
                "mean_occupancy": summary["mean_occupancy"],
                "capacity_breaches": summary["capacity_breach_count"],
                "min_occupancy": summary["min_occupancy"],
                "floor_events": summary["floor_event_count"],
                "occupied": sim["occupied_beds"].to_numpy(),
                "capacity": int(profile.total_beds),
                "runtime_s": None,
            })
        elapsed = time.perf_counter() - started
        for record in records:
            if record["variant"] == variant["name"] and record["runtime_s"] is None:
                record["runtime_s"] = elapsed
    full = {row["scenario"]: trajectories[(full_name, row["scenario"])] for row in records if row["variant"] == full_name}
    for record in records:
        reference = full[record["scenario"]]
        current = trajectories[(record["variant"], record["scenario"])]
        record["rmse_vs_full"] = float(np.sqrt(np.mean((current.to_numpy() - reference.to_numpy()) ** 2)))
    return records


def run_forecasts(variants: list[dict]) -> list[dict]:
    """H3. Linear regression here has no random component, so it runs once."""
    ops = data_loader.load_operational_stream()
    started = time.perf_counter()
    compared = forecasting.forecast_with_naive_baselines(ops)
    elapsed = time.perf_counter() - started
    native = compared["native"]
    shared = compared["shared_test"]
    # The two linear models' native split is the published reporting split.
    if abs(native["admissions_plus_flu"]["mae"] - shared["admissions_plus_flu"]["mae"]) > 1e-9:
        raise RuntimeError("shared-test flu MAE drifted from run_forecasting")
    rows = []
    for variant in variants:
        stats = shared[variant["name"]]
        row = {
            "variant": variant["name"],
            "scenario": "forecast",
            "forecast_mae": stats["mae"],
            "forecast_r2": stats["r2"],
            "forecast_rmse": stats["rmse"],
            "n_test": stats["n_test"],
            "runtime_s": elapsed,
        }
        if variant["name"] in native:
            row["forecast_mae_native"] = float(native[variant["name"]]["mae"])
            row["forecast_r2_native"] = float(native[variant["name"]]["r2"])
        rows.append(row)
    return rows

"""One-week occupied-bed ablations for Middlesex Hospital. Deterministic at seed 42."""

from __future__ import annotations

from ablation.paths import ensure_import_paths

ensure_import_paths()

import data_loader  # noqa: E402
import forecasting  # noqa: E402


def run_healthcare_rows() -> list[dict]:
    frame = data_loader.load_modeling_frame()
    study = forecasting.run_forecast_study(frame)
    forecasting.write_study_files(study)
    data_loader.write_audit(frame)
    rows = []
    for record in study["metrics"].to_dict(orient="records"):
        for metric in ("forecast_mae", "forecast_rmse", "forecast_r2", "n_test", "horizon_weeks"):
            value = record[metric]
            rows.append({
                "variant": record["variant"],
                "scenario": record["scenario"],
                "metric": metric,
                "value": float(value),
                "seed": 42,
            })
    return rows

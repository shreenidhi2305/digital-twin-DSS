"""
One-week-ahead forecasts of staffed inpatient beds occupied.

The prediction at origin week t uses only values dated t or earlier.
The target is week t+1. Target weeks are never interpolated. Imputers and
scalers are fit inside each training fold. Model family is chosen on the
selection window only.

Feature ablations share that family, the horizon, and the evaluation weeks.
The adult-bed experiment is a separate target comparison, not a feature of
the staffed-bed model.
"""

from __future__ import annotations

import json
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

import config

VALUE_GROUPS = {
    "A1": ["y_lag1", "y_lag2", "y_lag4"],
    "A2_no_regime": ["y_lag1", "y_lag2", "y_lag4", "capacity"],
    "A2": ["y_lag1", "y_lag2", "y_lag4", "capacity", "regime_post"],
    "A3": ["y_lag1", "y_lag2", "y_lag4", "capacity", "regime_post", "icu_capacity", "icu_used"],
    "A4": [
        "y_lag1", "y_lag2", "y_lag4", "capacity", "regime_post",
        "icu_capacity", "icu_used", "covid_admissions", "ed_visits",
    ],
}
VALUE_GROUPS["A5"] = list(VALUE_GROUPS["A4"])

EXOGENOUS = {
    "capacity": config.CAPACITY,
    "icu_capacity": config.ICU_CAPACITY,
    "icu_used": config.ICU_USED,
    "covid_admissions": config.COVID_ADMISSIONS,
    "ed_visits": config.ED_VISITS,
}
MODEL_ORDER = ("persistence", "ridge", "random_forest", "gradient_boosting")
# Feature ablations need a fitted family. Persistence ignores features, so it
# stays the A0 baseline and is not eligible to be that family.
FITTED_MODELS = ("ridge", "random_forest", "gradient_boosting")


def _at(frame: pd.DataFrame, position: int, column: str) -> float:
    if position < 0 or position >= len(frame):
        return np.nan
    value = frame.iloc[position][column]
    return float(value) if pd.notna(value) else np.nan


def build_origin_frame(frame: pd.DataFrame, target: str, capacity: str) -> pd.DataFrame:
    """One row per origin whose target week is still inside the extract."""
    frame = frame.sort_values("collection_week").reset_index(drop=True)
    rows = []
    for origin in range(len(frame) - config.HORIZON_WEEKS):
        target_pos = origin + config.HORIZON_WEEKS
        record = {
            "origin_date": frame.iloc[origin]["collection_week"],
            "target_date": frame.iloc[target_pos]["collection_week"],
            "y": _at(frame, target_pos, target),
            "y_lag1": _at(frame, origin, target),
            "y_lag2": _at(frame, origin - 1, target),
            "y_lag4": _at(frame, origin - 3, target),
            "capacity": _at(frame, origin, capacity),
            "regime_post": int(frame.iloc[origin]["collection_week"] >= pd.Timestamp(config.TRANSITION_WEEK)),
            "icu_capacity": _at(frame, origin, config.ICU_CAPACITY),
            "icu_used": _at(frame, origin, config.ICU_USED),
            "covid_admissions": _at(frame, origin, config.COVID_ADMISSIONS),
            "ed_visits": _at(frame, origin, config.ED_VISITS),
        }
        rows.append(record)
    origins = pd.DataFrame(rows)
    delta = (origins["target_date"] - origins["origin_date"]).dt.days
    if not (delta == 7 * config.HORIZON_WEEKS).all():
        raise ValueError("forecast origins are not aligned to the one-week horizon")
    return origins


def feature_columns(group: str) -> list[str]:
    values = VALUE_GROUPS[group]
    columns = []
    for name in values:
        columns.append(name)
        if name != "regime_post":
            columns.append(f"{name}_missing")
    return columns


def _design(origins: pd.DataFrame, group: str) -> pd.DataFrame:
    design = origins.copy()
    for name in VALUE_GROUPS[group]:
        if name == "regime_post":
            continue
        design[f"{name}_missing"] = design[name].isna().astype(float)
    return design


def _impute(train: pd.DataFrame, test: pd.DataFrame, columns: list[str]) -> tuple[np.ndarray, np.ndarray]:
    medians = {}
    for column in columns:
        if column.endswith("_missing") or column == "regime_post":
            medians[column] = 0.0
            continue
        median = train[column].median(skipna=True)
        medians[column] = 0.0 if pd.isna(median) else float(median)
    def fill(part: pd.DataFrame) -> np.ndarray:
        filled = part[columns].copy()
        for column, median in medians.items():
            filled[column] = filled[column].fillna(median)
        return filled.to_numpy(dtype=float)
    return fill(train), fill(test)


def _model(name: str):
    if name == "ridge":
        return Ridge(alpha=config.RIDGE_ALPHA)
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=config.RF_TREES,
            max_depth=config.RF_DEPTH,
            min_samples_leaf=config.RF_MIN_LEAF,
            random_state=config.SEED,
            n_jobs=1,
        )
    if name == "gradient_boosting":
        return GradientBoostingRegressor(
            n_estimators=config.GB_TREES,
            max_depth=config.GB_DEPTH,
            learning_rate=config.GB_LEARNING_RATE,
            random_state=config.SEED,
        )
    raise ValueError(name)


def _score(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    if len(y_true) == 0:
        return {"forecast_mae": np.nan, "forecast_rmse": np.nan, "forecast_r2": np.nan, "n_test": 0}
    return {
        "forecast_mae": float(mean_absolute_error(y_true, y_pred)),
        "forecast_rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "forecast_r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else np.nan,
        "n_test": int(len(y_true)),
    }


def _window_mask(origins: pd.DataFrame, window: str) -> pd.Series:
    target = origins["target_date"]
    if window == "selection":
        return target < pd.Timestamp(config.SELECTION_END)
    if window == "late_pre":
        return (target >= pd.Timestamp(config.LATE_PRE_START)) & (target <= pd.Timestamp(config.LATE_PRE_END))
    if window == "post_test":
        return target >= pd.Timestamp(config.POST_TEST_START)
    raise ValueError(window)


def expanding_predictions(origins: pd.DataFrame, group: str, model_name: str, window: str,
                          require_observed: bool = True) -> pd.DataFrame:
    design = _design(origins, group)
    columns = feature_columns(group)
    records = []
    eligible = _window_mask(design, window) & design["y"].notna() if require_observed else _window_mask(design, window)
    for position in np.flatnonzero(eligible.to_numpy()):
        train = design.iloc[:position]
        train = train[train["y"].notna()]
        if len(train) < config.MIN_TRAIN_OBSERVED:
            continue
        row = design.iloc[[position]]
        if model_name == "persistence":
            history = design.iloc[: position + 1]["y_lag1"]
            # y_lag1 at this origin is the latest target value dated on or before the origin.
            observed = history[history.notna()]
            if observed.empty:
                continue
            predicted = float(observed.iloc[-1])
        else:
            x_train, x_test = _impute(train, row, columns)
            model = _model(model_name)
            y_train = train["y"].to_numpy(dtype=float)
            if model_name == "ridge":
                scaler = StandardScaler()
                x_train = scaler.fit_transform(x_train)
                x_test = scaler.transform(x_test)
            model.fit(x_train, y_train)
            predicted = float(model.predict(x_test)[0])
        predicted = max(0.0, predicted)
        records.append({
            "origin_date": row["origin_date"].iloc[0],
            "target_date": row["target_date"].iloc[0],
            "y": float(row["y"].iloc[0]) if pd.notna(row["y"].iloc[0]) else np.nan,
            "predicted": predicted,
            "n_train": int(len(train)),
            "group": group,
            "model": model_name,
            "window": window,
        })
    return pd.DataFrame(records)


def _choose_model(origins: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    rows = []
    for name in MODEL_ORDER:
        group = "A0" if name == "persistence" else "A1"
        if name == "persistence":
            predicted = expanding_predictions(origins, "A1", "persistence", "selection")
        else:
            predicted = expanding_predictions(origins, group, name, "selection")
        scored = _score(predicted["y"].to_numpy(), predicted["predicted"].to_numpy()) if len(predicted) else _score(np.array([]), np.array([]))
        rows.append({"variant": name, "scenario": "selection", **scored, "horizon_weeks": config.HORIZON_WEEKS})
    table = pd.DataFrame(rows)
    # Simpler fitted family wins only when MAE ties to 1e-6 beds.
    fitted = table[table["variant"].isin(FITTED_MODELS)]
    best_mae = fitted["forecast_mae"].min()
    tied = [
        name for name in FITTED_MODELS
        if abs(float(fitted.loc[fitted["variant"] == name, "forecast_mae"].iloc[0]) - best_mae) <= 1e-6
    ]
    return tied[0], table


def _metric_row(variant: str, scenario: str, scored: dict) -> dict:
    return {
        "variant": variant,
        "scenario": scenario,
        **scored,
        "horizon_weeks": config.HORIZON_WEEKS,
    }


def _predict_forward(frame: pd.DataFrame, model_name: str, group: str) -> dict:
    """One week past the extract, using every observed target week as training."""
    origins = build_origin_frame(frame, config.TARGET, config.CAPACITY)
    design = _design(origins, group)
    train = design[design["y"].notna()]
    last = frame.iloc[-1]
    forward_origin = last["collection_week"]
    forward_target = forward_origin + pd.Timedelta(weeks=config.HORIZON_WEEKS)
    features = {
        "y_lag1": _at(frame, len(frame) - 1, config.TARGET),
        "y_lag2": _at(frame, len(frame) - 2, config.TARGET),
        "y_lag4": _at(frame, len(frame) - 4, config.TARGET),
        "capacity": _at(frame, len(frame) - 1, config.CAPACITY),
        "regime_post": int(forward_origin >= pd.Timestamp(config.TRANSITION_WEEK)),
        "icu_capacity": _at(frame, len(frame) - 1, config.ICU_CAPACITY),
        "icu_used": _at(frame, len(frame) - 1, config.ICU_USED),
        "covid_admissions": _at(frame, len(frame) - 1, config.COVID_ADMISSIONS),
        "ed_visits": _at(frame, len(frame) - 1, config.ED_VISITS),
    }
    row = pd.DataFrame([{**features, "y": np.nan}])
    if model_name == "persistence":
        predicted = features["y_lag1"]
    else:
        columns = feature_columns(group)
        prepared = _design(pd.DataFrame([{**features, "y": np.nan, "origin_date": forward_origin, "target_date": forward_target}]), group)
        x_train, x_test = _impute(design[design["y"].notna()], prepared, columns)
        model = _model(model_name)
        if model_name == "ridge":
            scaler = StandardScaler()
            x_train = scaler.fit_transform(x_train)
            x_test = scaler.transform(x_test)
        model.fit(x_train, train["y"].to_numpy(dtype=float))
        predicted = float(model.predict(x_test)[0])
    return {
        "origin_date": forward_origin,
        "target_date": forward_target,
        "predicted": max(0.0, float(predicted)),
        "n_train": int(len(train)),
        "note": "Forecast past the last reported week. It is not a held-out score.",
    }


def run_forecast_study(frame: pd.DataFrame) -> dict:
    origins = build_origin_frame(frame, config.TARGET, config.CAPACITY)
    chosen, selection = _choose_model(origins)
    family = "persistence" if chosen == "persistence" else chosen
    metric_rows = selection.to_dict("records")
    prediction_frames = []

    for group in ("A0", "A1", "A2_no_regime", "A2", "A3", "A4", "A5"):
        model_name = "persistence" if group == "A0" else family
        feature_group = "A1" if group == "A0" else group
        for window in ("late_pre", "post_test"):
            predicted = expanding_predictions(origins, feature_group, model_name, window)
            scored = _score(predicted["y"].to_numpy(), predicted["predicted"].to_numpy()) if len(predicted) else _score(np.array([]), np.array([]))
            metric_rows.append(_metric_row(group, window, scored))
            if window == "post_test" and group in {"A1", "A5"}:
                prediction_frames.append(predicted)

    band_source = expanding_predictions(origins, "A5", family, "selection")
    if len(band_source):
        residuals = band_source["predicted"].to_numpy() - band_source["y"].to_numpy()
        low = float(np.quantile(residuals, config.RESIDUAL_LOW_Q))
        high = float(np.quantile(residuals, config.RESIDUAL_HIGH_Q))
    else:
        low, high = np.nan, np.nan

    adult_origins = build_origin_frame(frame, config.ADULT_TARGET, config.ADULT_CAPACITY)
    common_dates = set(origins.loc[origins["y"].notna(), "target_date"]).intersection(
        adult_origins.loc[adult_origins["y"].notna(), "target_date"]
    )
    for label, source, group in (
        ("A1", origins, "A1"),
        ("A1_adult", adult_origins, "A1"),
        ("A5", origins, "A5"),
        ("A5_adult", adult_origins, "A5"),
    ):
        predicted = expanding_predictions(source, group, family, "post_test")
        if len(predicted):
            predicted = predicted[predicted["target_date"].isin(common_dates)]
        scored = _score(predicted["y"].to_numpy(), predicted["predicted"].to_numpy()) if len(predicted) else _score(np.array([]), np.array([]))
        metric_rows.append(_metric_row(label, "adult_comparison", scored))

    holdout = expanding_predictions(origins, "A5", family, "post_test")
    if len(holdout):
        holdout = holdout.copy()
        holdout["lower"] = (holdout["predicted"] + low).clip(lower=0)
        holdout["upper"] = (holdout["predicted"] + high).clip(lower=0)
    forward = _predict_forward(frame, family, "A5")
    forward["lower"] = max(0.0, forward["predicted"] + low) if pd.notna(low) else np.nan
    forward["upper"] = max(0.0, forward["predicted"] + high) if pd.notna(high) else np.nan

    metrics = pd.DataFrame(metric_rows)
    return {
        "chosen_model": family,
        "metrics": metrics,
        "holdout_predictions": holdout,
        "forward": forward,
        "residual_low": low,
        "residual_high": high,
        "protocol": {
            "target": config.TARGET,
            "capacity": config.CAPACITY,
            "adult_target": config.ADULT_TARGET,
            "horizon_weeks": config.HORIZON_WEEKS,
            "lags": list(config.TARGET_LAGS),
            "min_train_observed": config.MIN_TRAIN_OBSERVED,
            "seed": config.SEED,
            "selection_target_dates_before": config.SELECTION_END,
            "late_pre": [config.LATE_PRE_START, config.LATE_PRE_END],
            "post_test_from": config.POST_TEST_START,
            "chosen_model": family,
            "residual_band": "selection-window empirical 10th to 90th percentile of prediction minus observed",
            "versions": {
                "numpy": version("numpy"),
                "pandas": version("pandas"),
                "scikit-learn": version("scikit-learn"),
            },
        },
    }


def write_study_files(study: dict, destination=None) -> None:
    destination = config.RESULTS_DIR if destination is None else destination
    destination.mkdir(parents=True, exist_ok=True)
    study["metrics"].to_csv(destination / "ablation_results.csv", index=False)
    if len(study["holdout_predictions"]):
        study["holdout_predictions"].to_csv(destination / "observed_vs_predicted.csv", index=False)
    (destination / "protocol.json").write_text(json.dumps(study["protocol"], indent=2), encoding="utf-8")
    _write_plots(study, destination)
    _write_model_card(study, destination / "MODEL_CARD.md")


def _write_plots(study: dict, destination) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    holdout = study["holdout_predictions"]
    if len(holdout):
        fig, ax = plt.subplots(figsize=(7.2, 3.4))
        ax.plot(holdout["target_date"], holdout["y"], label="Observed", color="#1B2430")
        ax.plot(holdout["target_date"], holdout["predicted"], label="Predicted", color="#2F5D8C")
        ax.fill_between(holdout["target_date"], holdout["lower"], holdout["upper"], color="#2F5D8C", alpha=0.15, label="Selection residual band")
        ax.set_ylabel("Staffed beds occupied")
        ax.set_title("One-week-ahead predictions on the post-transition test")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(destination / "observed_vs_predicted.png", dpi=160)
        plt.close(fig)

    metrics = study["metrics"]
    subset = metrics[(metrics["scenario"] == "post_test") & (metrics["variant"].isin(["A0", "A1", "A2", "A2_no_regime", "A3", "A4", "A5"]))]
    if len(subset):
        fig, ax = plt.subplots(figsize=(7.2, 3.4))
        ax.bar(subset["variant"], subset["forecast_mae"], color="#2F5D8C")
        ax.set_ylabel("MAE (beds)")
        ax.set_title("Predictive contribution on the post-transition test")
        fig.tight_layout()
        fig.savefig(destination / "ablation_mae.png", dpi=160)
        plt.close(fig)


def _write_model_card(study: dict, path) -> None:
    metrics = study["metrics"]
    def line(variant: str, scenario: str) -> str:
        row = metrics[(metrics["variant"] == variant) & (metrics["scenario"] == scenario)]
        if row.empty:
            return "not available"
        item = row.iloc[0]
        return (
            f"MAE {item['forecast_mae']:.2f}, RMSE {item['forecast_rmse']:.2f}, "
            f"R2 {item['forecast_r2']:.3f}, n {int(item['n_test'])}"
        )
    text = f"""# Model card — Middlesex Hospital occupied beds

## Intended use
Historical weekly description and one-week-ahead prediction of reported staffed inpatient beds occupied at Middlesex Hospital (Middletown, CT). This is not a live monitor, not a clinical tool, and not a staffing or capacity recommendation.

## Target and horizon
Primary target: `{config.TARGET}`. Matching reported capacity: `{config.CAPACITY}`. Horizon: {config.HORIZON_WEEKS} week. Predictors are dated on or before the origin week. The model does not use the target week's occupied beds, either occupancy percentage, or a future capacity value.

The adult inpatient occupied and capacity series are a secondary comparison. They are not predictors of the staffed target.

## Splits
Model family is the fitted model with the lowest expanding-window MAE on target weeks before {config.SELECTION_END}, after at least {config.MIN_TRAIN_OBSERVED} observed training targets. Persistence is always reported as A0 and is not eligible to be that family, because it cannot use the feature groups. Late pre-transition check: {config.LATE_PRE_START} to {config.LATE_PRE_END}. Locked test: target weeks on or after {config.POST_TEST_START}. The transition week {config.TRANSITION_WEEK} is in neither scored window. Chosen fitted family: `{study['chosen_model']}`. Seed: {config.SEED}.

## This run
Selection: {line(study['chosen_model'], 'selection') if study['chosen_model'] != 'persistence' else line('persistence', 'selection')}

Post-transition test, full feature set (A5): {line('A5', 'post_test')}

Post-transition test, target history only (A1): {line('A1', 'post_test')}

Persistence (A0): {line('A0', 'post_test')}

Late pre-transition, full feature set: {line('A5', 'late_pre')}

Adult comparison on shared post-transition weeks, history only: staffed {line('A1', 'adult_comparison')}; adult {line('A1_adult', 'adult_comparison')}. Full feature set on that same shared sample: staffed {line('A5', 'adult_comparison')}; adult {line('A5_adult', 'adult_comparison')}. Each model uses lags of its own target and that target's matching capacity series.

A4 and A5 use the same feature list. A5 does not add another eligible group. Deltas against A1 are predictive contribution under this protocol, not causal effects. R2 on these small windows is unstable.

## Residual band
Displayed interval: prediction plus the {int(config.RESIDUAL_LOW_Q * 100)}th to {int(config.RESIDUAL_HIGH_Q * 100)}th percentile of selection-window residuals for A5 ({study['residual_low']:.2f} to {study['residual_high']:.2f} beds). It was not estimated on the test window.

## Limitations
215 weekly rows, three missing primary-target weeks, and no all-cause admission, discharge, length-of-stay, or staffing series. Reported capacity steps, including October 2023, are not explained by the file. Suppression sentinels are missing, not zero. The extract ends {config.SERIES_END}.

## Software
{json.dumps(study['protocol']['versions'])}
"""
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    import data_loader

    loaded = data_loader.load_modeling_frame()
    data_loader.write_audit(loaded)
    result = run_forecast_study(loaded)
    write_study_files(result)
    print(result["chosen_model"])
    print(result["metrics"].to_string(index=False))

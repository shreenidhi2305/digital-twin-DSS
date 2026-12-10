"""
Entry point for the ablation study.

    python -m ablation.run --domain {manufacturing,healthcare,arch,all} --seeds 5

Stochastic autoencoders run once per seed. The healthcare occupied-bed
forecast is deterministic and runs once. Thresholds are frozen on validation
before any manufacturing test metric is computed.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import pandas as pd

from ablation.architecture import capability_rows, numeric_rows
from ablation.mfg_data import load_study_data
from ablation.mfg_eval import evaluate_test, freeze_thresholds, ranking_metrics
from ablation.mfg_model import score_matrix, train_sae
from ablation.paths import PUBLISHED_MODEL_DIR, RESULTS_DIR
from ablation.registry import variants
from ablation.reporting import (
    aggregate,
    bar_chart,
    capability_chart,
    capability_markdown,
    latex_table,
    markdown_table,
    tidy_frame,
)
from ablation.seeding import seed_list, set_seed

LOG = logging.getLogger("ablation")

MFG_METRICS = [
    "events_detected", "false_alarm_episodes_per_day", "episode_overlap_precision",
    "raw_alarm_rows", "alarm_episodes", "false_alarm_rows", "false_alarm_episodes",
    "auroc", "pr_auc",
]
HC_METRICS = ["forecast_mae", "forecast_rmse", "forecast_r2", "n_test"]
HC_VARIANTS = ["A0", "A1", "A2_no_regime", "A2", "A3", "A4", "A5"]


def _record(domain: str, variant: str, seed: int, scenario: str, metric: str, value) -> dict:
    return {
        "domain": domain,
        "variant": variant,
        "seed": int(seed),
        "scenario": str(scenario),
        "metric": metric,
        "value": float(value) if value is not None else float("nan"),
    }


def run_manufacturing(seeds: list[int], data_dir: Path | None, out_dir: Path) -> list[dict]:
    started = time.perf_counter()
    data = load_study_data(data_dir)
    LOG.info("loaded MetroPT tables from %s (%d rows) in %.1fs", data.source, len(data.split), time.perf_counter() - started)
    cache = out_dir / "cache" / "manufacturing"
    rows: list[dict] = []
    score_cache: dict[str, object] = {}
    for spec in variants("manufacturing"):
        for seed in seeds:
            set_seed(seed)
            t0 = time.perf_counter()
            meta = train_sae(data, spec["features"], int(spec["hidden_dim"]), seed, cache)
            tag = meta["tag"]
            if tag not in score_cache:
                score_cache[tag] = score_matrix(meta, data.matrix(spec["features"]), cache / f"{tag}_scores.npy")
            scores = score_cache[tag]
            frozen = freeze_thresholds(scores, data, float(spec["merge_minutes"]))
            tested = evaluate_test(scores, data, frozen)
            rank = ranking_metrics(scores, data)
            elapsed = time.perf_counter() - t0
            LOG.info(
                "manufacturing %s seed %s best_epoch %s val_recon %.6f train_cached %s eval %.1fs",
                spec["name"], seed, meta["best_epoch"], meta["best_val_recon"], meta["cached"], elapsed,
            )
            if spec["name"] == "full" and seed == 42 and meta.get("history"):
                LOG.info(
                    "seed 42 epoch-1 val_recon %.6f (published first epoch 0.024077)",
                    meta["history"][0]["val_recon"],
                )
            rows.append(_record("manufacturing", spec["name"], seed, "none", "best_epoch", meta["best_epoch"]))
            rows.append(_record("manufacturing", spec["name"], seed, "none", "best_val_recon", meta["best_val_recon"]))
            rows.append(_record("manufacturing", spec["name"], seed, "none", "runtime_s", elapsed))
            rows.append(_record("manufacturing", spec["name"], seed, "none", "auroc", rank["auroc"]))
            rows.append(_record("manufacturing", spec["name"], seed, "none", "pr_auc", rank["pr_auc"]))
            for item in tested:
                budget = item["budget"]
                for metric in (
                    "events_detected", "false_alarm_episodes", "false_alarm_episodes_per_day",
                    "false_alarm_rows", "episode_overlap_precision", "raw_alarm_rows",
                    "alarm_episodes", "threshold", "val_episodes", "val_rate_per_obs_day",
                    "detected_E2", "detected_E3", "detected_E4",
                ):
                    if metric in item and item[metric] is not None:
                        rows.append(_record("manufacturing", spec["name"], seed, budget, metric, item[metric]))
    return rows


def run_healthcare(out_dir: Path) -> list[dict]:
    from ablation.healthcare_study import run_healthcare_rows
    del out_dir
    set_seed(42)
    rows: list[dict] = []
    for record in run_healthcare_rows():
        rows.append(_record(
            "healthcare", record["variant"], record["seed"], record["scenario"], record["metric"], record["value"],
        ))
    return rows


def write_reproduction(tidy: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Seed-42 full model against the frozen published artifact tables."""
    published_thr = json.loads((PUBLISHED_MODEL_DIR / "thresholds.json").read_text(encoding="utf-8"))
    false_alarms = pd.read_csv(PUBLISHED_MODEL_DIR / "test_false_alarm_summary.csv")
    events = pd.read_csv(PUBLISHED_MODEL_DIR / "test_event_results.csv")
    history = pd.read_csv(PUBLISHED_MODEL_DIR / "training_history.csv")
    seed = tidy[(tidy["domain"] == "manufacturing") & (tidy["variant"] == "full") & (tidy["seed"] == 42)]
    comparisons = []

    def add(metric, scenario, published):
        match = seed[(seed["metric"] == metric) & (seed["scenario"] == str(scenario))]
        rerun = float(match["value"].iloc[0]) if len(match) else float("nan")
        comparisons.append({
            "metric": metric, "scenario": scenario, "published": published,
            "rerun_seed42": rerun, "delta": rerun - published,
        })

    add("best_epoch", "none", 24)
    published_best = float(history.loc[history["epoch"] == 24, "val_recon"].iloc[0])
    add("best_val_recon", "none", published_best)
    for budget, payload in published_thr["thresholds"].items():
        add("threshold", budget, float(payload["threshold"]))
        add("val_episodes", budget, float(payload["val_episodes"]))
        add("val_rate_per_obs_day", budget, float(payload["val_rate_per_obs_day"]))
    for row in false_alarms.itertuples(index=False):
        budget = f"{float(row.budget):.1f}"
        add("false_alarm_episodes", budget, float(row.false_alarm_episodes))
        add("false_alarm_episodes_per_day", budget, float(row.false_alarm_episodes_per_obs_day))
        add("episode_overlap_precision", budget, float(row.episode_overlap_precision_LOWER_BOUND))
    detected = events.groupby("budget")["detected"].sum()
    for budget, count in detected.items():
        add("events_detected", f"{float(budget):.1f}", float(count))
    frame = pd.DataFrame(comparisons)
    frame.to_csv(out_dir / "baseline_reproduction.csv", index=False)
    return frame


def write_outputs(rows: list[dict], out_dir: Path, domain: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = tidy_frame(rows)
    frame.to_csv(out_dir / "ablation_tidy.csv", index=False)
    domains = frame["domain"].unique()
    for name in domains:
        frame[frame["domain"] == name].to_csv(out_dir / f"{name}.csv", index=False)
    agg = aggregate(frame)
    agg.to_csv(out_dir / "ablation_aggregated.csv", index=False)
    parts = ["# Ablation results\n"]
    latex_parts = []
    if "manufacturing" in domains:
        parts.append("## Manufacturing\n")
        parts.append(markdown_table(agg, "manufacturing", MFG_METRICS + ["threshold"], ["0.5", "1.0", "2.0", "none"]))
        latex_parts.append(latex_table(
            agg, "manufacturing",
            ["events_detected", "false_alarm_episodes_per_day", "episode_overlap_precision", "auroc", "pr_auc", "raw_alarm_rows", "alarm_episodes"],
            ["1.0", "none"],
            "Manufacturing ablations at the primary 1.0 episode/day budget. Ranking metrics have scenario `none`. Mean and sample std over seeds.",
        ))
        bar_chart(
            agg, "manufacturing", "events_detected", "1.0",
            [item["name"] for item in variants("manufacturing")],
            "Events detected (budget 1.0)",
            out_dir / "manufacturing_events_detected",
        )
    if "healthcare" in domains:
        parts.append("## Healthcare occupied-bed forecast\n")
        parts.append("Deltas are against A1 on the same window. A negative MAE delta is a lower error. This is predictive contribution under the locked protocol, not a causal effect.\n")
        parts.append(markdown_table(agg, "healthcare", HC_METRICS, ["post_test", "late_pre", "adult_comparison"]))
        latex_parts.append(latex_table(
            agg, "healthcare", ["forecast_mae", "forecast_rmse", "forecast_r2", "n_test"], ["post_test"],
            "One-week-ahead staffed beds occupied. Post-transition test. Delta is against A1.",
        ))
        bar_chart(
            agg, "healthcare", "forecast_mae", "post_test",
            HC_VARIANTS,
            "MAE (beds)",
            out_dir / "healthcare_forecast_mae",
        )
    if "architecture" in domains or domain in {"arch", "all", "healthcare"}:
        caps = pd.DataFrame(capability_rows())
        caps.to_csv(out_dir / "architecture_capabilities.csv", index=False)
        text = capability_markdown(caps)
        (out_dir / "architecture_capabilities.md").write_text(text, encoding="utf-8")
        parts.append("## Architecture capability matrix\n")
        parts.append(text)
        capability_chart(caps, out_dir / "architecture_capabilities")
    (out_dir / "ablation_tables.md").write_text("\n".join(parts), encoding="utf-8")
    (out_dir / "ablation_tables.tex").write_text("\n".join(latex_parts), encoding="utf-8")
    if domain in {"manufacturing", "all"} and "manufacturing" in domains and ((frame["variant"] == "full") & (frame["seed"] == 42)).any():
        reproduction = write_reproduction(frame, out_dir)
        LOG.info("baseline reproduction (seed 42 full):\n%s", reproduction.to_string(index=False))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the digital-twin ablation study")
    parser.add_argument("--domain", required=True, choices=("manufacturing", "healthcare", "arch", "all"))
    parser.add_argument("--seeds", type=int, default=5, help="Number of SAE seeds, starting at 42")
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory with the MetroPT training tables")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(args.out_dir / "ablation.log", encoding="utf-8"),
        ],
    )
    seeds = seed_list(args.seeds)
    rows: list[dict] = []
    wall = time.perf_counter()
    if args.domain in {"manufacturing", "all", "arch"}:
        rows.extend(run_manufacturing(seeds, args.data_dir, args.out_dir))
    if args.domain in {"healthcare", "all", "arch"}:
        rows.extend(run_healthcare(args.out_dir))
    if args.domain == "healthcare":
        previous = args.out_dir / "ablation_tidy.csv"
        if previous.is_file():
            kept = pd.read_csv(previous)
            kept = kept[kept["domain"] == "manufacturing"]
            rows.extend(kept.to_dict("records"))
    if args.domain in {"arch", "all", "healthcare"}:
        rows.extend(numeric_rows([row for row in rows if row.get("domain") != "architecture"]))
    if not rows:
        raise RuntimeError("no results were produced")
    write_outputs(rows, args.out_dir, args.domain)
    LOG.info("finished domain=%s in %.1f min", args.domain, (time.perf_counter() - wall) / 60)


if __name__ == "__main__":
    main()

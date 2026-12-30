"""
PCA feature selection for the manufacturing digital twin.

    python -m ablation.pca_study --data-dir <MetroPT package> --seeds 5

PCA is fit on the standardised training rows only. Enough components are kept
to explain 95% of the variance, and each component contributes the original
feature with its largest absolute loading. The same sparse autoencoder is then
trained on all 23 features and on the selected subset, and both are scored on
the test period.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from ablation.mfg_data import FULL_FEATURES, MetroStudyData, load_study_data
from ablation.mfg_eval import evaluate_test, freeze_thresholds, ranking_metrics
from ablation.mfg_model import _fit_mask, score_matrix, train_sae
from ablation.paths import REPO_ROOT, RESULTS_DIR
from ablation.seeding import seed_list

LOG = logging.getLogger("ablation.pca")
OUT_DIR = REPO_ROOT / "results" / "pca_manufacturing"
HIDDEN_DIM = 64
MERGE_MINUTES = 30.0
METRICS = [
    "auroc", "pr_auc", "events_detected", "detected_E2", "detected_E3", "detected_E4",
    "false_alarm_episodes_per_day", "episode_overlap_precision", "alarm_episodes", "threshold",
]


def select_features(train: np.ndarray, names: tuple[str, ...], variance: float = 0.95) -> pd.DataFrame:
    """Pick one original feature per retained principal component."""
    x = train.astype(np.float64)
    std = x.std(axis=0)
    x = (x - x.mean(axis=0)) / np.where(std < 1e-6, 1.0, std)
    pca = PCA(n_components=variance, svd_solver="full").fit(x)

    chosen: list[int] = []
    rows = []
    for i, loadings in enumerate(pca.components_):
        order = np.argsort(-np.abs(loadings), kind="stable")
        j = next(int(k) for k in order if k not in chosen)
        chosen.append(j)
        rows.append({
            "component": i + 1,
            "explained_variance": float(pca.explained_variance_ratio_[i]),
            "feature": names[j],
            "loading": float(loadings[j]),
        })
    table = pd.DataFrame(rows)
    table["cumulative_variance"] = table["explained_variance"].cumsum()
    return table


def _baseline_cache(data: MetroStudyData, seed: int, fallback: Path) -> Path:
    """Reuse the ablation study's full model when it was trained on this same data."""
    cache = RESULTS_DIR / "cache" / "manufacturing"
    meta_path = cache / f"full_h{HIDDEN_DIM}_seed{seed}.json"
    if not meta_path.is_file():
        return fallback
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    mean = data.values[_fit_mask(data, "train")].astype(np.float64).mean(axis=0)
    same = np.allclose(mean, meta["mean"], rtol=1e-9, atol=1e-9)
    return cache if same and Path(meta["model_path"]).is_file() else fallback


def run_variant(data: MetroStudyData, variant: str, features, seed: int, cache: Path) -> list[dict]:
    meta = train_sae(data, features, HIDDEN_DIM, seed, cache, label=variant)
    scores = score_matrix(meta, data.matrix(features), cache / f"{meta['tag']}_scores.npy")
    frozen = freeze_thresholds(scores, data, MERGE_MINUTES)
    rank = ranking_metrics(scores, data)
    LOG.info("%s seed %d best_epoch %d auroc %.4f", variant, seed, meta["best_epoch"], rank["auroc"])
    return [{
        "variant": variant,
        "seed": seed,
        "n_features": meta["n_features"],
        "best_epoch": meta["best_epoch"],
        "auroc": rank["auroc"],
        "pr_auc": rank["pr_auc"],
        **item,
    } for item in evaluate_test(scores, data, frozen)]


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    long = runs.melt(id_vars=["variant", "seed", "budget"], value_vars=METRICS, var_name="metric")
    agg = long.groupby(["budget", "metric", "variant"], sort=False)["value"].agg(["mean", "std"]).unstack("variant")
    table = pd.DataFrame({
        "without_pca": agg[("mean", "full")],
        "without_pca_std": agg[("std", "full")],
        "with_pca": agg[("mean", "pca")],
        "with_pca_std": agg[("std", "pca")],
    })
    table["difference"] = table["with_pca"] - table["without_pca"]
    return table.reset_index()


def write_report(selected: pd.DataFrame, summary: pd.DataFrame, n_seeds: int, path: Path) -> None:
    lines = [
        "# Manufacturing digital twin: PCA feature selection",
        "",
        (f"PCA kept {len(selected)} components explaining "
        f"{selected['cumulative_variance'].iloc[-1]:.1%} of the training variance."),
        ("Each component contributes the feature with its largest absolute loading "
        "that has not already been chosen."),
        "",
        "| Component | Variance | Cumulative | Selected feature | Loading |",
        "|---:|---:|---:|---|---:|",
    ]
    for r in selected.itertuples(index=False):
        lines.append(f"| PC{r.component} | {r.explained_variance:.3f} | {r.cumulative_variance:.3f} "
                     f"| {r.feature} | {r.loading:.3f} |")
    lines += [
        "",
        f"Test-period results, mean over {n_seeds} seed(s). Budget is the target alarm episodes per day.",
        "AUROC and PR-AUC do not depend on the budget. Precision averages skip seeds with no alarm episodes.",
        "",
        f"| Budget | Metric | Without PCA (23) | With PCA ({len(selected)}) | Difference |",
        "|---|---|---:|---:|---:|",
    ]
    for r in summary.itertuples(index=False):
        if r.metric in ("auroc", "pr_auc") and r.budget != "1.0":
            continue
        lines.append(f"| {r.budget} | {r.metric} | {r.without_pca:.4f} | {r.with_pca:.4f} | {r.difference:+.4f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare the manufacturing twin with and without PCA feature selection")
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory with the MetroPT training tables")
    parser.add_argument("--seeds", type=int, default=5, help="Number of SAE seeds, starting at 42")
    parser.add_argument("--variance", type=float, default=0.95, help="Fraction of variance the PCA components keep")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("ablation.train").setLevel(logging.WARNING)

    data = load_study_data(args.data_dir)
    LOG.info("loaded %s", data.source)
    selected = select_features(data.values[_fit_mask(data, "train")], FULL_FEATURES, args.variance)
    selected.to_csv(args.out_dir / "selected_features.csv", index=False)
    subset = tuple(name for name in FULL_FEATURES if name in set(selected["feature"]))
    LOG.info("selected %d features: %s", len(subset), ", ".join(subset))

    cache = args.out_dir / "cache"
    rows = []
    for seed in seed_list(args.seeds):
        rows += run_variant(data, "full", "full", seed, _baseline_cache(data, seed, cache))
        rows += run_variant(data, "pca", subset, seed, cache)
    runs = pd.DataFrame(rows)
    runs.to_csv(args.out_dir / "runs.csv", index=False)
    summary = summarise(runs)
    summary.to_csv(args.out_dir / "comparison.csv", index=False)
    write_report(selected, summary, args.seeds, args.out_dir / "REPORT.md")
    LOG.info("results written to %s", args.out_dir)


if __name__ == "__main__":
    main()

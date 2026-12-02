"""Tidy results, mean/std tables, and one figure per domain."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLUMNS = ["domain", "variant", "seed", "scenario", "metric", "value"]


def tidy_frame(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    missing = [name for name in COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError(f"tidy rows are missing {missing}")
    return frame[COLUMNS].sort_values(COLUMNS).reset_index(drop=True)


def baseline_variant(domain: str, metric: str) -> str | None:
    if domain == "manufacturing":
        return "full"
    if domain == "healthcare" and metric.startswith("forecast_"):
        return "admissions_plus_flu"
    if domain == "healthcare":
        return "full"
    return None


def _sample_std(values: pd.Series) -> float:
    if len(values) < 2:
        return 0.0
    return float(values.std(ddof=1))


def aggregate(tidy: pd.DataFrame) -> pd.DataFrame:
    """Mean and sample std over seeds, and the difference from the full variant."""
    grouped = (
        tidy.groupby(["domain", "variant", "scenario", "metric"], as_index=False)
        .agg(n=("value", "count"), mean=("value", "mean"), std=("value", _sample_std))
    )
    grouped["baseline_name"] = [
        baseline_variant(row.domain, row.metric) for row in grouped.itertuples(index=False)
    ]
    ref = grouped.loc[:, ["domain", "variant", "scenario", "metric", "mean"]].rename(
        columns={"variant": "baseline_name", "mean": "full_mean"}
    )
    merged = grouped.merge(ref, on=["domain", "scenario", "metric", "baseline_name"], how="left")
    merged["delta_vs_full"] = merged["mean"] - merged["full_mean"]
    merged = merged.rename(columns={"baseline_name": "baseline_variant"})
    return merged.sort_values(["domain", "scenario", "metric", "variant"]).reset_index(drop=True)


def _tex(text: str) -> str:
    return str(text).replace("_", r"\_")


def _fmt(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "--"
    return f"{value:.4f}"


def markdown_table(agg: pd.DataFrame, domain: str, metrics: list[str], scenarios: list[str] | None = None) -> str:
    sub = agg[agg["domain"] == domain]
    if scenarios is not None:
        sub = sub[sub["scenario"].isin(scenarios)]
    sub = sub[sub["metric"].isin(metrics)]
    lines = ["| Variant | Scenario | Metric | Mean | Std | Delta vs full |", "|---|---|---|---:|---:|---:|"]
    for row in sub.itertuples(index=False):
        lines.append(
            f"| {row.variant} | {row.scenario} | {row.metric} | {_fmt(row.mean)} | {_fmt(row.std)} | {_fmt(row.delta_vs_full)} |"
        )
    return "\n".join(lines) + "\n"


def latex_table(agg: pd.DataFrame, domain: str, metrics: list[str], scenarios: list[str] | None, caption: str) -> str:
    sub = agg[(agg["domain"] == domain) & (agg["metric"].isin(metrics))]
    if scenarios is not None:
        sub = sub[sub["scenario"].isin(scenarios)]
    body = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\begin{tabular}{lllrrr}",
        r"\hline",
        r"Variant & Scenario & Metric & Mean & Std & $\Delta$ full \\",
        r"\hline",
    ]
    for row in sub.itertuples(index=False):
        body.append(
            f"{_tex(row.variant)} & {_tex(row.scenario)} & {_tex(row.metric)} & {_fmt(row.mean)} & {_fmt(row.std)} & {_fmt(row.delta_vs_full)} \\\\"
        )
    body.extend([
        r"\hline",
        r"\end{tabular}",
        rf"\caption{{{caption}}}",
        r"\end{table}",
        "",
    ])
    return "\n".join(body)


def bar_chart(agg: pd.DataFrame, domain: str, metric: str, scenario: str, variants: list[str],
              ylabel: str, stem: Path) -> None:
    """One bar chart with error bars, sized for an IEEE single column."""
    sub = agg[(agg["domain"] == domain) & (agg["metric"] == metric) & (agg["scenario"] == scenario)]
    sub = sub.set_index("variant").reindex(variants).dropna(subset=["mean"])
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    x = np.arange(len(sub))
    ax.bar(x, sub["mean"].to_numpy(), yerr=sub["std"].to_numpy(), color="#4C78A8",
           ecolor="black", capsize=2, width=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([name.replace("_", "\n") for name in sub.index], fontsize=7)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)


def capability_chart(capabilities: pd.DataFrame, stem: Path) -> None:
    counts = capabilities.groupby("domain")[["model_only", "full_twin"]].sum()
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    x = np.arange(len(counts))
    ax.bar(x - 0.15, counts["model_only"], width=0.3, label="Model only", color="#9E9E9E")
    ax.bar(x + 0.15, counts["full_twin"], width=0.3, label="Full twin", color="#4C78A8")
    ax.set_xticks(x)
    ax.set_xticklabels([name.title() for name in counts.index], fontsize=8)
    ax.set_ylabel("Questions the mode can answer", fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
    ax.legend(fontsize=7, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)


def capability_markdown(capabilities: pd.DataFrame) -> str:
    lines = ["| Domain | Question | Model only | Full twin |", "|---|---|---:|---:|"]
    for row in capabilities.itertuples(index=False):
        lines.append(f"| {row.domain} | {row.question} | {row.model_only} | {row.full_twin} |")
    return "\n".join(lines) + "\n"

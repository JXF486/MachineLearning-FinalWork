"""结果图表生成（全部由真实实验结果绘制，不使用示意曲线）。

图表规范：每张图含标题、轴标签、图例、清晰刻度；dpi=150；保存到 outputs/figures/。
Windows 环境下为避免中文字体缺失问题，图内文字统一使用英文（已记录决策日志）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from b1_framingham.config import project_root

MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "mlp": "MLP",
}
IMPUTER_LABELS = {
    "median_mode": "Median/Mode",
    "knn": "KNN (k=5, distance)",
    "iterative": "Iterative (MICE-like)",
}
PATTERN_LABELS = {
    "mcar_all_features": "MCAR (all 15 features)",
    "concentrated_key_features": "Concentrated (8 key clinical features)",
}

DPI = 150


def _save(fig: plt.Figure, path: str | Path) -> str:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_missingness_by_feature(audit: dict[str, Any], path: str | Path) -> str:
    """各特征自然缺失率柱状图（数据审计图 01）。"""
    per_col = audit["per_column"]
    cols = list(per_col.keys())
    rates = [per_col[c]["missing_rate"] * 100 for c in cols]
    order = np.argsort(rates)[::-1]
    cols = [cols[i] for i in order]
    rates = [rates[i] for i in order]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.bar(range(len(cols)), rates, color="#4C72B0")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Natural missing rate (%)")
    ax.set_xlabel("Feature")
    ax.set_title(
        f"Natural missingness by feature (n={audit['n_rows']} rows, "
        f"total missing cells={audit['total_missing_cells']})"
    )
    for bar, rate in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, rate, f"{rate:.1f}",
                ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, max(rates) * 1.15 if max(rates) > 0 else 1)
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, path)


def plot_target_distribution(audit: dict[str, Any], path: str | Path) -> str:
    """标签分布图（数据审计图 02）。"""
    t = audit["target"]
    counts = [t["n_negative"], t["n_positive"]]
    labels = ["0 (no CHD)", "1 (CHD)"]
    total = sum(counts)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(labels, counts, color=["#55A868", "#C44E52"])
    for bar, c in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, c,
                f"{c}\n({c / total * 100:.1f}%)", ha="center", va="bottom")
    ax.set_ylabel("Number of subjects")
    ax.set_title(
        f"Target distribution: {audit['target_col']} "
        f"(positive rate {t['positive_rate'] * 100:.1f}%, class imbalance present)"
    )
    ax.set_ylim(0, max(counts) * 1.25)
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, path)


def plot_metric_curves(
    results_df: pd.DataFrame,
    metric: str,
    path: str | Path,
    phase: str = "main",
    title_extra: str = "",
) -> str:
    """各模型在不同插补方法下的 缺失率-指标 曲线（每模型一个子图）。

    主实验（单一模式）：每条线一种插补方法。
    扩展实验（两种模式）：实线=MCAR，虚线=集中缺失，同色同插补方法。
    """
    sub = results_df[
        (results_df["experiment_type"] == phase)
        & (results_df["status"] == "success")
    ]
    if sub.empty:
        raise ValueError(f"没有可用于绘图的成功结果 (phase={phase}, metric={metric})")

    models = [m for m in MODEL_LABELS if m in sub["model"].unique()]
    imputers = [i for i in IMPUTER_LABELS if i in sub["imputer"].unique()]
    patterns = [p for p in PATTERN_LABELS if p in sub["missing_pattern"].unique()]

    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 5), sharey=True)
    if len(models) == 1:
        axes = [axes]

    imputer_colors = dict(zip(imputers, plt.cm.tab10.colors))

    for ax, model in zip(axes, models):
        for imputer in imputers:
            for pi, pattern in enumerate(patterns):
                sel = sub[
                    (sub["model"] == model)
                    & (sub["imputer"] == imputer)
                    & (sub["missing_pattern"] == pattern)
                ]
                if sel.empty:
                    continue
                curve = sel.groupby("target_simulated_missing_rate")[metric].mean()
                linestyle = "--" if (len(patterns) > 1 and pi == 1) else "-"
                ax.plot(
                    curve.index.values,
                    curve.values,
                    marker="o",
                    markersize=4,
                    linestyle=linestyle,
                    color=imputer_colors[imputer],
                    label=f"{IMPUTER_LABELS[imputer]}"
                    + (f" — {PATTERN_LABELS[pattern].split(' (')[0]}" if len(patterns) > 1 else ""),
                )
        ax.set_xticks(sorted(sub["target_simulated_missing_rate"].unique()))
        ax.set_xlabel("Simulated missing rate (fraction of observable cells)")
        ax.set_title(MODEL_LABELS.get(model, model))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    axes[0].set_ylabel(metric.replace("_", " ").title()
                       + (" (AUC)" if metric == "roc_auc" else ""))
    fig.suptitle(
        f"{phase.capitalize()} experiment: {metric.replace('_', ' ')} vs missing rate"
        + (f" — {title_extra}" if title_extra else ""),
        fontsize=13,
    )
    fig.subplots_adjust(top=0.85)
    return _save(fig, path)


def plot_imputation_error_curves(err_df: pd.DataFrame, path: str | Path) -> str:
    """插补 MAE/RMSE 随缺失率变化图（标准化空间汇总口径）。

    err_df: imputation_error_summary.csv 中的 feature=ALL_POOLED_STD_SPACE 行。
    """
    pooled = err_df[err_df["feature"] == "ALL_POOLED_STD_SPACE"].copy()
    if pooled.empty:
        raise ValueError("插补误差汇总中没有汇总行（feature=ALL_POOLED_STD_SPACE）")

    imputers = [i for i in IMPUTER_LABELS if i in pooled["imputer"].unique()]
    patterns = [p for p in PATTERN_LABELS if p in pooled["missing_pattern"].unique()]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for metric, ax in zip(["mae", "rmse"], axes):
        for imputer in imputers:
            for pi, pattern in enumerate(patterns):
                sel = pooled[
                    (pooled["imputer"] == imputer) & (pooled["missing_pattern"] == pattern)
                ]
                if sel.empty:
                    continue
                curve = sel.groupby("target_simulated_missing_rate")[metric].mean()
                linestyle = "--" if (len(patterns) > 1 and pi == 1) else "-"
                ax.plot(
                    curve.index.values,
                    curve.values,
                    marker="s",
                    markersize=4,
                    linestyle=linestyle,
                    label=IMPUTER_LABELS[imputer]
                    + (f" — {PATTERN_LABELS[pattern].split(' (')[0]}" if len(patterns) > 1 else ""),
                )
        ax.set_xlabel("Simulated missing rate (fraction of observable cells)")
        ax.set_ylabel(f"{metric.upper()} (standardized space)")
        ax.set_title(f"Imputation {metric.upper()} on artificially masked cells")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(
        "Imputation error (continuous features, pooled in train-fitted standardized space)",
        fontsize=13,
    )
    fig.subplots_adjust(top=0.85)
    return _save(fig, path)


def default_figure_dir(config: dict) -> Path:
    return project_root(config) / "outputs" / "figures"

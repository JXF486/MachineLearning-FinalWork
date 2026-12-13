from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_ROOT = Path(__file__).resolve().parents[1]

for _font in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"):
    try:
        plt.rcParams["font.sans-serif"] = [_font]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

METHODS = ("median_mode", "knn", "iterative")
LABELS = {"median_mode": "中位数/众数", "knn": "KNN", "iterative": "迭代插补"}
COLORS = {"median_mode": "#4C78A8", "knn": "#E45756", "iterative": "#54A24B"}

RATE_COLS = ("missing_rate", "target_simulated_missing_rate", "missingness_rate", "缺失率")

def _summary_rows(df: pd.DataFrame) -> pd.DataFrame:
    """误差表若含逐特征行，只取 __ALL__ 汇总行，避免把 8 个特征重复计入均值。"""
    if "feature" in df.columns and (df["feature"] == "__ALL__").any():
        return df[df["feature"] == "__ALL__"]
    return df

def _rate_col(df: pd.DataFrame):
    return next((c for c in RATE_COLS if c in df.columns), None)

def _require_columns(df: pd.DataFrame, cols, source: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{source} 缺少字段：{missing}；现有字段：{list(df.columns)}")

def _read_csv(path: str | None, label: str):
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{label}文件不存在：{p}")
    return pd.read_csv(p)

def plot_error_curves(errors: pd.DataFrame, out_dir: Path) -> Path | None:
    if errors is None:
        print("[跳过] 未提供 --errors，跳过插补误差曲线")
        return None

    rate_col = _rate_col(errors)
    method_col = next((c for c in ("imputer", "method", "插补方法") if c in errors), None)
    mae_col = next((c for c in ("mae_scaled", "mae") if c in errors), None)
    rmse_col = next((c for c in ("rmse_scaled", "rmse") if c in errors), None)
    if not all([rate_col, method_col, mae_col]):
        print(f"[跳过] 误差表字段不足（需缺失率/方法/MAE）：{list(errors.columns)}")
        return None

    errors = _summary_rows(errors)
    space = "标准化空间" if mae_col == "mae_scaled" else "原始量纲"
    fig, axes = plt.subplots(1, 2 if rmse_col else 1, figsize=(12, 4.5), sharex=True)
    axes = np.atleast_1d(axes)
    specs = [(axes[0], mae_col, f"MAE（{space}）")]
    if rmse_col:
        specs.append((axes[1], rmse_col, f"RMSE（{space}）"))

    for ax, col, title in specs:
        for m in METHODS:
            sub = errors[errors[method_col] == m]
            if sub.empty:
                continue
            g = sub.groupby(rate_col)[col].agg(["mean", "std"]).sort_index()
            ax.errorbar(g.index, g["mean"], yerr=g["std"], marker="o",
                        label=LABELS[m], color=COLORS[m], capsize=3)
        ax.set_xlabel("模拟缺失率")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("成员 C 图 1　三种插补方法的插补误差对比")
    fig.tight_layout()
    out = out_dir / "c01_imputation_error_curves.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"[生成] {out}")
    return out

def _resolve_auc_channels(df: pd.DataFrame):
    if "roc_auc_mean" in df.columns:
        return "roc_auc_mean", ("roc_auc_std" if "roc_auc_std" in df.columns else None)
    if "roc_auc" in df.columns:
        return "roc_auc", None
    raise ValueError(
        f"结果表需要 roc_auc 或 roc_auc_mean 列；现有字段：{list(df.columns)}"
    )

def _agg_auc(sub: pd.DataFrame, mean_col: str, std_col, rate_col: str = "missing_rate"):
    if std_col:
        g = sub.groupby(rate_col)[[mean_col, std_col]].mean().sort_index()
        return g.index, g[mean_col], g[std_col]
    g = sub.groupby(rate_col)[mean_col].agg(["mean", "std"]).sort_index()
    return g.index, g["mean"], g["std"]

def plot_auc_curves(results: pd.DataFrame, out_dir: Path) -> Path | None:
    if results is None:
        return None
    rate_col = _rate_col(results)
    _require_columns(results, [rate_col, "imputer", "model"], "结果表")
    mean_col, std_col = _resolve_auc_channels(results)

    models = sorted(results["model"].dropna().unique().tolist())
    n = max(len(models), 1)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.5), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)

    for ax, model in zip(axes, models):
        for m in METHODS:
            sub = results[(results["model"] == model) & (results["imputer"] == m)]
            if sub.empty:
                continue
            idx, mean, std = _agg_auc(sub, mean_col, std_col, rate_col=rate_col)
            ax.errorbar(idx, mean, yerr=std, marker="o",
                        label=LABELS[m], color=COLORS[m], capsize=3)
        ax.set_title(f"模型：{model}")
        ax.set_xlabel("模拟缺失率")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("ROC-AUC")
    fig.suptitle("成员 C 图 2　三种插补方法下分类性能随缺失率的变化")
    fig.tight_layout()
    out = out_dir / "c02_imputer_auc_curves.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"[生成] {out}")
    return out

def plot_dual_evidence(errors: pd.DataFrame, results: pd.DataFrame,
                       out_dir: Path) -> Path | None:
    if errors is None or results is None:
        print("[跳过] 双证据链图需要 --errors 与 --results 同时提供")
        return None
    rate_col = _rate_col(errors)
    method_col = next((c for c in ("imputer", "method", "插补方法") if c in errors), None)
    mae_col = next((c for c in ("mae_scaled", "mae") if c in errors), None)
    if not all([rate_col, method_col, mae_col]):
        print("[跳过] 误差表字段不足，无法生成双证据链图")
        return None
    errors = _summary_rows(errors)
    res_rate = _rate_col(results)
    _require_columns(results, [res_rate, "imputer"], "结果表")
    mean_col, _ = _resolve_auc_channels(results)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for m in METHODS:
        e = errors[errors[method_col] == m]
        if not e.empty:
            ge = e.groupby(rate_col)[mae_col].mean().sort_index()
            axes[0].plot(ge.index, ge.values, marker="o", label=LABELS[m], color=COLORS[m])
        r = results[results["imputer"] == m]
        if not r.empty:
            idx, mean, _ = _agg_auc(r, mean_col, None, rate_col=res_rate)
            axes[1].plot(idx, mean.values, marker="o", label=LABELS[m], color=COLORS[m])
    axes[0].set_title("证据链一：插补误差")
    axes[0].set_ylabel("MAE")
    axes[1].set_title("证据链二：分类性能")
    axes[1].set_ylabel("ROC-AUC")
    for ax in axes:
        ax.set_xlabel("模拟缺失率")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("成员 C 图 3　插补误差链与分类性能链对照（两者不必同向）")
    fig.tight_layout()
    out = out_dir / "c03_dual_evidence.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"[生成] {out}")
    return out

def main() -> int:
    parser = argparse.ArgumentParser(description="生成成员 C 的插补对照图")
    parser.add_argument("--results", help="主实验结果 CSV（统一字段）")
    parser.add_argument("--errors", help="插补误差汇总 CSV（imputation_error_summary）")
    parser.add_argument(
        "--out-dir", default=str(_ROOT / "analysis" / "figures"), help="图片输出目录"
    )
    args = parser.parse_args()

    if not args.results and not args.errors:
        parser.error("至少提供 --results 或 --errors 之一；脚本不会编造数据")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = _read_csv(args.results, "实验结果")
    errors = _read_csv(args.errors, "插补误差")

    made = []
    made.append(plot_error_curves(errors, out_dir))
    made.append(plot_auc_curves(results, out_dir))
    made.append(plot_dual_evidence(errors, results, out_dir))
    made = [m for m in made if m]
    if not made:
        print("未能生成任何图，请检查输入 CSV 的字段。", file=sys.stderr)
        return 1
    print(f"完成，共生成 {len(made)} 张图，输出目录：{out_dir}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

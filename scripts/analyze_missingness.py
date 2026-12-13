"""缺失机制核验：生成成员 B 的缺失模式对照表与图。

用途：在冻结划分上复核协议 §3 的缺失率口径——
- 新增遮蔽数 = round(rate × 原本可观测单元数)，实际新增率与目标率一致；
- 集中模式预算分母仍为全部 15 个特征的可观测单元数；
- 掩码只落在原本可观测的单元上，且训练/测试集使用同一 mask_seed。

产物（默认写入 outputs/）：
- outputs/tables/eda/natural_missingness.csv
- outputs/tables/eda/missing_pattern_comparison.csv
- outputs/tables/eda/concentrated_key_feature_stats.csv
- outputs/figures/eda/natural_missingness.png
- outputs/figures/eda/missing_rate_verification.png

该脚本只做核验，不参与正式实验，也不写 outputs/tables 下的正式结果表。
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from b1_framingham.data import CONTINUOUS_COLS, load_dataset  # noqa: E402
from b1_framingham.missingness import (  # noqa: E402
    PATTERN_CONCENTRATED,
    PATTERN_MCAR,
    make_missing_mask,
)
from b1_framingham.split import make_train_test_split  # noqa: E402

SPLIT_SEED = 42
MASK_SEED = 42
MCAR_RATES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
CONCENTRATED_RATES = (0.0, 0.1, 0.2, 0.3, 0.4)


def natural_missingness_report(X: pd.DataFrame) -> pd.DataFrame:
    """逐特征自然缺失数量与比例（B 的 EDA/报告口径）。"""
    counts = X.isna().sum()
    return pd.DataFrame(
        {
            "feature": X.columns,
            "missing_count": counts.to_numpy(),
            "missing_rate": counts.to_numpy() / len(X),
            "observed_count": X.notna().sum().to_numpy(),
        }
    ).set_index("feature")


def main() -> None:
    table_dir = ROOT / "outputs" / "tables" / "eda"
    figure_dir = ROOT / "outputs" / "figures" / "eda"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    data_path = ROOT / "data" / "raw" / "framingham.csv"
    X, y = load_dataset(data_path)
    split = make_train_test_split(X, y, test_size=0.2, random_state=SPLIT_SEED)

    natural = natural_missingness_report(X)
    natural.to_csv(table_dir / "natural_missingness.csv")

    rows: list[dict] = []
    key_rows: list[dict] = []
    for rate in MCAR_RATES:
        for split_name in ("train", "test"):
            split_X = split[f"X_{split_name}"]
            patterns = [(PATTERN_MCAR, None)]
            if rate in CONCENTRATED_RATES:
                patterns.append((PATTERN_CONCENTRATED, CONTINUOUS_COLS))
            for pattern, key_cols in patterns:
                mask, stats = make_missing_mask(
                    split_X,
                    rate,
                    pattern,
                    MASK_SEED,
                    key_cols=list(key_cols) if key_cols else None,
                )
                rows.append(
                    {
                        "split": split_name,
                        "set_rate": rate,
                        "pattern": stats["pattern"],
                        "observable_count": stats["n_observable_before"],
                        "n_masked": stats["n_masked_actual"],
                        "actual_added_rate": stats["actual_added_rate"],
                    }
                )
                if pattern == PATTERN_CONCENTRATED:
                    for column in CONTINUOUS_COLS:
                        col_stats = stats["per_column"][column]
                        key_rows.append(
                            {
                                "split": split_name,
                                "set_rate": rate,
                                "pattern": stats["pattern"],
                                "feature": column,
                                **col_stats,
                            }
                        )

    comparison = pd.DataFrame(rows)
    comparison.to_csv(table_dir / "missing_pattern_comparison.csv", index=False)
    pd.DataFrame(key_rows).to_csv(
        table_dir / "concentrated_key_feature_stats.csv", index=False
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    natural["missing_rate"].sort_values().plot(kind="barh", ax=ax, color="#4C78A8")
    ax.set_xlabel("Natural missingness rate")
    ax.set_ylabel("Feature")
    ax.set_title("Natural missingness by feature")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "natural_missingness.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for split_name in ("train", "test"):
        subset = comparison[
            (comparison["split"] == split_name)
            & (comparison["pattern"] == PATTERN_CONCENTRATED)
        ].sort_values("set_rate")
        ax.plot(
            subset["set_rate"],
            subset["actual_added_rate"],
            marker="o",
            label=f"{split_name} concentrated",
        )
    ax.plot([0.0, 0.4], [0.0, 0.4], "--", color="gray", label="target")
    ax.set_xlabel("Target added missing rate")
    ax.set_ylabel("Actual added missing rate")
    ax.set_title("Concentrated-mask actual rate in frozen split")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "missing_rate_verification.png", dpi=180)
    plt.close(fig)

    print(f"[ok] 表格已写入 {table_dir}")
    print(f"[ok] 图已写入 {figure_dir}")
    print(comparison.tail(6).to_string(index=False))


if __name__ == "__main__":
    main()

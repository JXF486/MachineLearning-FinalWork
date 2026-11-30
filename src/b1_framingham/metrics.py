"""分类评价指标与性能退化边界分析。

规则（冻结口径）：
- ROC-AUC 为主指标，使用 predict_proba 的正类概率；
- Accuracy/Balanced Accuracy/Precision/Recall/F1 统一使用 0.5 阈值；
- 测试标签只有一个类别时 AUC 记为 NaN 并记录原因（本数据分层划分下不应出现）；
- 断崖判定为项目内操作性判据：相邻梯度 AUC 下降 >=0.05 且下一梯度未明显反弹
  (反弹 <=0.02)；退化起点为首次 D(r)=AUC(0)-AUC(r) >= 0.05 的缺失率。
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

__all__ = [
    "evaluate_classifier",
    "detect_degradation_boundary",
    "METRIC_NAMES",
]

METRIC_NAMES = (
    "roc_auc",
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "average_precision",
)


def evaluate_classifier(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    y_proba: np.ndarray,
) -> dict[str, Any]:
    """计算全部评价指标；返回数值型指标（不写格式化字符串）。"""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    y_proba = np.asarray(y_proba, dtype=float)

    warnings: list[str] = []
    metrics: dict[str, Any] = {}

    if len(np.unique(y_true)) < 2:
        warnings.append("测试标签只有一个类别，roc_auc/average_precision 记为 NaN。")
        metrics["roc_auc"] = float("nan")
        metrics["average_precision"] = float("nan")
    else:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
        metrics["average_precision"] = float(average_precision_score(y_true, y_proba))

    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
    metrics["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
    # 正类为 1；零除时 sklearn 返回 0 并警告，属可解释行为，不吞异常
    metrics["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    metrics["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
    metrics["f1"] = float(f1_score(y_true, y_pred, zero_division=0))

    result = {"metrics": metrics, "n_test": int(len(y_true)), "warnings": warnings}
    return result


def detect_degradation_boundary(
    curve_df,
    drop_threshold: float = 0.05,
    rebound_tolerance: float = 0.02,
    rate_col: str = "target_simulated_missing_rate",
    auc_col: str = "roc_auc_mean",
    repeat_aucs: dict[float, list[float]] | None = None,
    min_direction_ratio: float = 0.8,
) -> dict[str, Any]:
    """检测某“模型+插补(+模式)”组合的退化起点与候选断崖区间。

    curve_df: 至少包含 rate_col 与 auc_col 两列（AUC 随缺失率的均值曲线）。
    repeat_aucs: 可选；{缺失率: [各 mask_seed 的 AUC, ...]}。提供且重复数 >= 2 时，
      候选断崖须同时满足“同方向下降的重复比例 >= min_direction_ratio”
      （Word 方案 Table 13：主实验 5 次重复中 >= 4 次同方向下降，即 0.8）。
    返回:
      baseline_auc: 缺失率 0 的 AUC（若无 0 点，用最小缺失率并在备注说明）
      degradation_start_rate: 首次 D(r) >= drop_threshold 的缺失率（无则 None）
      cliff_candidates: [{rate_from, rate_to, auc_from, auc_to, drop,
                          next_rebound, has_next_gradient, direction_count,
                          n_repeats}]
      note: 判据说明（0.05/0.02 为项目预先设定的操作性阈值，非通用标准）
    """
    df = curve_df.sort_values(rate_col).reset_index(drop=True)
    rates = df[rate_col].to_numpy(dtype=float)
    aucs = df[auc_col].to_numpy(dtype=float)

    note = (
        f"判据：相邻缺失率 AUC 下降 >= {drop_threshold} 且下一梯度反弹 <= "
        f"{rebound_tolerance} 记为候选断崖区间；退化起点为 D(r)>= {drop_threshold} "
        "的首个缺失率。阈值是本项目预先设定的操作性判据，不是通用标准。"
    )
    if repeat_aucs is not None:
        n_rep = min((len(v) for v in repeat_aucs.values()), default=0)
        if n_rep >= 2:
            need = int(np.ceil(min_direction_ratio * n_rep))
            note += f" 另按 Word 方案 Table 13 要求：{n_rep} 次重复中同方向下降 >= {need} 次。"
        else:
            note += " 重复数不足 2，方向一致性校验未启用（单种子结果只作候选）。"

    def _direction_ok(rate_from: float, rate_to: float) -> tuple[bool, int | None, int | None]:
        """方向一致性校验；未提供重复数据时返回 (True, None, None)。"""
        if repeat_aucs is None:
            return True, None, None
        cur = repeat_aucs.get(float(rate_from))
        nxt = repeat_aucs.get(float(rate_to))
        if not cur or not nxt:
            return True, None, None
        n_repeats = min(len(cur), len(nxt))
        if n_repeats < 2:
            return True, None, None
        need = int(np.ceil(min_direction_ratio * n_repeats))
        direction_count = sum(1 for a, b in zip(cur[:n_repeats], nxt[:n_repeats]) if b < a)
        return direction_count >= need, direction_count, n_repeats

    if len(df) == 0 or np.all(np.isnan(aucs)):
        return {
            "baseline_auc": None,
            "baseline_note": "曲线为空或 AUC 全为 NaN",
            "degradation_start_rate": None,
            "cliff_candidates": [],
            "note": note,
        }

    if rates[0] == 0.0:
        baseline = float(aucs[0])
        baseline_note = "以缺失率 0（仅自然缺失）为基准。"
    else:
        baseline = float(aucs[0])
        baseline_note = (
            f"曲线无 0% 缺失率点，以最小缺失率 {rates[0]:.1f} 的 AUC 作为基准。"
        )

    # 退化起点
    start_rate = None
    for r, a in zip(rates, aucs):
        if not np.isnan(a) and (baseline - a) >= drop_threshold:
            start_rate = float(r)
            break

    # 相邻梯度断崖候选
    cliffs: list[dict[str, Any]] = []
    for i in range(len(rates) - 1):
        a_from, a_to = aucs[i], aucs[i + 1]
        if np.isnan(a_from) or np.isnan(a_to):
            continue
        drop = float(a_from - a_to)
        if drop >= drop_threshold:
            if i + 2 < len(rates):
                nxt = aucs[i + 2]
                if np.isnan(nxt):
                    rebound, has_next = None, False
                else:
                    rebound = float(nxt - a_to)
                    has_next = True
                is_candidate = rebound is None or rebound <= rebound_tolerance
            else:
                rebound, has_next = None, False
                is_candidate = True  # 下降发生在最后一个梯度，无后续梯度可验证
            if is_candidate:
                dir_ok, direction_count, n_repeats = _direction_ok(
                    float(rates[i]), float(rates[i + 1])
                )
                if dir_ok:
                    cliffs.append(
                        {
                            "rate_from": float(rates[i]),
                            "rate_to": float(rates[i + 1]),
                            "auc_from": float(a_from),
                            "auc_to": float(a_to),
                            "drop": drop,
                            "next_rebound": rebound,
                            "has_next_gradient": has_next,
                            "direction_count": direction_count,
                            "n_repeats": n_repeats,
                        }
                    )

    return {
        "baseline_auc": baseline,
        "baseline_note": baseline_note,
        "degradation_start_rate": start_rate,
        "cliff_candidates": cliffs,
        "note": note,
    }

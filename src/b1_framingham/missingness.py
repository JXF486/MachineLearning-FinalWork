"""缺失掩码生成与应用（MCAR 均匀缺失与关键临床特征集中缺失）。

核心规则（冻结口径，见 docs/experiment_protocol.md）：
- 候选集 = 原本可观测（非 NaN）的预测特征单元；自然缺失不参与、不丢失。
- 新增遮蔽数量按目标比例精确计算：n_masked = round(rate * 可观测单元数)。
- 同一 (split, mask_seed, pattern) 使用同一随机排列按比例取前 N 个单元，
  因此缺失率递增时掩码具有嵌套关系，便于配对比较。
- concentrated_key_features 模式的预算分母仍是全部 15 个特征的可观测单元总数，
  仅在 8 个关键连续特征中抽取；预算超出候选时必须报错，不得静默缩减。
- 掩码生成不读取、不接收标签列。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

PATTERN_MCAR = "mcar_all_features"
PATTERN_CONCENTRATED = "concentrated_key_features"
VALID_PATTERNS = (PATTERN_MCAR, PATTERN_CONCENTRATED)

MASKING_FORMULA = "n_masked = round(target_rate * n_observable_candidate_cells)"


class MaskError(ValueError):
    """掩码生成条件不满足。"""


def _feature_matrix(X: pd.DataFrame) -> np.ndarray:
    return X.to_numpy()


def _check_features_only(X: pd.DataFrame, target_col: str = "TenYearCHD") -> None:
    if target_col in X.columns:
        raise MaskError(
            f"检测到标签列 {target_col} 被传入缺失掩码模块；标签严禁参与缺失模拟。"
        )


def make_missing_mask(
    X: pd.DataFrame,
    rate: float,
    pattern: str,
    random_state: int,
    key_cols: list[str] | None = None,
    target_col: str = "TenYearCHD",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """为特征矩阵 X 生成布尔掩码（True = 该单元将被遮蔽为 NaN）。

    返回:
      mask: 与 X 同形状的 bool DataFrame
      stats: 目标/实际缺失率、各列遮蔽数量等统计信息（可复现审计）
    """
    _check_features_only(X, target_col)
    if not (0.0 <= rate <= 1.0):
        raise ValueError(f"缺失率必须在 [0,1] 内，当前为 {rate!r}")
    if pattern not in VALID_PATTERNS:
        raise ValueError(f"未知缺失模式: {pattern!r}，可选 {VALID_PATTERNS}")

    notna = X.notna().to_numpy()  # (n_rows, n_cols)
    total_observed = int(notna.sum())

    if pattern == PATTERN_MCAR:
        candidate_cells = np.argwhere(notna)  # 全部可观测单元
        n_masked_target = int(round(float(rate) * total_observed))
    else:  # concentrated_key_features
        if not key_cols:
            raise ValueError("集中缺失模式必须提供 key_cols（8 个关键连续特征）。")
        unknown = [c for c in key_cols if c not in X.columns]
        if unknown:
            raise ValueError(f"key_cols 中存在不在特征矩阵中的列: {unknown}")
        key_notna = X[key_cols].notna().to_numpy()
        candidate_cells = np.argwhere(key_notna)
        # 预算分母 = 全部 15 个特征的可观测单元总数（与 MCAR 模式完全相同的预算）
        n_masked_target = int(round(float(rate) * total_observed))
        if n_masked_target > len(candidate_cells):
            raise MaskError(
                f"集中缺失预算不可实现：目标遮蔽 {n_masked_target} 个单元，"
                f"但 8 个关键特征仅有 {len(candidate_cells)} 个可观测单元。"
                "按实验设计必须报错停止，不得自动减少缺失数量。"
            )

    n_masked_target = min(n_masked_target, len(candidate_cells))  # rate=1.0 时不超上限

    # 以固定种子生成随机排列，取前 N 个 → 不同缺失率间掩码嵌套
    rng = np.random.default_rng(random_state)
    perm = rng.permutation(len(candidate_cells))
    chosen = candidate_cells[perm[:n_masked_target]]

    # 纯 numpy 按位置写掩码：argwhere 返回的位置索引与 X 的行序/列序一致；
    # 不使用 .loc 标签赋值（pandas 在重复标签下会做叉积扩展，语义易错）。
    mask_np = np.zeros(X.shape, dtype=bool)
    if len(chosen):
        mask_np[chosen[:, 0], chosen[:, 1]] = True
    mask = pd.DataFrame(mask_np, index=X.index, columns=X.columns)

    per_col_stats: dict[str, dict[str, Any]] = {}
    for col in X.columns:
        n_obs_col = int(X[col].notna().sum())
        n_mask_col = int(mask[col].sum())
        per_col_stats[col] = {
            "n_observable": n_obs_col,
            "n_masked": n_mask_col,
            "added_rate_within_column": (n_mask_col / n_obs_col) if n_obs_col else 0.0,
        }

    stats: dict[str, Any] = {
        "pattern": pattern,
        "random_state": random_state,
        "target_rate": float(rate),
        "n_total_cells": int(X.size),
        "n_observable_before": total_observed,
        "n_masked_target": int(round(float(rate) * total_observed)),
        "n_masked_actual": int(mask.to_numpy().sum()),
        # 协议口径：r_sim 的分母是"原本可观测的特征单元数"，与目标率同分母
        "actual_added_rate": (
            float(mask.to_numpy().sum() / total_observed) if total_observed else 0.0
        ),
        "masking_formula": MASKING_FORMULA,
        "per_column": per_col_stats,
    }
    if pattern == PATTERN_CONCENTRATED:
        key_observed = int(X[key_cols].notna().to_numpy().sum())
        key_masked = int(mask[key_cols].to_numpy().sum())
        stats["key_features_internal"] = {
            "key_cols": list(key_cols),
            "n_observable_key": key_observed,
            "n_masked_key": key_masked,
            "internal_masking_rate_on_key_columns": (key_masked / key_observed) if key_observed else 0.0,
            "note": "集中模式的预算分母是全部特征可观测单元；此值是 8 个关键列内部的实际遮蔽比例。",
        }
    return mask, stats


def apply_missing_mask(X: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    """按掩码遮蔽 X 的副本；不修改原对象，标签列严禁传入。"""
    _check_features_only(X)
    if list(X.columns) != list(mask.columns) or list(X.index) != list(mask.index):
        raise MaskError("X 与 mask 的形状/索引/列不一致。")
    masked = X.copy()
    mask_np = mask.to_numpy()
    values = masked.to_numpy(dtype=float, copy=True)
    values[mask_np] = np.nan
    out = pd.DataFrame(values, index=X.index, columns=X.columns)
    # 未被遮蔽的整数型类别列若全列无缺失，保持 float 即可（下游统一按数值处理）
    return out


def summarize_missingness(X: pd.DataFrame, target_col: str = "TenYearCHD") -> dict[str, Any]:
    """统计 X 当前的总缺失情况（自然 + 新增），插补前记录用。"""
    _check_features_only(X, target_col)
    n_cells = int(X.size)
    n_missing = int(X.isna().to_numpy().sum())
    return {
        "n_total_cells": n_cells,
        "n_missing_cells": n_missing,
        "total_missing_rate": (n_missing / n_cells) if n_cells else 0.0,
    }

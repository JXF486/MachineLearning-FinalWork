"""三种插补方案的名称注册与插补误差评估。

误差评估只针对“人为新增遮蔽且原值可知”的连续特征单元：
- 自然缺失单元没有真值，一律不纳入；
- 未被人为遮蔽的单元不纳入；
- 逐特征给出原始量纲 MAE/RMSE；汇总值使用训练集尺度归一化（标准化空间），
  避免不同量纲的误差直接混合（口径见 docs/experiment_protocol.md）。

术语要求：三种方案称为 中位数/众数插补(median_mode)、KNN 插补(knn)、
迭代多变量插补(iterative, 基于 IterativeImputer 的 MICE 思想实现)。
本实现不构建多个插补数据集，不涉及 Rubin 规则，不称完整 MICE 多重插补。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from b1_framingham.config import VALID_IMPUTERS

__all__ = ["IMPUTER_NAMES", "compute_imputation_errors"]

IMPUTER_NAMES = tuple(VALID_IMPUTERS)


def compute_imputation_errors(
    original_raw: pd.DataFrame,
    imputed_raw: pd.DataFrame,
    original_scaled: np.ndarray,
    imputed_scaled: np.ndarray,
    mask_scaled: np.ndarray,
    continuous_cols: list[str],
) -> dict[str, Any]:
    """计算连续变量在人为遮蔽位置的插补误差。

    参数
    ----
    original_raw: 遮蔽前原始值副本 DataFrame（仅事后评估用，不参与拟合/预测）
    imputed_raw: 还原到原始量纲的插补值 DataFrame（列与 continuous_cols 一致）
    original_scaled: 标准化空间的原始值矩阵 (n_rows, n_cols)（插补前、遮蔽前）
    imputed_scaled: 标准化空间的插补结果矩阵
    mask_scaled: 与连续列对齐的布尔掩码矩阵，True = 人为遮蔽位置
    continuous_cols: 8 个连续特征名（决定列顺序）

    返回
    ----
    {
      "pooled": {"n_cells", "mae", "rmse"},            # 标准化空间汇总
      "by_feature": {col: {"n_cells", "mae", "rmse"}}, # 原始量纲逐特征
      "cells_excluded_note": str
    }
    """
    by_feature: dict[str, dict[str, Any]] = {}
    pooled_abs: list[np.ndarray] = []
    pooled_sq: list[np.ndarray] = []
    n_cells_total = 0

    for j, col in enumerate(continuous_cols):
        sel = mask_scaled[:, j]
        orig_raw = original_raw[col].to_numpy(dtype=float)[sel]
        imp_raw = imputed_raw[col].to_numpy(dtype=float)[sel]
        ok_raw = ~np.isnan(imp_raw)  # 插补后仍为 NaN 的单元不计入误差（上游单独报告）
        n_cells = int(ok_raw.sum())
        if n_cells:
            diff = np.abs(orig_raw[ok_raw] - imp_raw[ok_raw])
            mae = float(diff.mean())
            rmse = float(np.sqrt((diff**2).mean()))
        else:
            mae = float("nan")
            rmse = float("nan")
        by_feature[col] = {"n_cells": n_cells, "mae": mae, "rmse": rmse}

        s_orig = original_scaled[:, j][sel]
        s_imp = imputed_scaled[:, j][sel]
        ok_s = ~np.isnan(s_imp)
        s_orig, s_imp = s_orig[ok_s], s_imp[ok_s]
        if len(s_orig):
            pooled_abs.append(np.abs(s_orig - s_imp))
            pooled_sq.append((s_orig - s_imp) ** 2)
            n_cells_total += int(len(s_orig))

    if n_cells_total:
        abs_all = np.concatenate(pooled_abs)
        sq_all = np.concatenate(pooled_sq)
        pooled = {
            "n_cells": int(n_cells_total),
            "mae": float(abs_all.mean()),
            "rmse": float(np.sqrt(sq_all.mean())),
        }
    else:
        pooled = {"n_cells": 0, "mae": float("nan"), "rmse": float("nan")}

    return {
        "pooled": pooled,
        "by_feature": by_feature,
        "cells_excluded_note": (
            "误差仅统计人为遮蔽且插补成功的连续变量单元；自然缺失无真值不纳入；"
            "未遮蔽单元不纳入；插补后仍为 NaN 的单元由残留 NaN 检查单独报告。"
        ),
    }

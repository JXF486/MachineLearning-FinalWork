"""数据读取、字段核验与数据集审计。

本模块只负责读取与审计，不做任何插补或清洗决策。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# 字段定义与 config/experiment.yaml 保持一致；load 后会与配置交叉校验。
TARGET_COL = "TenYearCHD"

CONTINUOUS_COLS = [
    "age", "cigsPerDay", "totChol", "sysBP",
    "diaBP", "BMI", "heartRate", "glucose",
]

CATEGORICAL_COLS = [
    "male", "education", "currentSmoker", "BPMeds",
    "prevalentStroke", "prevalentHyp", "diabetes",
]

BINARY_COLS = ["male", "currentSmoker", "BPMeds", "prevalentStroke", "prevalentHyp", "diabetes"]
EDUCATION_COL = "education"

FEATURE_COLS = CONTINUOUS_COLS + CATEGORICAL_COLS  # 15 个预测特征，固定顺序
ALL_COLS = FEATURE_COLS + [TARGET_COL]

# 常见教学版本参考值（仅作核验参照，不作为硬性通过标准；实际值以审计为准）。
REFERENCE = {"n_rows": 4240, "n_cols": 16, "positive": 644, "positive_rate": 0.152}

# 非标准缺失符号统一解析为 NaN
NA_VALUES = ["", "NA", "N/A", "na", "n/a", "NULL", "null", "NaN", "nan", "None", "none", "?", "-"]


class DatasetError(ValueError):
    """数据集结构或内容不符合项目要求。"""


def load_dataset(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """读取 CSV，核验必需列与标签合法性，返回 (X, y)。

    - X: 15 个预测特征的 DataFrame（固定列顺序，原始 index 保留）
    - y: TenYearCHD 的 int Series
    - 不做插补、不删行；若出现纯行索引列 `Unnamed: 0`，核验后删除并记录。
    """
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"数据文件不存在: {csv_path}")

    df = pd.read_csv(csv_path, na_values=NA_VALUES, keep_default_na=True)
    df.columns = [str(c).strip() for c in df.columns]

    # 处理可能的纯行索引列：只有确认其恰为 0..N-1 时才允许删除
    dropped_index_cols: list[str] = []
    for col in [c for c in df.columns if c.startswith("Unnamed:")]:
        vals = df[col]
        if vals.notna().all() and np.array_equal(vals.to_numpy(), np.arange(len(df))):
            dropped_index_cols.append(col)
            df = df.drop(columns=[col])

    missing_cols = [c for c in ALL_COLS if c not in df.columns]
    if missing_cols:
        raise DatasetError(f"数据缺少必需字段: {missing_cols}；实际列: {list(df.columns)}")

    extra_cols = [c for c in df.columns if c not in ALL_COLS]
    if extra_cols:
        raise DatasetError(f"数据包含无法解释的额外字段（不静默丢弃）: {extra_cols}")

    # 类型核验：所有字段必须可解析为数值
    for col in ALL_COLS:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                df[col] = pd.to_numeric(df[col])
            except (TypeError, ValueError) as exc:
                raise DatasetError(f"字段 {col} 无法解析为数值: {exc}") from exc

    # 标签核验：完整且仅含 0/1
    y = df[TARGET_COL]
    if y.isna().any():
        raise DatasetError("标签列 TenYearCHD 存在缺失；本项目不允许对标签插补，停止并报告。")
    if not set(np.unique(y.to_numpy())).issubset({0, 1}):
        raise DatasetError(f"标签列 TenYearCHD 含非法取值: {sorted(set(np.unique(y.to_numpy())))}")
    y = y.astype(int)

    X = df[FEATURE_COLS].copy()

    # 元数据供审计/日志使用
    X.attrs["dropped_index_cols"] = dropped_index_cols
    X.attrs["source_path"] = str(csv_path)
    return X, y


def audit_dataset(X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    """对 (X, y) 生成完整审计字典：字段、缺失、分布、重复行、类型。"""
    if TARGET_COL in X.columns:
        raise DatasetError("audit_dataset 的 X 不应包含标签列。")

    df_full = X.copy()
    df_full[TARGET_COL] = y

    per_col: dict[str, Any] = {}
    for col in X.columns:
        s = X[col]
        entry: dict[str, Any] = {
            "dtype": str(s.dtype),
            "missing_count": int(s.isna().sum()),
            "missing_rate": float(s.isna().mean()),
            "n_unique": int(s.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(s) and s.notna().any():
            q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
            entry.update(
                min=float(s.min()),
                max=float(s.max()),
                median=float(med),
                q1=float(q1),
                q3=float(q3),
            )
        per_col[col] = entry

    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    total = pos + neg
    duplicate_rows = int(df_full.duplicated().sum())

    audit: dict[str, Any] = {
        "n_rows": int(len(X)),
        "n_feature_cols": int(X.shape[1]),
        "feature_cols": list(X.columns),
        "target_col": TARGET_COL,
        "per_column": per_col,
        "target": {
            "n_positive": pos,
            "n_negative": neg,
            "positive_rate": float(pos / total) if total else float("nan"),
            "negative_rate": float(neg / total) if total else float("nan"),
            "n_missing": int(y.isna().sum()),
            "n_classes": int(y.nunique()),
        },
        "duplicate_rows": duplicate_rows,
        "total_feature_cells": int(X.size),
        "total_missing_cells": int(X.isna().sum().sum()),
        "natural_missing_rate_overall": float(X.isna().sum().sum() / X.size) if X.size else float("nan"),
        "continuous_cols": CONTINUOUS_COLS,
        "categorical_cols": CATEGORICAL_COLS,
    }
    return audit


def reference_check(audit: dict[str, Any]) -> dict[str, Any]:
    """与常见教学版本参考值对比（信息性核对，不作为通过/失败标准）。"""
    t = audit["target"]
    checks = {
        "rows_match_reference": audit["n_rows"] == REFERENCE["n_rows"],
        "cols_match_reference": audit["n_feature_cols"] == REFERENCE["n_cols"] - 1,
        "positive_count_match_reference": t["n_positive"] == REFERENCE["positive"],
        "positive_rate_close_to_reference": abs(t["positive_rate"] - REFERENCE["positive_rate"]) < 0.02,
    }
    return {
        "reference": REFERENCE,
        "checks": checks,
        "note": "参考值仅用于版本核对；不一致时记录差异并交项目负责人确认，不自动替换数据。",
    }

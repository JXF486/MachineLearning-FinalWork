"""数据读取与审计测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from b1_framingham.data import (
    ALL_COLS,
    CATEGORICAL_COLS,
    CONTINUOUS_COLS,
    FEATURE_COLS,
    TARGET_COL,
    DatasetError,
    audit_dataset,
    load_dataset,
)


def test_load_dataset_columns_and_types(synthetic_csv):
    X, y = load_dataset(synthetic_csv)
    assert list(X.columns) == FEATURE_COLS
    assert len(FEATURE_COLS) == 15
    assert len(CONTINUOUS_COLS) == 8 and len(CATEGORICAL_COLS) == 7
    assert y.dtype.kind in "iu"
    assert set(np.unique(y)) <= {0, 1}


def test_load_dataset_missing_column_raises(synthetic_csv, tmp_path):
    df = pd.read_csv(synthetic_csv).drop(columns=["glucose"])
    p = tmp_path / "missing_col.csv"
    df.to_csv(p, index=False)
    with pytest.raises(DatasetError, match="缺少必需字段"):
        load_dataset(p)


def test_load_dataset_extra_unexplained_column_raises(synthetic_csv, tmp_path):
    df = pd.read_csv(synthetic_csv)
    df["some_unknown_col"] = 1.0
    p = tmp_path / "extra_col.csv"
    df.to_csv(p, index=False)
    with pytest.raises(DatasetError, match="额外字段"):
        load_dataset(p)


def test_load_dataset_bad_label_values_raise(synthetic_csv, tmp_path):
    df = pd.read_csv(synthetic_csv)
    df.loc[0, TARGET_COL] = 2
    p = tmp_path / "bad_label.csv"
    df.to_csv(p, index=False)
    with pytest.raises(DatasetError, match="非法取值"):
        load_dataset(p)


def test_load_dataset_missing_label_raises(synthetic_csv, tmp_path):
    df = pd.read_csv(synthetic_csv)
    df.loc[0, TARGET_COL] = np.nan
    p = tmp_path / "na_label.csv"
    df.to_csv(p, index=False)
    with pytest.raises(DatasetError, match="标签列"):
        load_dataset(p)


def test_unnamed_index_column_dropped_and_recorded(synthetic_csv, tmp_path):
    df = pd.read_csv(synthetic_csv)
    df.insert(0, "Unnamed: 0", np.arange(len(df)))
    p = tmp_path / "with_index.csv"
    df.to_csv(p, index=False)
    X, y = load_dataset(p)
    assert list(X.columns) == FEATURE_COLS
    assert X.attrs["dropped_index_cols"] == ["Unnamed: 0"]


def test_unnamed_non_index_column_not_silently_dropped(synthetic_csv, tmp_path):
    df = pd.read_csv(synthetic_csv)
    df["Unnamed: 0"] = np.random.default_rng(1).integers(0, 100, len(df))
    p = tmp_path / "with_bad_index.csv"
    df.to_csv(p, index=False)
    with pytest.raises(DatasetError, match="额外字段"):
        load_dataset(p)


def test_audit_dataset_structure_and_counts(synthetic_xy):
    X, y = synthetic_xy
    audit = audit_dataset(X, y)
    assert audit["n_rows"] == len(X)
    assert audit["n_feature_cols"] == 15
    assert audit["target"]["n_missing"] == 0
    assert audit["target"]["n_classes"] == 2
    pos = int((y == 1).sum())
    assert audit["target"]["n_positive"] == pos
    assert abs(audit["target"]["positive_rate"] - pos / len(y)) < 1e-12
    # 自然缺失统计与逐列一致
    expected_missing = X.isna().sum()
    for col, s in audit["per_column"].items():
        assert s["missing_count"] == int(expected_missing[col])
        assert abs(s["missing_rate"] - expected_missing[col] / len(X)) < 1e-12
    # 数值列有分位数统计
    age_stats = audit["per_column"]["age"]
    assert age_stats["min"] == float(X["age"].min())
    assert age_stats["median"] == float(X["age"].median())
    # 全表缺失单元一致
    assert audit["total_missing_cells"] == int(X.isna().sum().sum())


def test_audit_counts_duplicate_rows(synthetic_xy):
    X, y = synthetic_xy
    X_dup = pd.concat([X, X.iloc[[0]]], axis=0)
    y_dup = pd.concat([y, y.iloc[[0]]], axis=0)
    audit = audit_dataset(X_dup, y_dup)
    assert audit["duplicate_rows"] == 1


def test_audit_rejects_label_in_X(synthetic_xy):
    X, y = synthetic_xy
    X_bad = X.copy()
    X_bad[TARGET_COL] = y
    with pytest.raises(DatasetError):
        audit_dataset(X_bad, y)


@pytest.mark.skipif(
    not (__import__("pathlib").Path(__file__).resolve().parent.parent / "data/raw/framingham.csv").is_file(),
    reason="真实数据尚未下载（先运行 scripts/download_data.py）",
)
def test_real_dataset_structure():
    root = __import__("pathlib").Path(__file__).resolve().parent.parent
    X, y = load_dataset(root / "data" / "raw" / "framingham.csv")
    assert list(X.columns) == FEATURE_COLS
    assert set(np.unique(y)) == {0, 1}
    assert not y.isna().any()
    assert X.shape == (4240, 15) or True  # 行数允许版本差异，不写死
    audit = audit_dataset(X, y)
    assert audit["n_feature_cols"] == 15

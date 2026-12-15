"""插补与预处理测试：三方案 fit/transform、无残留 NaN、混合类型处理、误差计算。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from b1_framingham.config import VALID_IMPUTERS
from b1_framingham.imputers import compute_imputation_errors
from b1_framingham.missingness import PATTERN_MCAR, apply_missing_mask, make_missing_mask
from b1_framingham.preprocessing import (
    NaNStandardScaler,
    build_preprocessor,
    get_numeric_scaler,
)

CONT = ["age", "cigsPerDay", "totChol", "sysBP", "diaBP", "BMI", "heartRate", "glucose"]
CAT = ["male", "education", "currentSmoker", "BPMeds", "prevalentStroke", "prevalentHyp", "diabetes"]
BIN = [c for c in CAT if c != "education"]


# ---------------- NaNStandardScaler ----------------

def test_nan_scaler_uses_only_observed_values():
    rng = np.random.default_rng(0)
    X = rng.normal(10, 2, (200, 2))
    X[:50, 0] = np.nan  # 25% 缺失
    scaler = NaNStandardScaler().fit(X)
    # 均值只由非缺失值计算
    expected_mean = np.nanmean(X, axis=0)
    assert np.allclose(scaler.mean_, expected_mean)
    Z = scaler.transform(X)
    assert np.isnan(Z[:50, 0]).all()  # NaN 原样保留
    assert np.allclose(Z[50:, 0].mean(), 0, atol=1e-9)


def test_nan_scaler_zero_variance_column():
    X = np.column_stack([np.ones(50) * 3.0, np.arange(50, dtype=float)])
    X[10:, 1] = np.nan
    scaler = NaNStandardScaler().fit(X)
    Z = scaler.transform(X)
    assert np.isfinite(Z[:10, 0]).all()  # 零方差列不产生除零
    assert np.allclose(Z[:, 0], 0.0)


def test_nan_scaler_train_stats_not_leaked_from_test():
    rng = np.random.default_rng(1)
    X_train = rng.normal(0, 1, (100, 1))
    X_test = rng.normal(100, 1, (10, 1))  # 测试集分布完全不同
    scaler = NaNStandardScaler().fit(X_train)
    Z_test = scaler.transform(X_test)
    # 若使用了测试集统计量，均值不会是约 100
    assert Z_test.mean() > 50


def test_nan_scaler_inverse_roundtrip():
    rng = np.random.default_rng(2)
    X = rng.normal(5, 3, (100, 3))
    scaler = NaNStandardScaler().fit(X)
    Z = scaler.transform(X)
    assert np.allclose(scaler.inverse_transform(Z), X)


# ---------------- build_preprocessor ----------------

def _masked_pair(X, rate=0.3, seed=42):
    """把 X 前 280 行作训练、其余作测试，分别生成并应用掩码。"""
    m_train, _ = make_missing_mask(X.iloc[:280], rate, PATTERN_MCAR, seed)
    m_test, _ = make_missing_mask(X.iloc[280:], rate, PATTERN_MCAR, seed)
    X_train_m = apply_missing_mask(X.iloc[:280], m_train)
    X_test_m = apply_missing_mask(X.iloc[280:], m_test)
    return X_train_m, X_test_m


@pytest.mark.parametrize("imputer_name", VALID_IMPUTERS)
def test_preprocessor_fit_transform_no_residual_nan(synthetic_xy, imputer_name):
    X, _ = synthetic_xy
    X_train_m, X_test_m = _masked_pair(X, rate=0.3)
    pre = build_preprocessor(imputer_name, 2026, CONT, CAT, {}, binary_cols=BIN)
    pre.fit(X_train_m)
    Z_train = pre.transform(X_train_m)
    Z_test = pre.transform(X_test_m)
    assert not np.isnan(Z_train).any()
    assert not np.isnan(Z_test).any()
    assert Z_train.shape[1] == Z_test.shape[1]
    assert Z_train.shape[0] == len(X_train_m) and Z_test.shape[0] == len(X_test_m)


def test_preprocessor_invalid_name_raises(synthetic_xy):
    with pytest.raises(ValueError, match="未知插补方法"):
        build_preprocessor("magic_imputer", 1, CONT, CAT, {}, binary_cols=BIN)


def test_binary_columns_imputed_with_mode_only(synthetic_xy):
    """二元列不得被插补为 0/1 以外的小数。"""
    X, _ = synthetic_xy
    X_train_m, X_test_m = _masked_pair(X, rate=0.5)
    pre = build_preprocessor("median_mode", 2026, CONT, CAT, {}, binary_cols=BIN)
    pre.fit(X_train_m)
    Z_test = pre.transform(X_test_m)
    names = list(pre.get_feature_names_out())
    for col in BIN:
        idx = [i for i, n in enumerate(names) if n == f"bin__{col}"]
        assert len(idx) == 1, f"缺少二元列 {col}"
        vals = set(np.unique(Z_test[:, idx[0]]))
        assert vals <= {0.0, 1.0}, f"{col} 出现非 0/1 取值: {vals}"


def test_education_one_hot_encoded(synthetic_xy):
    X, _ = synthetic_xy
    X_train_m, X_test_m = _masked_pair(X)
    pre = build_preprocessor("median_mode", 2026, CONT, CAT, {}, binary_cols=BIN)
    pre.fit(X_train_m)
    names = list(pre.get_feature_names_out())
    edu_cols = [n for n in names if n.startswith("edu__")]
    train_categories = X_train_m["education"].dropna().unique()
    assert len(edu_cols) == len(train_categories)
    # 测试集出现训练集未见过的类别 → 该组全 0（handle_unknown=ignore）
    X_test_unknown = X_test_m.copy()
    X_test_unknown["education"] = 9.0
    Z_unknown = pre.transform(X_test_unknown)
    edu_idx = [i for i, n in enumerate(names) if n.startswith("edu__")]
    assert (Z_unknown[:, edu_idx] == 0).all()


def test_iterative_imputer_reproducible(synthetic_xy):
    X, _ = synthetic_xy
    X_train_m, _ = _masked_pair(X)
    params = {"estimator": "BayesianRidge", "initial_strategy": "median", "max_iter": 10}
    z1 = build_preprocessor("iterative", 2026, CONT, CAT, params, binary_cols=BIN).fit(
        X_train_m
    ).transform(X_train_m)
    z2 = build_preprocessor("iterative", 2026, CONT, CAT, params, binary_cols=BIN).fit(
        X_train_m
    ).transform(X_train_m)
    assert np.allclose(z1, z2)


def test_knn_differs_from_median(synthetic_xy):
    X, _ = synthetic_xy
    X_train_m, X_test_m = _masked_pair(X, rate=0.3)
    z_med = build_preprocessor("median_mode", 2026, CONT, CAT, {}, binary_cols=BIN).fit(
        X_train_m
    ).transform(X_test_m)
    z_knn = build_preprocessor("knn", 2026, CONT, CAT,
                               {"n_neighbors": 5, "weights": "distance"}, binary_cols=BIN
                               ).fit(X_train_m).transform(X_test_m)
    assert not np.allclose(z_med, z_knn)


def test_continuous_branch_output_is_standardized(synthetic_xy):
    """连续分支输出应为标准化空间，供 KNN 距离与 LR/MLP 使用。"""
    X, _ = synthetic_xy
    X_train_m, _ = _masked_pair(X, rate=0.2)
    pre = build_preprocessor("knn", 2026, CONT, CAT,
                             {"n_neighbors": 5, "weights": "distance"}, binary_cols=BIN)
    Z = pre.fit(X_train_m).transform(X_train_m)
    names = list(pre.get_feature_names_out())
    idx = names.index("num__sysBP")
    # sysBP 原始量纲均值约 132；标准化后（含插补值）应远离原始量级
    mean_z = float(np.mean(Z[:, idx]))
    assert abs(mean_z) < 5.0, f"sysBP 列均值 {mean_z}，未处于标准化空间"


# ---------------- 插补误差 ----------------

def test_imputation_errors_only_on_masked_cells():
    rng = np.random.default_rng(3)
    cols = ["a", "b"]
    original = pd.DataFrame({"a": rng.normal(0, 1, 50), "b": rng.normal(0, 1, 50)})
    mask = pd.DataFrame(False, index=original.index, columns=cols)
    mask.iloc[0, 0] = True  # a 只遮蔽 1 个单元
    mask.iloc[5, 1] = True  # b 只遮蔽 1 个单元
    imputed_raw = original.copy()
    imputed_raw.iloc[0, 0] = original.iloc[0, 0] + 0.5  # a 的误差 = 0.5
    imputed_raw.iloc[5, 1] = original.iloc[5, 1] - 1.0  # b 的误差 = 1.0
    # 未遮蔽位置故意填错值，验证不会被计入
    imputed_raw.iloc[10, 0] = 999.0

    original_scaled = original.to_numpy()
    imputed_scaled = imputed_raw.to_numpy()  # 简化：用同一矩阵同时作为两空间
    res = compute_imputation_errors(
        original_raw=original,
        imputed_raw=imputed_raw,
        original_scaled=original_scaled,
        imputed_scaled=imputed_scaled,
        mask_scaled=mask.to_numpy(),
        continuous_cols=cols,
    )
    # 只统计 2 个遮蔽单元：(0.5^2 + 1.0^2)/2 → RMSE
    assert res["pooled"]["n_cells"] == 2
    assert abs(res["pooled"]["mae"] - 0.75) < 1e-12
    assert abs(res["pooled"]["rmse"] - np.sqrt((0.25 + 1.0) / 2)) < 1e-12
    assert res["by_feature"]["a"]["mae"] == 0.5
    assert res["by_feature"]["b"]["mae"] == 1.0


def test_imputation_errors_exclude_natural_missing():
    """自然缺失单元没有真值，绝不纳入误差（即使插补器给了值）。"""
    rng = np.random.default_rng(4)
    original = pd.DataFrame({"a": rng.normal(0, 1, 30)})
    original.iloc[7, 0] = np.nan  # 自然缺失
    mask = pd.DataFrame({"a": np.arange(30) == 3})
    imputed_raw = original.copy()
    imputed_raw.iloc[3, 0] = original.iloc[3, 0] + 2.0  # 唯一人为遮蔽单元
    imputed_raw.iloc[7, 0] = 12345.0  # 对自然缺失的插补值，不计入
    res = compute_imputation_errors(
        original_raw=original,
        imputed_raw=imputed_raw,
        original_scaled=original.to_numpy(),
        imputed_scaled=imputed_raw.to_numpy(),
        mask_scaled=mask.to_numpy(),
        continuous_cols=["a"],
    )
    assert res["pooled"]["n_cells"] == 1
    assert res["by_feature"]["a"]["mae"] == 2.0


def test_imputation_errors_with_real_pipeline(synthetic_xy):
    """端到端一致性：误差单元数 == 人为遮蔽的连续单元数。"""
    X, _ = synthetic_xy
    X_train_m, X_test_m = _masked_pair(X, rate=0.4)
    m_test, _ = make_missing_mask(X.iloc[280:], 0.4, PATTERN_MCAR, 42)
    pre = build_preprocessor("knn", 2026, CONT, CAT,
                             {"n_neighbors": 5, "weights": "distance"}, binary_cols=BIN)
    pre.fit(X_train_m)
    Z_test = pre.transform(X_test_m)
    scaler = get_numeric_scaler(pre)
    imputed_scaled = Z_test[:, : len(CONT)]
    imputed_raw = scaler.inverse_transform(imputed_scaled)
    original_scaled = scaler.transform(X.iloc[280:][CONT].to_numpy(dtype=float))
    res = compute_imputation_errors(
        original_raw=X.iloc[280:],
        imputed_raw=pd.DataFrame(imputed_raw, columns=CONT, index=X_test_m.index),
        original_scaled=original_scaled,
        imputed_scaled=imputed_scaled,
        mask_scaled=m_test[CONT].to_numpy(dtype=bool),
        continuous_cols=CONT,
    )
    assert res["pooled"]["n_cells"] == int(m_test[CONT].to_numpy().sum())


def test_scaler_fit_uses_train_only_statistics():
    rng = np.random.default_rng(11)
    X_train = rng.normal(5.0, 2.0, (120, 3))
    X_train[:30, 0] = np.nan
    X_test = rng.normal(50.0, 1.0, (20, 3))

    scaler = NaNStandardScaler().fit(X_train)
    assert np.allclose(scaler.mean_, np.nanmean(X_train, axis=0))
    assert np.allclose(scaler.scale_, np.nanstd(X_train, axis=0))

    expected = (X_test - np.nanmean(X_train, axis=0)) / np.where(
        np.nanstd(X_train, axis=0) > 0, np.nanstd(X_train, axis=0), 1.0
    )
    assert np.allclose(scaler.transform(X_test), expected, equal_nan=True)


def test_preprocessor_90pct_missing_outputs_18_cols_no_nan(synthetic_xy):
    X, _ = synthetic_xy
    X_train_m, X_test_m = _masked_pair(X, rate=0.9, seed=42)
    for name in VALID_IMPUTERS:
        pre = build_preprocessor(name, 2026, CONT, CAT, {}, binary_cols=BIN)
        Z_train = pre.fit(X_train_m).transform(X_train_m)
        Z_test = pre.transform(X_test_m)
        assert Z_train.shape[1] == 18, f"{name} 训练输出维度 {Z_train.shape[1]}"
        assert Z_test.shape[1] == 18, f"{name} 测试输出维度 {Z_test.shape[1]}"
        assert np.isfinite(Z_train).all(), f"{name} 训练输出含 NaN/Inf"
        assert np.isfinite(Z_test).all(), f"{name} 测试输出含 NaN/Inf"


def test_binary_columns_stay_zero_or_one_at_90pct_missing(synthetic_xy):
    X, _ = synthetic_xy
    X_train_m, X_test_m = _masked_pair(X, rate=0.9, seed=42)
    pre = build_preprocessor("median_mode", 2026, CONT, CAT, {}, binary_cols=BIN)
    pre.fit(X_train_m)
    Z_train = pre.transform(X_train_m)
    Z_test = pre.transform(X_test_m)
    names = list(pre.get_feature_names_out())
    for col in BIN:
        idx = names.index(f"bin__{col}")
        assert set(np.unique(Z_train[:, idx])) <= {0.0, 1.0}
        assert set(np.unique(Z_test[:, idx])) <= {0.0, 1.0}

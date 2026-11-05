"""缺失掩码模块测试：精确计数、可复现、标签排除、预算公平、嵌套性。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from b1_framingham.data import TARGET_COL
from b1_framingham.missingness import (  # noqa: E402
    PATTERN_CONCENTRATED,
    PATTERN_MCAR,
    MaskError,
    apply_missing_mask,
    make_missing_mask,
    summarize_missingness,
)

KEY_COLS = ["age", "cigsPerDay", "totChol", "sysBP", "diaBP", "BMI", "heartRate", "glucose"]


def test_rate_zero_adds_no_missing_and_keeps_natural(synthetic_xy):
    X, _ = synthetic_xy
    mask, stats = make_missing_mask(X, 0.0, PATTERN_MCAR, 42)
    assert int(mask.to_numpy().sum()) == 0
    assert stats["n_masked_actual"] == 0
    assert stats["actual_added_rate"] == 0.0
    # 自然缺失原样保留（掩码不涉及任何 NaN 单元）
    assert bool((X.isna().to_numpy() & mask.to_numpy()).sum() == 0)


@pytest.mark.parametrize("rate", [0.1, 0.5, 0.9])
def test_exact_masked_count_matches_formula(synthetic_xy, rate):
    X, _ = synthetic_xy
    mask, stats = make_missing_mask(X, rate, PATTERN_MCAR, 42)
    expected = int(round(rate * int(X.notna().to_numpy().sum())))
    assert stats["n_masked_actual"] == expected
    assert int(mask.to_numpy().sum()) == expected
    assert stats["n_masked_target"] == expected


def test_mask_reproducible_with_same_seed(synthetic_xy):
    X, _ = synthetic_xy
    m1, s1 = make_missing_mask(X, 0.4, PATTERN_MCAR, 42)
    m2, s2 = make_missing_mask(X, 0.4, PATTERN_MCAR, 42)
    assert m1.equals(m2)
    assert s1["n_masked_actual"] == s2["n_masked_actual"]


def test_mask_differs_across_seeds(synthetic_xy):
    X, _ = synthetic_xy
    m1, _ = make_missing_mask(X, 0.4, PATTERN_MCAR, 42)
    m2, _ = make_missing_mask(X, 0.4, PATTERN_MCAR, 123)
    assert not m1.equals(m2)


def test_label_column_rejected(synthetic_xy):
    X, y = synthetic_xy
    X_bad = X.copy()
    X_bad[TARGET_COL] = y
    with pytest.raises(MaskError, match="标签"):
        make_missing_mask(X_bad, 0.2, PATTERN_MCAR, 42)
    with pytest.raises(MaskError, match="标签"):
        apply_missing_mask(X_bad, pd.DataFrame(False, index=X_bad.index, columns=X_bad.columns))


def test_only_observable_cells_masked(synthetic_xy):
    X, _ = synthetic_xy
    # 注意：集中模式预算分母是全部特征可观测单元，合成数据中 8 关键列占比≈53%，
    # 故 rate 取 0.5（真实实验最高档），0.6 会按设计触发"预算不可实现"错误。
    for pattern in (PATTERN_MCAR, PATTERN_CONCENTRATED):
        mask, _ = make_missing_mask(X, 0.5, pattern, 42, key_cols=KEY_COLS)
        masked_on_missing = bool((X.isna().to_numpy() & mask.to_numpy()).sum())
        assert masked_on_missing == 0


def test_masks_nested_for_increasing_rates(synthetic_xy):
    X, _ = synthetic_xy
    m50, _ = make_missing_mask(X, 0.5, PATTERN_MCAR, 42)
    m70, _ = make_missing_mask(X, 0.7, PATTERN_MCAR, 42)
    # 0.7 的掩码应包含 0.5 的全部位置（嵌套）
    assert bool((m50.to_numpy() & ~m70.to_numpy()).sum() == 0)


def test_apply_mask_value_and_original_untouched(synthetic_xy):
    X, _ = synthetic_xy
    mask, _ = make_missing_mask(X, 0.3, PATTERN_MCAR, 42)
    X_orig = X.copy()
    X_masked = apply_missing_mask(X, mask)
    # 原始对象不被修改
    assert X.equals(X_orig)
    # 掩码位置变 NaN
    assert bool(np.isnan(X_masked.to_numpy()[mask.to_numpy()]).all())
    # 非掩码且原本非缺失的位置保持原值（NaN==NaN 恒为 False，需排除自然缺失单元）
    keep = (~mask.to_numpy()) & (~X.isna().to_numpy())
    assert bool((X_masked.to_numpy()[keep] == X.to_numpy(dtype=float)[keep]).all())


def test_concentrated_only_touches_key_columns(synthetic_xy):
    X, _ = synthetic_xy
    mask, stats = make_missing_mask(X, 0.4, PATTERN_CONCENTRATED, 42, key_cols=KEY_COLS)
    non_key = [c for c in X.columns if c not in KEY_COLS]
    assert int(mask[non_key].to_numpy().sum()) == 0
    assert "key_features_internal" in stats
    internal = stats["key_features_internal"]
    assert internal["n_masked_key"] == int(mask[KEY_COLS].to_numpy().sum())
    assert internal["n_observable_key"] == int(X[KEY_COLS].notna().to_numpy().sum())
    assert abs(internal["internal_masking_rate_on_key_columns"]
               - internal["n_masked_key"] / internal["n_observable_key"]) < 1e-12


def test_both_patterns_share_same_budget(synthetic_xy):
    """两种模式的新增遮蔽单元总数必须相同（预算按全部特征可观测单元计）。"""
    X, _ = synthetic_xy
    m_mcar, s_mcar = make_missing_mask(X, 0.4, PATTERN_MCAR, 42)
    m_conc, s_conc = make_missing_mask(X, 0.4, PATTERN_CONCENTRATED, 42, key_cols=KEY_COLS)
    assert s_mcar["n_masked_actual"] == s_conc["n_masked_actual"] == s_conc["n_masked_target"]


def test_concentrated_budget_infeasible_raises(synthetic_xy):
    """预算超过 8 个关键特征可观测单元时必须报错，不得自动缩减。"""
    X, _ = synthetic_xy
    with pytest.raises(MaskError, match="预算不可实现"):
        make_missing_mask(X, 0.99, PATTERN_CONCENTRATED, 42, key_cols=KEY_COLS)


def test_per_column_stats_consistent(synthetic_xy):
    X, _ = synthetic_xy
    mask, stats = make_missing_mask(X, 0.35, PATTERN_MCAR, 42)
    total = sum(v["n_masked"] for v in stats["per_column"].values())
    assert total == stats["n_masked_actual"]
    for col, v in stats["per_column"].items():
        assert v["n_masked"] == int(mask[col].sum())
        assert v["n_observable"] == int(X[col].notna().sum())


def test_invalid_rate_and_pattern_rejected(synthetic_xy):
    X, _ = synthetic_xy
    with pytest.raises(ValueError):
        make_missing_mask(X, 1.5, PATTERN_MCAR, 42)
    with pytest.raises(ValueError):
        make_missing_mask(X, -0.1, PATTERN_MCAR, 42)
    with pytest.raises(ValueError, match="未知缺失模式"):
        make_missing_mask(X, 0.2, "fancy_pattern", 42)


def test_summarize_missingness(synthetic_xy):
    X, _ = synthetic_xy
    s0 = summarize_missingness(X)
    assert s0["n_missing_cells"] == int(X.isna().sum().sum())
    mask, _ = make_missing_mask(X, 0.2, PATTERN_MCAR, 42)
    s1 = summarize_missingness(apply_missing_mask(X, mask))
    assert s1["n_missing_cells"] == s0["n_missing_cells"] + int(mask.to_numpy().sum())

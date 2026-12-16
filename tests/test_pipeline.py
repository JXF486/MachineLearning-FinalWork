"""端到端流水线与指标测试（合成数据，覆盖指南 11.1 的集成类要求）。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from b1_framingham import data as data_mod
from b1_framingham.experiment import build_summary_tables
from b1_framingham.imputers import compute_imputation_errors
from b1_framingham.metrics import detect_degradation_boundary, evaluate_classifier
from b1_framingham.missingness import (
    PATTERN_MCAR,
    apply_missing_mask,
    make_missing_mask,
    summarize_missingness,
)
from b1_framingham.models import build_model
from b1_framingham.preprocessing import build_preprocessor, get_numeric_scaler
from b1_framingham.split import make_train_test_split

CONT = list(data_mod.CONTINUOUS_COLS)
CAT = list(data_mod.CATEGORICAL_COLS)


def test_end_to_end_minimal_flow(synthetic_xy):
    """读取 → 分层划分 → 掩码 → 插补 → 标准化 → 训练 → 指标。"""
    X, y = synthetic_xy
    split = make_train_test_split(X, y, test_size=0.2, random_state=2026)
    X_train, X_test, y_train, y_test = (
        split["X_train"], split["X_test"], split["y_train"], split["y_test"]
    )
    assert len(set(X_train.index) & set(X_test.index)) == 0

    mask, stats = make_missing_mask(X_train, 0.3, PATTERN_MCAR, 42)
    X_train_m = apply_missing_mask(X_train, mask)

    pre = build_preprocessor("knn", 2026, CONT, CAT,
                             {"n_neighbors": 5, "weights": "distance"},
                             binary_cols=[c for c in CAT if c != "education"])
    Z_train = pre.fit(X_train_m).transform(X_train_m)
    Z_test = pre.transform(X_test)
    assert not np.isnan(Z_train).any() and not np.isnan(Z_test).any()

    model = build_model("logistic_regression", 2026, {"max_iter": 2000, "solver": "lbfgs"})
    model.fit(Z_train, y_train)
    proba = model.predict_proba(Z_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    ev = evaluate_classifier(y_test, pred, proba)
    m = ev["metrics"]
    assert 0.0 <= m["roc_auc"] <= 1.0
    assert 0.0 <= m["accuracy"] <= 1.0
    assert 0.0 <= m["balanced_accuracy"] <= 1.0
    assert all(np.isfinite(v) for v in m.values())


def test_mask_does_not_touch_label(synthetic_xy):
    X, y = synthetic_xy
    y_before = y.copy()
    mask, _ = make_missing_mask(X, 0.5, PATTERN_MCAR, 42)
    _ = apply_missing_mask(X, mask)
    assert y.equals(y_before)
    # 掩码形状与 X 一致，不含标签列
    assert list(mask.columns) == list(X.columns)
    assert "TenYearCHD" not in mask.columns


def test_total_missing_rate_tracking(synthetic_xy):
    X, _ = synthetic_xy
    mask, stats = make_missing_mask(X, 0.25, PATTERN_MCAR, 42)
    X_m = apply_missing_mask(X, mask)
    s_before = summarize_missingness(X)
    s_after = summarize_missingness(X_m)
    assert s_after["n_missing_cells"] == s_before["n_missing_cells"] + stats["n_masked_actual"]
    assert abs(s_after["total_missing_rate"]
               - (s_before["n_missing_cells"] + stats["n_masked_actual"]) / X.size) < 1e-12


def test_evaluate_classifier_single_class_records_nan():
    y_true = np.zeros(50, dtype=int)
    proba = np.linspace(0, 1, 50)
    pred = (proba >= 0.5).astype(int)
    ev = evaluate_classifier(y_true, pred, proba)
    assert np.isnan(ev["metrics"]["roc_auc"])
    assert np.isnan(ev["metrics"]["average_precision"])
    assert any("只有一个类别" in w for w in ev["warnings"])
    # 其他阈值型指标仍可计算
    assert np.isfinite(ev["metrics"]["accuracy"])


def test_evaluate_classifier_values_match_sklearn():
    from sklearn.metrics import accuracy_score, roc_auc_score

    rng = np.random.default_rng(5)
    y_true = rng.integers(0, 2, 300)
    proba = np.clip(rng.normal(0.3 + 0.4 * y_true, 0.2), 0, 1)
    pred = (proba >= 0.5).astype(int)
    ev = evaluate_classifier(y_true, pred, proba)
    assert ev["metrics"]["roc_auc"] == pytest.approx(roc_auc_score(y_true, proba))
    assert ev["metrics"]["accuracy"] == pytest.approx(accuracy_score(y_true, pred))


def _curve(rates, aucs):
    return pd.DataFrame(
        {"target_simulated_missing_rate": rates, "roc_auc_mean": aucs}
    )


def test_degradation_boundary_detects_cliff():
    # 0.4→0.5 下降 0.06，且 0.5→0.6 仅反弹 0.01 → 候选断崖
    curve = _curve([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                   [0.75, 0.74, 0.73, 0.72, 0.71, 0.65, 0.66])
    det = detect_degradation_boundary(curve)
    assert det["baseline_auc"] == pytest.approx(0.75)
    assert det["degradation_start_rate"] == 0.5  # 0.75-0.69? 0.75-0.65=0.10>=0.05 且 0.4 处 0.04<0.05
    assert len(det["cliff_candidates"]) == 1
    c = det["cliff_candidates"][0]
    assert c["rate_from"] == 0.4 and c["rate_to"] == 0.5
    assert c["drop"] == pytest.approx(0.06)
    assert c["next_rebound"] == pytest.approx(0.01)


def test_degradation_boundary_smooth_curve_no_cliff():
    curve = _curve([0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
                   [0.75, 0.745, 0.74, 0.735, 0.73, 0.725])
    det = detect_degradation_boundary(curve)
    assert det["baseline_auc"] == pytest.approx(0.75)
    assert det["degradation_start_rate"] is None
    assert det["cliff_candidates"] == []


def test_degradation_boundary_rebound_rejects_cliff():
    """下降 0.06 但下一梯度大幅反弹（>0.02）→ 不算候选断崖。"""
    curve = _curve([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                   [0.75, 0.74, 0.735, 0.73, 0.72, 0.66, 0.74])
    det = detect_degradation_boundary(curve)
    assert det["cliff_candidates"] == []


def test_degradation_boundary_requires_baseline_drop():
    """0 点缺失时使用最小缺失率作为基准并在备注说明。"""
    curve = _curve([0.1, 0.2], [0.70, 0.60])
    det = detect_degradation_boundary(curve)
    assert "0.1" in det["baseline_note"]
    assert det["degradation_start_rate"] == 0.2


def test_imputation_error_end_to_end_alignment(synthetic_xy):
    """误差单元数与人为遮蔽的连续单元数一致；自然缺失不纳入。"""
    X, _ = synthetic_xy
    # 用与标签无关的代理变量构造 y（本测试只关注误差单元对齐，不做建模质量断言）
    proxy_y = (X["age"] > X["age"].median()).astype(int)
    split = make_train_test_split(X, proxy_y, test_size=0.2, random_state=2026)
    X_train, X_test = split["X_train"], split["X_test"]
    m_train, _ = make_missing_mask(X_train, 0.3, PATTERN_MCAR, 42)
    m_test, _ = make_missing_mask(X_test, 0.3, PATTERN_MCAR, 42)
    X_train_m, X_test_m = apply_missing_mask(X_train, m_train), apply_missing_mask(X_test, m_test)

    pre = build_preprocessor("median_mode", 2026, CONT, CAT, {},
                             binary_cols=[c for c in CAT if c != "education"])
    pre.fit(X_train_m)
    Z_test = pre.transform(X_test_m)
    scaler = get_numeric_scaler(pre)
    imputed_scaled = Z_test[:, : len(CONT)]
    imputed_raw = pd.DataFrame(
        scaler.inverse_transform(imputed_scaled), columns=CONT, index=X_test.index
    )
    original_scaled = scaler.transform(X_test[CONT].to_numpy(dtype=float))
    res = compute_imputation_errors(
        original_raw=X_test,
        imputed_raw=imputed_raw,
        original_scaled=original_scaled,
        imputed_scaled=imputed_scaled,
        mask_scaled=m_test[CONT].to_numpy(dtype=bool),
        continuous_cols=CONT,
    )
    assert res["pooled"]["n_cells"] == int(m_test[CONT].to_numpy().sum())
    # median 插补的还原值应等于训练集（插补后分布的）中位数附近，而不是测试集真值
    assert res["pooled"]["n_cells"] > 0


def test_summary_excludes_reused_baseline_rows(tmp_path):
    """0% 基线的复用副本不计入 n_runs，也不参与 4/5 方向校验。"""
    rows = []

    def add(rate, seed, auc, reused=False):
        rows.append(
            {
                "experiment_type": "main",
                "status": "success",
                "missing_pattern": PATTERN_MCAR,
                "imputer": "median_mode",
                "model": "logistic_regression",
                "target_simulated_missing_rate": rate,
                "mask_seed": seed,
                "roc_auc": auc,
                "accuracy": 0.8,
                "balanced_accuracy": 0.5,
                "recall": 0.1,
                "f1": 0.1,
                "average_precision": 0.3,
                "is_reused_baseline": reused,
            }
        )

    add(0.0, 42, 0.70)
    for seed in (43, 44, 45, 46):
        add(0.0, seed, 0.70, reused=True)
    for seed in (42, 43, 44, 45, 46):
        add(0.1, seed, 0.60)
    for seed in (42, 43, 44, 45, 46):
        add(0.2, seed, 0.60)

    cfg = {
        "_project_root": str(tmp_path),
        "metrics": {"degradation_drop": 0.05, "rebound_tolerance": 0.02},
    }
    paths = build_summary_tables(pd.DataFrame(rows), [], cfg, phases=("main",))

    summary = pd.read_csv(paths["main_summary_by_rate.csv"])
    n_by_rate = summary.set_index("target_simulated_missing_rate")["n_runs"]
    assert n_by_rate.loc[0.0] == 1  # 只有首个种子是独立运行
    assert n_by_rate.loc[0.1] == 5

    bounds = pd.read_csv(paths["main_degradation_boundaries.csv"])
    cliff = bounds["cliff_candidates"].iloc[0]
    assert "0.0->0.1" in cliff
    assert "dir=" not in cliff  # 基线仅 1 条独立运行，无法做 4/5 方向校验

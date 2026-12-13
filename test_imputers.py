from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from b1_framingham import (
    IMPUTER_NAMES,
    NaNStandardScaler,
    assert_zero_nan,
    build_preprocessor,
    compute_imputation_errors,
)

CONT = ["age", "cigsPerDay", "totChol", "sysBP", "diaBP", "BMI", "heartRate", "glucose"]
BINARY = ["male", "currentSmoker", "BPMeds", "prevalentStroke", "prevalentHyp", "diabetes"]
EDU = "education"
N_CONT, N_BIN = len(CONT), len(BINARY)

def make_frame(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {c: rng.normal(50, 10, n) for c in CONT}
    data.update({c: rng.integers(0, 2, n) for c in BINARY})
    data[EDU] = rng.integers(1, 5, n)
    df = pd.DataFrame(data)

    df.loc[0:9, "age"] = np.nan
    df.loc[5:15, "totChol"] = np.nan
    df.loc[2:6, "male"] = np.nan
    df.loc[8:12, EDU] = np.nan
    return df

def fitted_preprocessor(name, df):
    pre = build_preprocessor(name, random_state=42)
    return pre, pre.fit_transform(df.iloc[:160])

@pytest.mark.parametrize("name", IMPUTER_NAMES)
def test_fit_transform_shape_and_zero_nan(name):
    df = make_frame()
    pre, Ztr = fitted_preprocessor(name, df)
    Zte = pre.transform(df.iloc[160:])
    assert Ztr.shape == (160, 18)
    assert Zte.shape == (40, 18)
    assert_zero_nan(Ztr)
    assert_zero_nan(Zte)
    assert not np.isnan(Ztr).any() and not np.isnan(Zte).sum()

def test_all_methods_same_shape():
    df = make_frame()
    shapes = []
    for name in IMPUTER_NAMES:
        pre = build_preprocessor(name, 42)
        shapes.append(pre.fit_transform(df).shape)
    assert len(set(shapes)) == 1
    assert list(shapes[0])[1] == N_CONT + N_BIN + 4

@pytest.mark.parametrize("imputer_name", IMPUTER_NAMES)
def test_binary_columns_stay_binary(imputer_name):
    df = make_frame()
    pre = build_preprocessor(imputer_name, 42)
    Z = pre.fit_transform(df)
    block = Z[:, N_CONT:N_CONT + N_BIN]
    assert np.all(np.isin(np.unique(block), [0.0, 1.0])), "二元列出现非 0/1 小数"

def test_test_set_is_transform_only():
    df = make_frame()
    Xtr, Xte = df.iloc[:120], df.iloc[120:]
    pre = build_preprocessor("knn", 42).fit(Xtr)
    scaler = pre.named_transformers_["continuous"].named_steps["scale"]
    mean_before = scaler.mean_.copy()
    scale_before = scaler.scale_.copy()
    pre.transform(Xte)
    np.testing.assert_allclose(scaler.mean_, mean_before)
    np.testing.assert_allclose(scaler.scale_, scale_before)

def test_nan_scaler_fits_on_nonmissing_only():
    X = np.array([[1.0], [3.0], [np.nan], [5.0]])
    s = NaNStandardScaler().fit(X)
    np.testing.assert_allclose(s.mean_, [3.0])
    assert s.n_nonmissing_[0] == 3
    out = s.transform(np.array([[np.nan], [5.0]]))
    assert np.isnan(out[0, 0])
    assert out[1, 0] == pytest.approx((5.0 - 3.0) / s.scale_[0])

    old_mean = s.mean_.copy()
    s.transform(np.array([[1000.0], [2000.0]]))
    np.testing.assert_array_equal(s.mean_, old_mean)

def test_assert_zero_nan_raises():
    with pytest.raises(ValueError, match="NaN"):
        assert_zero_nan(np.array([[1.0, np.nan], [3.0, 4.0]]))
    assert_zero_nan(np.ones((2, 2)))

def test_invalid_imputer_name():
    with pytest.raises(ValueError):
        build_preprocessor("magic", 42)

def test_all_three_names_supported():
    for name in IMPUTER_NAMES:
        pre = build_preprocessor(name, 42)
        assert pre is not None

def test_compute_imputation_errors_reconciles_mask_count():
    rng = np.random.default_rng(7)
    n = 60
    o_r = rng.normal(size=(n, N_CONT))
    o_s = (o_r - o_r.mean(0)) / o_r.std(0)
    mask = np.zeros((n, N_CONT), dtype=bool)
    mask[0:10, 0] = True
    mask[3:8, 2] = True
    i_r = o_r.copy()
    i_s = o_s.copy()

    i_r[mask] += 0.5
    i_s[mask] += 0.05
    res = compute_imputation_errors(o_r, i_r, o_s, i_s, mask, CONT)
    assert res["summary"]["n"] == 15
    assert res["per_feature"]["age"]["n"] == 10
    assert res["per_feature"]["totChol"]["n"] == 5
    assert res["per_feature"]["glucose"]["n"] == 0
    assert res["summary"]["mae"] == pytest.approx(0.5)
    assert res["summary"]["rmse"] == pytest.approx(0.5)
    assert res["summary"]["mae_scaled"] == pytest.approx(0.05)

def test_mask_with_missing_truth_is_rejected():
    o = np.ones((4, N_CONT))
    o[0, 0] = np.nan
    mask = np.zeros((4, N_CONT), dtype=bool)
    mask[0, 0] = True
    with pytest.raises(ValueError, match="原值已知"):
        compute_imputation_errors(o, o, o, o, mask, CONT)

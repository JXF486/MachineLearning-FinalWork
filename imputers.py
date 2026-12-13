from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Sequence

import numpy as np
from sklearn.compose import ColumnTransformer

from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .preprocessing import NaNStandardScaler

IMPUTER_NAMES = ("median_mode", "knn", "iterative")

DEFAULT_CONTINUOUS_COLS = [
    "age", "cigsPerDay", "totChol", "sysBP", "diaBP", "BMI", "heartRate", "glucose",
]
DEFAULT_BINARY_COLS = [
    "male", "currentSmoker", "BPMeds", "prevalentStroke", "prevalentHyp", "diabetes",
]
DEFAULT_EDUCATION_COL = "education"

def _make_continuous_imputer(
    imputer_name: str,
    random_state: int,
    imputer_params: Optional[Dict[str, Any]] = None,
):
    params = dict(imputer_params or {})
    if imputer_name == "median_mode":

        params.setdefault("strategy", "median")
        return SimpleImputer(**params)
    if imputer_name == "knn":
        params.setdefault("n_neighbors", 5)
        params.setdefault("weights", "distance")
        return KNNImputer(**params)
    if imputer_name == "iterative":
        params.setdefault("estimator", BayesianRidge())
        params.setdefault("max_iter", 10)
        params.setdefault("sample_posterior", False)
        params.setdefault("random_state", random_state)
        return IterativeImputer(**params)
    raise ValueError(
        f"未知 imputer_name={imputer_name!r}，必须是 {IMPUTER_NAMES} 之一"
    )

def build_preprocessor(
    imputer_name: str,
    random_state: int,
    continuous_cols: Optional[Sequence[str]] = None,
    categorical_cols: Optional[Sequence[str]] = None,
    imputer_params: Optional[Dict[str, Any]] = None,
) -> ColumnTransformer:
    if imputer_name not in IMPUTER_NAMES:
        raise ValueError(
            f"未知 imputer_name={imputer_name!r}，必须是 {IMPUTER_NAMES} 之一"
        )

    cont_cols = list(continuous_cols) if continuous_cols is not None else list(DEFAULT_CONTINUOUS_COLS)
    cat_cols = list(categorical_cols) if categorical_cols is not None else (
        list(DEFAULT_BINARY_COLS) + [DEFAULT_EDUCATION_COL]
    )

    binary_cols = [c for c in cat_cols if c != DEFAULT_EDUCATION_COL]
    has_education = DEFAULT_EDUCATION_COL in cat_cols

    continuous_pipe = Pipeline(steps=[
        ("scale", NaNStandardScaler()),
        ("impute", _make_continuous_imputer(imputer_name, random_state, imputer_params)),
    ])

    transformers = [("continuous", continuous_pipe, cont_cols)]

    if binary_cols:
        binary_pipe = Pipeline(steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
        ])
        transformers.append(("binary", binary_pipe, binary_cols))

    if has_education:
        education_pipe = Pipeline(steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("education", education_pipe, [DEFAULT_EDUCATION_COL]))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )

def compute_imputation_errors(
    original_raw: np.ndarray,
    imputed_raw: np.ndarray,
    original_scaled: np.ndarray,
    imputed_scaled: np.ndarray,
    mask_scaled: np.ndarray,
    continuous_cols: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    cols = list(continuous_cols) if continuous_cols is not None else list(DEFAULT_CONTINUOUS_COLS)

    o_r = np.asarray(original_raw, dtype=float)
    i_r = np.asarray(imputed_raw, dtype=float)
    o_s = np.asarray(original_scaled, dtype=float)
    i_s = np.asarray(imputed_scaled, dtype=float)
    mask = np.asarray(mask_scaled, dtype=bool)

    for name, arr in (("original_raw", o_r), ("imputed_raw", i_r),
                      ("original_scaled", o_s), ("imputed_scaled", i_s)):
        if arr.ndim != 2 or arr.shape[1] != len(cols):
            raise ValueError(
                f"{name} 应为 (n_samples, {len(cols)})，实际 shape={arr.shape}"
            )
    if mask.shape != o_r.shape:
        raise ValueError(f"mask_scaled shape={mask.shape} 与数据 shape={o_r.shape} 不一致")

    bad = mask & np.isnan(o_r)
    if bad.any():
        raise ValueError(
            f"有 {int(bad.sum())} 个被标记为「原值已知」的单元在 original_raw 中却是 NaN，"
            "请检查掩码或真值副本"
        )

    def _metrics(m: np.ndarray, orig: np.ndarray, imp: np.ndarray) -> tuple[float, float]:
        if not m.any():
            return float("nan"), float("nan")
        diff = imp[m] - orig[m]
        return float(np.mean(np.abs(diff))), float(np.sqrt(np.mean(diff ** 2)))

    per_feature: Dict[str, Dict[str, Any]] = {}
    for j, col in enumerate(cols):
        m_j = mask[:, j]
        mae, rmse = _metrics(m_j, o_r[:, j], i_r[:, j])
        mae_s, rmse_s = _metrics(m_j, o_s[:, j], i_s[:, j])
        per_feature[col] = {
            "n": int(m_j.sum()),
            "mae": mae,
            "rmse": rmse,
            "mae_scaled": mae_s,
            "rmse_scaled": rmse_s,
        }

    flat = mask.ravel()
    mae_all, rmse_all = _metrics(flat, o_r.ravel(), i_r.ravel())
    mae_s_all, rmse_s_all = _metrics(flat, o_s.ravel(), i_s.ravel())
    summary = {
        "n": int(flat.sum()),
        "mae": mae_all,
        "rmse": rmse_all,
        "mae_scaled": mae_s_all,
        "rmse_scaled": rmse_s_all,
    }
    return {"per_feature": per_feature, "summary": summary}

def get_imputer_params(imputer_name: str, random_state: int = 42) -> Dict[str, Any]:
    if imputer_name == "median_mode":
        return {"strategy": "median"}
    if imputer_name == "knn":
        return {"n_neighbors": 5, "weights": "distance", "distance_on": "训练集标准化空间"}
    if imputer_name == "iterative":
        return {
            "estimator": "BayesianRidge",
            "max_iter": 10,
            "sample_posterior": False,
            "random_state": random_state,
        }
    raise ValueError(f"未知 imputer_name={imputer_name!r}")

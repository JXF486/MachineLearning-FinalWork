"""混合特征（连续 + 二元 + 有序类别）的统一预处理与三种插补方案。

设计要点（冻结口径）：
- 三种插补方案的 7 个类别变量处理完全一致：众数插补；education 再 One-Hot
  (handle_unknown="ignore")；6 个二元变量保持 0/1 数值表示。
- 方案差异只体现在 8 个连续特征的插补器上：
    median_mode: SimpleImputer(median) → 尺度标准化
    knn        : NaN 感知标准化(仅训练集统计) → KNNImputer(k=5, weights=distance)
    iterative  : NaN 感知标准化(仅训练集统计) → IterativeImputer(BayesianRidge,
                 initial_strategy=median, max_iter=10)
- 所有预处理只在训练集 fit；测试集仅 transform。
- StandardScaler 对含 NaN 输入的行为在不同版本间存在差异，故按指南实现一个
  只依据训练集非缺失值均值/标准差的、可测试的 NaNStandardScaler。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from b1_framingham.config import VALID_IMPUTERS

# IterativeImputer 位于 experimental 命名空间，必须显式启用（scikit-learn 官方要求）。
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer


class NaNStandardScaler(BaseEstimator, TransformerMixin):
    """NaN 感知的标准化器。

    - fit：仅使用训练集中非缺失值计算每列均值与总体标准差（ddof=0）。
    - transform：(x - mean) / scale；NaN 原样保留，交由后续插补器处理。
    - 零方差列 scale 置 1，避免除零；全 NaN 列 mean=0/scale=1（输出仍为 NaN，
      由后续插补器或 keep_empty_features 逻辑处理并显式检查）。
    """

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.n_observed_: np.ndarray | None = None
        self.n_features_in_: int | None = None

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        self.n_features_in_ = arr.shape[1]
        n_obs = (~np.isnan(arr)).sum(axis=0).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.nanmean(arr, axis=0)
            std = np.nanstd(arr, axis=0)  # ddof=0
        mean = np.where(n_obs > 0, mean, 0.0)
        scale = np.where((std > 0) & (n_obs > 0), std, 1.0)
        self.mean_ = mean.astype(float)
        self.scale_ = scale.astype(float)
        self.n_observed_ = n_obs.astype(int)
        return self

    def transform(self, X):
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("NaNStandardScaler 尚未 fit。")
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"特征数不一致：期望 {self.n_features_in_}，实际 {arr.shape[1]}"
            )
        return (arr - self.mean_) / self.scale_

    def inverse_transform(self, X):
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("NaNStandardScaler 尚未 fit。")
        arr = np.asarray(X, dtype=float)
        return arr * self.scale_ + self.mean_

    def get_feature_names_out(self, input_features=None):
        """列名透传：标准化不改变列的个数与顺序（Pipeline 元数据要求）。"""
        if input_features is None:
            return None
        return np.asarray(input_features, dtype=object)


def build_numeric_pipeline(
    imputer_name: str,
    imputer_params: dict[str, Any],
    random_state: int,
) -> Pipeline:
    """构造 8 个连续特征的插补+标准化流水线（差异仅在此处）。"""
    if imputer_name not in VALID_IMPUTERS:
        raise ValueError(f"未知插补方法: {imputer_name!r}，可选 {VALID_IMPUTERS}")

    if imputer_name == "median_mode":
        return Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy=imputer_params.get("numeric_strategy", "median"),
                        keep_empty_features=True,
                    ),
                ),
                ("scaler", NaNStandardScaler()),
            ]
        )

    # knn / iterative：先做仅基于训练集非缺失值的尺度统一，再插补，
    # 避免大尺度变量（如 sysBP/totChol）支配 KNN 距离或迭代估计。
    steps: list[tuple[str, Any]] = [("scaler", NaNStandardScaler())]
    if imputer_name == "knn":
        steps.append(
            (
                "imputer",
                KNNImputer(
                    n_neighbors=int(imputer_params.get("n_neighbors", 5)),
                    weights=imputer_params.get("weights", "distance"),
                ),
            )
        )
    else:  # iterative（MICE 思想的迭代插补实现）
        estimator_name = imputer_params.get("estimator", "BayesianRidge")
        if estimator_name != "BayesianRidge":
            raise ValueError(f"实验设计冻结使用 BayesianRidge，当前配置为 {estimator_name!r}")
        steps.append(
            (
                "imputer",
                IterativeImputer(
                    estimator=BayesianRidge(),
                    initial_strategy=imputer_params.get("initial_strategy", "median"),
                    max_iter=int(imputer_params.get("max_iter", 10)),
                    sample_posterior=False,  # 不做多重插补抽样；本项目为单次点估计
                    random_state=random_state,
                ),
            )
        )
    return Pipeline(steps=steps)


def build_preprocessor(
    imputer_name: str,
    random_state: int,
    continuous_cols: list[str],
    categorical_cols: list[str],
    imputer_params: dict[str, Any],
    binary_cols: list[str] | None = None,
    education_col: str = "education",
) -> ColumnTransformer:
    """构造完整混合特征预处理器（fit 于训练集，transform 于测试集）。

    - 类别变量三方案统一：众数插补；education One-Hot；二元变量保持 0/1。
    - keep_empty_features=True：极端情况下（如 90% 缺失时某稀有二元列在训练集
      全部被遮蔽）保证列不消失、输出用 0 填充，避免训练/测试维度不一致与
      KNN 残留 NaN；该行为已记录于 docs/decision_log.md。
    """
    if imputer_name not in VALID_IMPUTERS:
        raise ValueError(f"未知插补方法: {imputer_name!r}，可选 {VALID_IMPUTERS}")
    if binary_cols is None:
        binary_cols = [c for c in categorical_cols if c != education_col]
    edu_cols = [c for c in categorical_cols if c == education_col]

    numeric_pipe = build_numeric_pipeline(imputer_name, imputer_params, random_state)

    binary_pipe = SimpleImputer(
        strategy=imputer_params.get("categorical_strategy", "most_frequent"),
        keep_empty_features=True,
    )
    education_pipe = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy=imputer_params.get("categorical_strategy", "most_frequent"),
                    keep_empty_features=True,
                ),
            ),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    transformers: list[tuple[str, Any, list[str]]] = [
        ("num", numeric_pipe, list(continuous_cols)),
        ("bin", binary_pipe, list(binary_cols)),
    ]
    if edu_cols:
        transformers.append(("edu", education_pipe, edu_cols))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )


def get_numeric_scaler(preprocessor: ColumnTransformer) -> NaNStandardScaler:
    """从已拟合的预处理器中定位连续特征分支的 NaNStandardScaler（用于误差还原）。"""
    num_pipe = preprocessor.named_transformers_["num"]
    for _, step in num_pipe.steps:
        if isinstance(step, NaNStandardScaler):
            return step
    raise RuntimeError("连续特征分支中未找到 NaNStandardScaler。")


def inverse_transform_numeric(
    preprocessor: ColumnTransformer, imputed_numeric: np.ndarray
) -> np.ndarray:
    """把连续分支输出的标准化插补值还原到原始量纲（仅用于插补误差评估）。"""
    scaler = get_numeric_scaler(preprocessor)
    return scaler.inverse_transform(imputed_numeric)

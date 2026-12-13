from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class NaNStandardScaler(BaseEstimator, TransformerMixin):

    def __init__(self, eps: float = 1e-12):
        self.eps = eps

    @staticmethod
    def _as_2d_float(X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.ndim != 2:
            raise ValueError(f"NaNStandardScaler 只接受二维输入，实际 ndim={X.ndim}")
        return X

    def fit(self, X, y=None):
        X = self._as_2d_float(X)
        counts = np.sum(~np.isnan(X), axis=0)
        if np.any(counts == 0):
            bad = np.where(counts == 0)[0].tolist()
            raise ValueError(f"以下列在训练集全为缺失，无法拟合标准化器：{bad}")
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.nanmean(X, axis=0)
            std = np.nanstd(X, axis=0)
        self.mean_ = mean
        self.scale_ = np.where(std <= self.eps, 1.0, std)
        self.n_nonmissing_ = counts.astype(int)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        if not hasattr(self, "mean_"):
            raise RuntimeError("NaNStandardScaler 尚未 fit，不能 transform")
        X = self._as_2d_float(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"特征数不一致：fit 时为 {self.n_features_in_}，transform 为 {X.shape[1]}"
            )

        return (X - self.mean_) / self.scale_

    def inverse_transform(self, X):
        if not hasattr(self, "mean_"):
            raise RuntimeError("NaNStandardScaler 尚未 fit，不能 inverse_transform")
        X = self._as_2d_float(X)
        return X * self.scale_ + self.mean_

    def get_feature_names_out(self, input_features=None):
        if not hasattr(self, "mean_"):
            raise RuntimeError("NaNStandardScaler 尚未 fit")
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)

def assert_zero_nan(X, name: str = "预处理输出") -> np.ndarray:
    arr = np.asarray(X)

    try:
        nan_count = int(np.isnan(arr.astype(float)).sum())
    except (TypeError, ValueError):
        nan_count = 0
    if nan_count:
        raise ValueError(f"{name}残留 {nan_count} 个 NaN，该插补组合应终止并记录失败原因")
    return arr

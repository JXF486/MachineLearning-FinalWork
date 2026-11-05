"""三类分类模型的工厂函数（参数冻结，见 docs/experiment_protocol.md）。

- Logistic Regression: 线性分类模型
- Random Forest: Bagging 集成树模型（接收标准化输入亦可运行，树模型本身不依赖尺度）
- MLP: 简单前馈神经网络
统一规则：不启用类别加权、不做针对缺失率的调参；模型随机状态由 mask_seed 派生。
"""

from __future__ import annotations

from typing import Any

from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier

MODEL_NAMES = ("logistic_regression", "random_forest", "mlp")


def build_model(
    model_name: str,
    random_state: int,
    model_params: dict[str, Any] | None = None,
):
    """按冻结参数构建分类器。

    model_params: config/experiment.yaml 中 models.<name> 的参数节；
    random_state: 由 mask_seed 派生的模型随机状态（写入结果文件）。
    """
    if model_name not in MODEL_NAMES:
        raise ValueError(f"未知模型: {model_name!r}，可选 {MODEL_NAMES}")
    params = dict(model_params or {})

    if model_name == "logistic_regression":
        return LogisticRegression(
            max_iter=int(params.get("max_iter", 2000)),
            solver=params.get("solver", "lbfgs"),
            class_weight=params.get("class_weight") or None,
            random_state=random_state,
        )

    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=int(params.get("n_estimators", 300)),
            min_samples_leaf=int(params.get("min_samples_leaf", 2)),
            n_jobs=int(params.get("n_jobs", -1)),
            class_weight=params.get("class_weight") or None,
            random_state=random_state,
        )

    # mlp（MLPClassifier 无类别加权参数；三模型统一使用自然类别比例）
    hidden = params.get("hidden_layer_sizes", [32, 16])
    return MLPClassifier(
        hidden_layer_sizes=tuple(int(h) for h in hidden),
        activation=params.get("activation", "relu"),
        max_iter=int(params.get("max_iter", 500)),
        early_stopping=bool(params.get("early_stopping", True)),
        random_state=random_state,
    )

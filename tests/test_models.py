"""三类分类模型测试：可构建、可预测、参数冻结、随机状态可复现。"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from b1_framingham.models import MODEL_NAMES, build_model

MODEL_PARAMS = {
    "logistic_regression": {"max_iter": 2000, "solver": "lbfgs", "class_weight": None},
    "random_forest": {"n_estimators": 300, "min_samples_leaf": 2, "n_jobs": -1, "class_weight": None},
    "mlp": {"hidden_layer_sizes": [32, 16], "activation": "relu",
            "max_iter": 500, "early_stopping": True},
}


@pytest.fixture(scope="module")
def tiny_data():
    rng = np.random.default_rng(11)
    X = rng.normal(size=(200, 6))
    y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(0, 0.3, 200) > 0).astype(int)
    return X, y


def test_model_names_registry():
    assert set(MODEL_NAMES) == {"logistic_regression", "random_forest", "mlp"}


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_models_predict_and_predict_proba(tiny_data, name):
    X, y = tiny_data
    model = build_model(name, 2026, MODEL_PARAMS[name])
    model.fit(X, y)
    pred = model.predict(X)
    proba = model.predict_proba(X)
    assert pred.shape == (200,)
    assert proba.shape == (200, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert proba.min() >= 0.0 and proba.max() <= 1.0
    assert set(np.unique(pred)) <= {0, 1}


def test_frozen_parameters():
    lr = build_model("logistic_regression", 2026, MODEL_PARAMS["logistic_regression"])
    assert isinstance(lr, LogisticRegression)
    assert lr.max_iter == 2000 and lr.solver == "lbfgs" and lr.class_weight is None

    rf = build_model("random_forest", 2026, MODEL_PARAMS["random_forest"])
    assert isinstance(rf, RandomForestClassifier)
    assert rf.n_estimators == 300 and rf.min_samples_leaf == 2 and rf.n_jobs == -1

    mlp = build_model("mlp", 2026, MODEL_PARAMS["mlp"])
    assert isinstance(mlp, MLPClassifier)
    assert mlp.hidden_layer_sizes == (32, 16)
    assert mlp.activation == "relu" and mlp.max_iter == 500 and mlp.early_stopping is True


def test_invalid_model_name_raises():
    with pytest.raises(ValueError, match="未知模型"):
        build_model("xgboost", 2026, {})


@pytest.mark.parametrize("name", ["random_forest", "mlp", "logistic_regression"])
def test_same_seed_same_predictions(tiny_data, name):
    X, y = tiny_data
    m1 = build_model(name, 2026, MODEL_PARAMS[name]).fit(X, y)
    m2 = build_model(name, 2026, MODEL_PARAMS[name]).fit(X, y)
    p1, p2 = m1.predict_proba(X), m2.predict_proba(X)
    # RF 在 n_jobs=-1 下并行汇总的浮点求和顺序可有最后一位差异，用统计等价断言
    assert np.allclose(p1, p2, rtol=0, atol=1e-12)


def test_different_seed_mlp_predictions_differ(tiny_data):
    X, y = tiny_data
    p1 = build_model("mlp", 1, MODEL_PARAMS["mlp"]).fit(X, y).predict_proba(X)
    p2 = build_model("mlp", 2, MODEL_PARAMS["mlp"]).fit(X, y).predict_proba(X)
    assert not np.allclose(p1, p2)

"""固定的分层训练/测试划分。

实验设计冻结：test_size=0.2, stratify=y, random_state=2026（见 docs/experiment_protocol.md）。
划分必须先于任何缺失模拟/插补/标准化，防止数据泄漏。
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split


def make_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 2026,
) -> dict[str, Any]:
    """分层 80:20 划分，保留原始行索引（不做 reset，保证掩码与原值副本可对齐）。"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    summary = {
        "test_size": test_size,
        "random_state": random_state,
        "stratify": True,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "train_positive": int((y_train == 1).sum()),
        "test_positive": int((y_test == 1).sum()),
        "train_positive_rate": float((y_train == 1).mean()),
        "test_positive_rate": float((y_test == 1).mean()),
        "train_index_head": [int(i) for i in X_train.index[:5]],
        "test_index_head": [int(i) for i in X_test.index[:5]],
    }
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "summary": summary,
    }

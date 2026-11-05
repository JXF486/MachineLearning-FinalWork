"""pytest 共享夹具：与 Framingham 同构的合成小数据集（固定种子，独立于真实数据）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from b1_framingham.data import CATEGORICAL_COLS, CONTINUOUS_COLS, TARGET_COL  # noqa: E402

SYNTHETIC_N = 400
SYNTHETIC_SEED = 7


def make_synthetic_frame(n: int = SYNTHETIC_N, seed: int = SYNTHETIC_SEED) -> pd.DataFrame:
    """生成与 framingham.csv 字段完全一致的合成数据（含自然缺失）。"""
    rng = np.random.default_rng(seed)
    male = rng.integers(0, 2, n)
    age = np.clip(rng.normal(49, 8, n), 32, 70).round(0)
    education = rng.choice([1.0, 2.0, 3.0, 4.0], n, p=[0.3, 0.3, 0.25, 0.15])
    current_smoker = rng.integers(0, 2, n)
    cigs_per_day = np.where(current_smoker == 1, rng.integers(1, 60, n), 0).astype(float)
    bp_meds = rng.binomial(1, 0.06, n).astype(float)
    prevalent_stroke = rng.binomial(1, 0.04, n).astype(float)
    prevalent_hyp = rng.binomial(1, 0.31, n).astype(float)
    diabetes = rng.binomial(1, 0.05, n).astype(float)
    tot_chol = rng.normal(235, 45, n)
    sys_bp = rng.normal(132, 22, n)
    dia_bp = rng.normal(82, 12, n)
    bmi = rng.normal(25.8, 4, n)
    heart_rate = rng.normal(75, 12, n)
    glucose = np.clip(rng.normal(85, 25, n), 40, None)

    df = pd.DataFrame(
        {
            "male": male.astype(float),
            "age": age,
            "education": education,
            "currentSmoker": current_smoker.astype(float),
            "cigsPerDay": cigs_per_day,
            "BPMeds": bp_meds,
            "prevalentStroke": prevalent_stroke,
            "prevalentHyp": prevalent_hyp,
            "diabetes": diabetes,
            "totChol": tot_chol,
            "sysBP": sys_bp,
            "diaBP": dia_bp,
            "BMI": bmi,
            "heartRate": heart_rate,
            "glucose": glucose,
        }
    )

    # 植入自然缺失（模拟真实 CSV 的缺失分布模式）
    natural_missing = {
        "education": 0.03, "BPMeds": 0.02, "glucose": 0.05, "totChol": 0.012,
        "cigsPerDay": 0.01, "BMI": 0.005, "heartRate": 0.003,
    }
    for col, rate in natural_missing.items():
        miss = rng.random(n) < rate
        df.loc[miss, col] = np.nan

    # 标签与年龄/血压/性别轻度相关，基准正类率约 15%（logit 均值 ≈ ln(0.15/0.85) ≈ -1.73）
    logit = -1.73 + 0.03 * (age - 49) + 0.015 * (sys_bp - 132) + 0.4 * male + 0.6 * diabetes
    prob = 1.0 / (1.0 + np.exp(-logit))
    df[TARGET_COL] = (rng.random(n) < prob).astype(int)
    return df


@pytest.fixture(scope="session")
def synthetic_frame() -> pd.DataFrame:
    return make_synthetic_frame()


@pytest.fixture()
def synthetic_csv(tmp_path: Path, synthetic_frame: pd.DataFrame) -> Path:
    p = tmp_path / "framingham_synthetic.csv"
    synthetic_frame.to_csv(p, index=False)
    return p


@pytest.fixture()
def synthetic_xy(synthetic_frame: pd.DataFrame):
    X = synthetic_frame[CONTINUOUS_COLS + CATEGORICAL_COLS].copy()
    y = synthetic_frame[TARGET_COL].copy()
    return X, y

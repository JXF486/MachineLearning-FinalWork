"""Dataset loading and auditing."""

from pathlib import Path
from typing import Iterable

import pandas as pd


FEATURE_COLUMNS = [
    "male",
    "age",
    "education",
    "currentSmoker",
    "cigsPerDay",
    "BPMeds",
    "prevalentStroke",
    "prevalentHyp",
    "diabetes",
    "totChol",
    "sysBP",
    "diaBP",
    "BMI",
    "heartRate",
    "glucose",
]
LABEL_COLUMN = "TenYearCHD"
KEY_CONTINUOUS_COLUMNS = [
    "age",
    "cigsPerDay",
    "totChol",
    "sysBP",
    "diaBP",
    "BMI",
    "heartRate",
    "glucose",
]


def load_dataset(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load and validate the fixed Framingham feature/label contract."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Dataset not found: {source}")

    frame = pd.read_csv(source, na_values=["NA", "N/A", "NaN", "null", ""])
    missing_features = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    if missing_features:
        raise ValueError(f"Missing required feature columns: {missing_features}")
    if LABEL_COLUMN not in frame.columns:
        raise ValueError(f"Missing required label column: {LABEL_COLUMN}")

    extra_columns = [column for column in frame.columns if column not in FEATURE_COLUMNS + [LABEL_COLUMN]]
    if extra_columns:
        raise ValueError(f"Unexpected dataset columns: {extra_columns}")
    if frame[LABEL_COLUMN].isna().any():
        raise ValueError("The target column contains missing values")

    X = frame.loc[:, FEATURE_COLUMNS].copy()
    y = frame.loc[:, LABEL_COLUMN].copy()
    return X, y


def natural_missingness_report(X: pd.DataFrame) -> pd.DataFrame:
    """Return per-feature natural missingness counts and rates."""
    counts = X.isna().sum()
    return pd.DataFrame(
        {
            "feature": X.columns,
            "missing_count": counts.to_numpy(),
            "missing_rate": counts.to_numpy() / len(X),
            "observed_count": X.notna().sum().to_numpy(),
        }
    ).set_index("feature")


def validate_feature_columns(columns: Iterable[str]) -> None:
    unexpected = set(columns) - set(FEATURE_COLUMNS)
    if unexpected:
        raise ValueError(f"Only prediction features may be masked: {sorted(unexpected)}")

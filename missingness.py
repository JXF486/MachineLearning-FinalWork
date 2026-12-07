"""MCAR and concentrated-feature missingness masks."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .data import FEATURE_COLUMNS, LABEL_COLUMN, KEY_CONTINUOUS_COLUMNS


def _fixed_positions(observable_positions: np.ndarray, n_masked: int, random_state: int) -> np.ndarray:
    rng = np.random.RandomState(random_state)
    if n_masked == 0:
        return np.empty(0, dtype=int)
    permutation = rng.permutation(len(observable_positions))
    return observable_positions[permutation[:n_masked]]


def make_missing_mask(
    X: pd.DataFrame,
    rate: float,
    pattern: str,
    random_state: int,
    key_cols: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Generate a deterministic mask over originally observable feature cells."""
    if not 0.0 <= rate <= 0.9:
        raise ValueError("rate must be in [0, 0.9]")
    if LABEL_COLUMN in X.columns:
        raise ValueError("TenYearCHD must never participate in masking")

    unexpected = [column for column in X.columns if column not in FEATURE_COLUMNS]
    if unexpected:
        raise ValueError(f"Unexpected feature columns: {unexpected}")

    if pattern not in {"mcar", "focused", "concentrated"}:
        raise ValueError("pattern must be 'mcar' or 'focused'/'concentrated'")

    key_columns = list(KEY_CONTINUOUS_COLUMNS if key_cols is None else key_cols)
    unknown_keys = sorted(set(key_columns) - set(FEATURE_COLUMNS))
    if unknown_keys:
        raise ValueError(f"Unknown key columns: {unknown_keys}")

    observable = X.notna()
    observable_count = int(observable.to_numpy().sum())
    n_masked = int(round(rate * observable_count))

    if n_masked == 0:
        positions = np.empty(0, dtype=int)
    elif pattern == "mcar":
        positions = np.flatnonzero(observable.to_numpy().ravel())
        positions = _fixed_positions(positions, n_masked, random_state)
    else:
        key_observable = X.loc[:, key_columns].notna()
        key_observable_count = int(key_observable.to_numpy().sum())
        if n_masked > key_observable_count:
            raise ValueError(
                f"Concentrated missingness budget ({n_masked}) exceeds "
                f"observable key-feature cells ({key_observable_count})"
            )
        key_column_indices = [X.columns.get_loc(column) for column in key_columns]
        positions = np.array(
            [
                row_index * X.shape[1] + column_index
                for row_index in range(X.shape[0])
                for column_index in key_column_indices
                if pd.notna(X.iat[row_index, column_index])
            ],
            dtype=int,
        )
        positions = _fixed_positions(positions, n_masked, random_state)

    mask_array = np.zeros(X.shape, dtype=bool)
    if len(positions):
        mask_array.ravel()[positions] = True
    mask = pd.DataFrame(mask_array, index=X.index, columns=X.columns)

    natural_missing_count = int(X.isna().to_numpy().sum())
    actual_added_count = int(mask.to_numpy().sum())
    actual_added_rate = actual_added_count / observable_count if observable_count else 0.0

    key_stats = {}
    if pattern != "mcar":
        for column in key_columns:
            key_stats[column] = {
                "masked": int(mask[column].sum()),
                "observed": int(X[column].notna().sum()),
                "actual_masked_rate": (
                    float(mask[column].sum() / X[column].notna().sum())
                    if X[column].notna().sum()
                    else 0.0
                ),
            }

    stats = {
        "pattern": "concentrated" if pattern != "mcar" else "mcar",
        "set_rate": float(rate),
        "observable_count": observable_count,
        "natural_missing_count": natural_missing_count,
        "n_masked": actual_added_count,
        "actual_added_rate": float(actual_added_rate),
        "key_feature_stats": key_stats,
    }
    return mask, stats


def apply_missing_mask(X: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    """Apply a mask without modifying the input."""
    if X.shape != mask.shape:
        raise ValueError("X and mask must have the same shape")
    if not X.index.equals(mask.index) or not X.columns.equals(mask.columns):
        raise ValueError("X and mask must have matching indices and columns")
    if (mask & X.isna()).to_numpy().any():
        raise ValueError("Mask contains an originally natural-missing cell")
    X_masked = X.copy()
    X_masked[mask] = np.nan
    return X_masked

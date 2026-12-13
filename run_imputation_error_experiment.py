from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from b1_framingham import (
    build_preprocessor,
    compute_imputation_errors,
    assert_zero_nan,
)
from b1_framingham.imputers import (
    DEFAULT_BINARY_COLS,
    DEFAULT_CONTINUOUS_COLS,
    DEFAULT_EDUCATION_COL,
    IMPUTER_NAMES,
)

LABEL = "TenYearCHD"
SPLIT_SEED = 42
ALL_RATES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
ALL_SEEDS = [42, 43, 44, 45, 46]

def _mcar_mask(observable: np.ndarray, rate: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    positions = np.argwhere(observable)
    n_mask = int(round(rate * len(positions)))
    mask = np.zeros(observable.shape, dtype=bool)
    if n_mask <= 0:
        return mask
    chosen = rng.choice(len(positions), size=n_mask, replace=False)
    for idx in positions[chosen]:
        mask[tuple(idx)] = True
    return mask

def run(data_path: Path, out_path: Path, rates: list[float], seeds: list[int],
        verbose: bool = True) -> pd.DataFrame:
    df = pd.read_csv(data_path)

    feature_cols = [c for c in df.columns if c != LABEL]
    cont = [c for c in DEFAULT_CONTINUOUS_COLS if c in feature_cols]
    binary = [c for c in DEFAULT_BINARY_COLS if c in feature_cols]
    edu = DEFAULT_EDUCATION_COL if DEFAULT_EDUCATION_COL in feature_cols else None
    cat = binary + ([edu] if edu else [])

    X = df[feature_cols].copy()
    y = df[LABEL].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SPLIT_SEED, stratify=y
    )

    rows: list[dict] = []
    for rate in rates:
        for seed in seeds:

            obs_train = (~X_train.isna()).to_numpy()
            obs_test = (~X_test.isna()).to_numpy()
            mask_train = _mcar_mask(obs_train, rate, seed)
            mask_test = _mcar_mask(obs_test, rate, seed + 1000)

            Xtr_masked = X_train.mask(mask_train)
            Xte_masked = X_test.mask(mask_test)

            cont_idx = [feature_cols.index(c) for c in cont]
            mask_scaled = mask_test[:, cont_idx].copy()

            original_raw = X_test[cont].to_numpy(dtype=float)

            for method in IMPUTER_NAMES:
                pre = build_preprocessor(method, random_state=seed,
                                         continuous_cols=cont, categorical_cols=cat)
                pre.fit(Xtr_masked)
                Ztr = pre.transform(Xtr_masked)
                Zte = pre.transform(Xte_masked)
                assert_zero_nan(Ztr, f"{method}/train")
                assert_zero_nan(Zte, f"{method}/test")

                imputed_scaled = Zte[:, :len(cont)]
                scaler = pre.named_transformers_["continuous"].named_steps["scale"]

                original_scaled = scaler.transform(original_raw)

                imputed_raw = scaler.inverse_transform(imputed_scaled)

                err = compute_imputation_errors(
                    original_raw, imputed_raw, original_scaled, imputed_scaled,
                    mask_scaled, cont,
                )

                for c in cont:
                    d = err["per_feature"][c]
                    rows.append({
                        "missing_rate": rate, "imputer": method, "mask_seed": seed,
                        "feature": c, **d,
                    })

                rows.append({
                    "missing_rate": rate, "imputer": method, "mask_seed": seed,
                    "feature": "__ALL__", **err["summary"],
                })

            if verbose:
                print(f"[完成] rate={rate:.0%} seed={seed}")

    out = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False, float_format="%.6f")
    if verbose:
        print(f"[输出] {out_path}  rows={len(out)}")
    return out

def main() -> int:
    default_data = _ROOT / "data" / "raw" / "framingham.csv"
    parser = argparse.ArgumentParser(description="成员 C 插补误差实验（真实数据）")
    parser.add_argument("--data", default=str(default_data), help="原始数据 CSV")
    parser.add_argument("--out", default="outputs/tables/imputation_error_summary.csv", help="输出误差 CSV")
    parser.add_argument("--rates", nargs="*", type=float, default=None,
                        help="缺失率列表，默认 0.0..0.9；例：--rates 0.1 0.3")
    parser.add_argument("--seeds", nargs="*", type=int, default=None,
                        help="掩码种子列表，默认 42..46；例：--seeds 42")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"原始数据不存在：{data_path}", file=sys.stderr)
        return 2

    rates = args.rates if args.rates is not None else ALL_RATES
    seeds = args.seeds if args.seeds is not None else ALL_SEEDS
    run(data_path, Path(args.out), rates, seeds, verbose=not args.quiet)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

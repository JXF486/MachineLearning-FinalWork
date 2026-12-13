"""成员 C 探索性插补误差分析（5 个掩码种子，MCAR，非正式结果）。

定位
----
本脚本是 **探索性分析**，不属于正式实验流水线：
- 正式流水线的插补误差表由 `scripts/run_pilot.py` 生成（`outputs/tables/imputation_error_summary.csv`）；
- 本脚本额外跑 5 个掩码种子，用来看误差排序是否稳定，产物写入 `analysis/`。

口径
----
- 划分、掩码、插补器全部复用正式包：split_seed=42、mask_seed ∈ CLI（默认 42–46）、
  model_seed=2026；掩码用 `b1_framingham.missingness.make_missing_mask`（同种子逐率嵌套）。
- 误差只统计“人为遮蔽且原值可知”的连续单元；自然缺失不纳入。
- 逐特征给原始量纲 MAE/RMSE；跨特征汇总只在训练集标准化空间计算（`mae_scaled/rmse_scaled`），
  不把年龄、血压、胆固醇等不同量纲直接混合。
- 因此 `__ALL__` 行的 `mae/rmse`（原始量纲）留空，只填 `mae_scaled/rmse_scaled`。

用法（在仓库根目录）：
    python analysis/run_imputation_error_experiment.py
    python analysis/run_imputation_error_experiment.py --seeds 42 --rates 0.1 0.3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from b1_framingham.config import load_config  # noqa: E402
from b1_framingham.data import CATEGORICAL_COLS, CONTINUOUS_COLS, load_dataset  # noqa: E402
from b1_framingham.imputers import compute_imputation_errors  # noqa: E402
from b1_framingham.missingness import (  # noqa: E402
    PATTERN_MCAR,
    apply_missing_mask,
    make_missing_mask,
)
from b1_framingham.preprocessing import build_preprocessor  # noqa: E402
from b1_framingham.split import make_train_test_split  # noqa: E402
from b1_framingham.utils import MODEL_SEED_FIXED  # noqa: E402

SPLIT_SEED = 42
ALL_RATES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
ALL_SEEDS = [42, 43, 44, 45, 46]
CONT = list(CONTINUOUS_COLS)
CAT = list(CATEGORICAL_COLS)


def run(
    data_path: Path,
    out_path: Path,
    rates: list[float],
    seeds: list[int],
    verbose: bool = True,
) -> pd.DataFrame:
    cfg = load_config(ROOT / "config" / "experiment.yaml")
    X, y = load_dataset(data_path)
    split = make_train_test_split(X, y, test_size=0.2, random_state=SPLIT_SEED)
    X_train, X_test = split["X_train"], split["X_test"]

    rows: list[dict] = []
    for rate in rates:
        for seed in seeds:
            mask_train, _ = make_missing_mask(X_train, rate, PATTERN_MCAR, seed)
            mask_test, _ = make_missing_mask(X_test, rate, PATTERN_MCAR, seed)
            Xtr_masked = apply_missing_mask(X_train, mask_train)
            Xte_masked = apply_missing_mask(X_test, mask_test)

            mask_scaled = mask_test[CONT].to_numpy(dtype=bool)
            original_raw = X_test[CONT].copy()

            for method in ("median_mode", "knn", "iterative"):
                pre = build_preprocessor(
                    method,
                    MODEL_SEED_FIXED,
                    continuous_cols=CONT,
                    categorical_cols=CAT,
                    imputer_params=cfg["imputers"][method],
                )
                pre.fit(Xtr_masked)
                Z_test = pre.transform(Xte_masked)
                imputed_scaled = np.asarray(Z_test[:, : len(CONT)], dtype=float)

                scaler = pre.named_transformers_["num"].named_steps["scaler"]
                original_scaled = scaler.transform(original_raw.to_numpy(dtype=float))
                imputed_raw = pd.DataFrame(
                    scaler.inverse_transform(imputed_scaled),
                    columns=CONT,
                    index=X_test.index,
                )

                err = compute_imputation_errors(
                    original_raw,
                    imputed_raw,
                    original_scaled,
                    imputed_scaled,
                    mask_scaled,
                    CONT,
                )

                for j, col in enumerate(CONT):
                    sel = mask_scaled[:, j]
                    s_orig = original_scaled[:, j][sel]
                    s_imp = imputed_scaled[:, j][sel]
                    ok = ~np.isnan(s_imp)
                    mae_scaled = (
                        float(np.mean(np.abs(s_orig[ok] - s_imp[ok]))) if ok.any() else float("nan")
                    )
                    rmse_scaled = (
                        float(np.sqrt(np.mean((s_orig[ok] - s_imp[ok]) ** 2)))
                        if ok.any()
                        else float("nan")
                    )
                    d = err["by_feature"][col]
                    rows.append(
                        {
                            "missing_rate": rate,
                            "imputer": method,
                            "mask_seed": seed,
                            "feature": col,
                            "n": d["n_cells"],
                            "mae": d["mae"],
                            "rmse": d["rmse"],
                            "mae_scaled": mae_scaled,
                            "rmse_scaled": rmse_scaled,
                        }
                    )

                pooled = err["pooled"]
                rows.append(
                    {
                        "missing_rate": rate,
                        "imputer": method,
                        "mask_seed": seed,
                        "feature": "__ALL__",
                        "n": pooled["n_cells"],
                        "mae": float("nan"),
                        "rmse": float("nan"),
                        "mae_scaled": pooled["mae"],
                        "rmse_scaled": pooled["rmse"],
                    }
                )

            if verbose:
                print(f"[完成] rate={rate:.0%} seed={seed}")

    out = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False, float_format="%.6f")
    if verbose:
        print(f"[输出] {out_path}  rows={len(out)}")
    return out


def main() -> int:
    default_data = ROOT / "data" / "raw" / "framingham.csv"
    parser = argparse.ArgumentParser(description="成员 C 探索性插补误差分析（5 种子）")
    parser.add_argument("--data", default=str(default_data), help="原始数据 CSV")
    parser.add_argument(
        "--out",
        default=str(ROOT / "analysis" / "imputation_error_summary_5seed.csv"),
        help="输出误差 CSV",
    )
    parser.add_argument(
        "--rates", nargs="*", type=float, default=None, help="缺失率列表，默认 0.0–0.9"
    )
    parser.add_argument(
        "--seeds", nargs="*", type=int, default=None, help="掩码种子列表，默认 42–46"
    )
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

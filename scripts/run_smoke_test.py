"""端到端最小 Smoke Test：小子集 × 单缺失率 × 单插补器 × 单分类器。

用途：在运行完整 Pilot 前，验证每个模块接口可协作、无数据泄漏、无残留 NaN、
指标可生成、CSV 与图表能写出。通过后再运行 `python scripts/run_pilot.py`。

用法:
    python scripts/run_smoke_test.py [--config ...] [--subset-size 600] [--rate 0.3]
                                     [--imputer median_mode] [--model logistic_regression]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from b1_framingham import data as data_mod  # noqa: E402
from b1_framingham import metrics as metrics_mod  # noqa: E402
from b1_framingham import missingness as miss_mod  # noqa: E402
from b1_framingham.config import load_config, project_root, resolve_path  # noqa: E402
from b1_framingham.models import build_model  # noqa: E402
from b1_framingham.preprocessing import build_preprocessor, get_numeric_scaler  # noqa: E402
from b1_framingham.imputers import compute_imputation_errors  # noqa: E402
from b1_framingham.split import make_train_test_split  # noqa: E402
from b1_framingham.utils import MODEL_SEED_FIXED, get_versions, local_timestamp  # noqa: E402

CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def main() -> int:
    parser = argparse.ArgumentParser(description="端到端最小 Smoke Test")
    parser.add_argument("--config", default=None)
    parser.add_argument("--subset-size", type=int, default=600)
    parser.add_argument("--rate", type=float, default=0.3)
    parser.add_argument("--imputer", default="median_mode")
    parser.add_argument("--model", default="logistic_regression")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = project_root(cfg)
    data_path = resolve_path(cfg, cfg["paths"]["data"])
    if not data_path.is_file():
        print(f"[smoke] 数据文件不存在: {data_path}；请先运行 python scripts/download_data.py")
        return 2

    cont = list(cfg["features"]["continuous"])
    cat = list(cfg["features"]["categorical"])
    key_cols = list(cfg["features"]["key_clinical"])
    threshold = float(cfg["metrics"]["threshold"])
    imputer_params = cfg["imputers"][args.imputer]

    print(f"[smoke] 子集={args.subset_size} 缺失率={args.rate} 插补={args.imputer} 模型={args.model}")

    # 1) 读取真实数据并分层抽取小子集（保持正类比例）
    X, y = data_mod.load_dataset(data_path)
    X_sub, _, y_sub, _ = __import__("sklearn").model_selection.train_test_split(
        X, y, train_size=args.subset_size, stratify=y, random_state=args.seed
    )
    y_before = y_sub.copy()

    # 2) 固定分层划分（与主实验同口径）
    split = make_train_test_split(
        X_sub, y_sub,
        test_size=cfg["split"]["test_size"],
        random_state=cfg["split"]["random_state"],
    )
    X_train, X_test, y_train, y_test = (
        split["X_train"], split["X_test"], split["y_train"], split["y_test"]
    )
    check("训练/测试划分完成且标签无缺失",
          (not y_train.isna().any()) and (not y_test.isna().any()),
          f"train={len(X_train)}, test={len(X_test)}")
    check("训练/测试集无索引重叠",
          len(set(X_train.index) & set(X_test.index)) == 0)

    # 3) 生成缺失掩码并应用（标签不传入掩码模块）
    model_seed = MODEL_SEED_FIXED  # Word 方案 §5.1：model_seed 固定 2026，不随 mask_seed 变化
    train_mask, train_stats = miss_mod.make_missing_mask(
        X_train, args.rate, "mcar_all_features", args.seed, key_cols=key_cols
    )
    test_mask, test_stats = miss_mod.make_missing_mask(
        X_test, args.rate, "mcar_all_features", args.seed, key_cols=key_cols
    )
    X_train_m = miss_mod.apply_missing_mask(X_train, train_mask)
    X_test_m = miss_mod.apply_missing_mask(X_test, test_mask)
    check("标签未被缺失模拟修改", y_sub.equals(y_before))
    check("掩码只作用于原本可观测单元",
          bool((X_train.notna().to_numpy()[train_mask.to_numpy()]).all()
               and (X_test.notna().to_numpy()[test_mask.to_numpy()]).all()),
          f"train新增{train_stats['n_masked_actual']}({train_stats['actual_added_rate']:.4f}), "
          f"test新增{test_stats['n_masked_actual']}({test_stats['actual_added_rate']:.4f})")
    check("实际新增缺失率与目标一致(±round误差)",
          abs(train_stats["actual_added_rate"] - args.rate)
          <= 0.5 / train_stats["n_observable_before"] + 1e-9
          and abs(test_stats["actual_added_rate"] - args.rate)
          <= 0.5 / test_stats["n_observable_before"] + 1e-9,
          f"train实际={train_stats['actual_added_rate']:.4f}, test实际={test_stats['actual_added_rate']:.4f}")

    # 4) 训练集拟合预处理（插补），测试集 transform
    pre = build_preprocessor(
        args.imputer, model_seed, cont, cat, imputer_params,
        binary_cols=[c for c in cat if c != "education"], education_col="education",
    )
    pre.fit(X_train_m)
    Z_train = pre.transform(X_train_m)
    Z_test = pre.transform(X_test_m)
    check("插补后无残留 NaN",
          int(np.isnan(Z_train).sum()) == 0 and int(np.isnan(Z_test).sum()) == 0,
          f"train_nan={int(np.isnan(Z_train).sum())}, test_nan={int(np.isnan(Z_test).sum())}")
    check("训练/测试预处理后维度一致", Z_train.shape[1] == Z_test.shape[1],
          f"n_features={Z_train.shape[1]}")

    # 5) 插补误差（仅人为遮蔽的连续单元）
    scaler = get_numeric_scaler(pre)
    imputed_scaled = Z_test[:, : len(cont)]
    imputed_raw = scaler.inverse_transform(imputed_scaled)
    original_scaled = scaler.transform(X_test[cont].to_numpy(dtype=float))
    err = compute_imputation_errors(
        original_raw=X_test,
        imputed_raw=pd.DataFrame(imputed_raw, columns=cont, index=X_test.index),
        original_scaled=original_scaled,
        imputed_scaled=imputed_scaled,
        mask_scaled=test_mask[cont].to_numpy(dtype=bool),
        continuous_cols=cont,
    )
    check("插补误差仅统计人为遮蔽的连续单元",
          err["pooled"]["n_cells"] == int(test_mask[cont].to_numpy().sum()),
          f"n_cells={err['pooled']['n_cells']}, MAE={err['pooled']['mae']:.4f}, "
          f"RMSE={err['pooled']['rmse']:.4f}")

    # 6) 训练模型并评估
    model = build_model(args.model, model_seed, cfg["models"][args.model])
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        model.fit(Z_train, y_train)
    fit_seconds = time.perf_counter() - t0
    proba = model.predict_proba(Z_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    ev = metrics_mod.evaluate_classifier(y_test, pred, proba)
    m = ev["metrics"]

    check("预测概率形状正确且在 [0,1]",
          proba.shape == (len(y_test),) and float(proba.min()) >= 0.0 and float(proba.max()) <= 1.0)
    metrics_finite = all(np.isfinite(v) for k, v in m.items())
    check("全部指标可生成为有限值", metrics_finite,
          ", ".join(f"{k}={v:.4f}" for k, v in m.items()))
    check("测试集两类俱全（AUC 有效前提）", len(np.unique(y_test)) == 2)

    # 7) 写出 CSV 与图表
    tables_dir = root / "outputs" / "tables"
    figures_dir = root / "outputs" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    smoke_row = {
        "run_id": f"smoke_{args.imputer}_{args.model}_r{args.rate:.1f}_s{args.seed}",
        "subset_size": args.subset_size,
        "n_train": len(X_train), "n_test": len(X_test),
        "missing_rate_target": args.rate,
        "actual_added_rate_train": train_stats["actual_added_rate"],
        "actual_added_rate_test": test_stats["actual_added_rate"],
        "mask_seed": args.seed, "model_random_state": model_seed,
        "imputer": args.imputer, "model": args.model,
        **{k: m[k] for k in ("roc_auc", "accuracy", "balanced_accuracy",
                             "precision", "recall", "f1", "average_precision")},
        "imputation_mae": err["pooled"]["mae"], "imputation_rmse": err["pooled"]["rmse"],
        "fit_seconds": fit_seconds, "n_fit_warnings": len(wlist),
        "status": "success", "timestamp": local_timestamp(), **get_versions(),
    }
    csv_path = tables_dir / "smoke_test_results.csv"
    pd.DataFrame([smoke_row]).to_csv(csv_path, index=False, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.hist(proba[y_test.to_numpy() == 0], bins=20, alpha=0.6, label="y=0", color="#55A868")
    ax.hist(proba[y_test.to_numpy() == 1], bins=20, alpha=0.6, label="y=1", color="#C44E52")
    ax.axvline(threshold, color="k", linestyle="--", linewidth=1, label=f"threshold={threshold}")
    ax.set_xlabel("Predicted probability of positive class")
    ax.set_ylabel("Count")
    ax.set_title(f"Smoke test: probability distribution ({args.model})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig_path = figures_dir / "smoke_test_proba_distribution.png"
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    check("CSV 成功写出", csv_path.is_file(), str(csv_path))
    check("图表成功写出", fig_path.is_file(), str(fig_path))

    # 汇总
    failed = [c for c in CHECKS if not c[1]]
    print(f"\n[smoke] 结果: {len(CHECKS) - len(failed)}/{len(CHECKS)} 项通过")
    if failed:
        print("[smoke] 未通过项:")
        for name, _, detail in failed:
            print(f"  - {name}: {detail}")
        return 1
    print("[smoke] 全部检查通过，可以进入完整 Pilot。")
    print(json.dumps({"roc_auc": m["roc_auc"], "accuracy": m["accuracy"],
                      "imputation_mae": err["pooled"]["mae"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

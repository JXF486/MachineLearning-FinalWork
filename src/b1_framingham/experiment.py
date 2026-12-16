"""主实验（MCAR）与扩展实验（缺失位置对照）的统一调度与结果落盘。

执行口径（冻结，详见 docs/experiment_protocol.md；2026-11-30 已按 Word 方案统一）：
- 一次固定分层划分（split_seed=42，Word 方案 §5.1）；划分后分别对训练/测试集生成掩码。
- 模型随机状态固定 model_seed=2026（Word 方案 §5.1），不随 mask_seed 变化。
- 同一 (mask_seed, rate, pattern) 的掩码只生成一次，被全部插补方法与模型共用。
- 预处理器只在训练集 fit；测试集仅 transform 与预测。
- 0% 基线：数据不随 mask_seed 变化，仅首个 mask_seed 实际训练，其余种子按
  执行指南 §3.4 复用结果并标记 is_reused_baseline=True，不计作独立重复。
- 每组评估一行结果；失败记录 status=failed 与 error_message，不静默跳过。
- Pilot 使用 pilot_mask_seeds（默认 [42]）；正式实验由用户授权后另行运行。
"""

from __future__ import annotations

import time
import traceback
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from b1_framingham import data as data_mod
from b1_framingham import metrics as metrics_mod
from b1_framingham import missingness as miss_mod
from b1_framingham import models as models_mod
from b1_framingham.config import VALID_IMPUTERS, VALID_MODELS, project_root, resolve_path
from b1_framingham.imputers import compute_imputation_errors
from b1_framingham.preprocessing import (
    build_preprocessor,
    get_numeric_scaler,
)
from b1_framingham.split import make_train_test_split
from b1_framingham.utils import (
    get_versions,
    local_timestamp,
    setup_logger,
)

MAIN_RESULT_COLUMNS = [
    "run_id",
    "experiment_type",
    "missing_pattern",
    "target_simulated_missing_rate",
    "actual_added_missing_rate_train",
    "actual_added_missing_rate_test",
    "actual_total_missing_rate_train",
    "actual_total_missing_rate_test",
    "n_masked_train",
    "n_masked_test",
    "mask_seed",
    "split_seed",
    "model_random_state",
    "imputer",
    "model",
    "roc_auc",
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "average_precision",
    "imputation_mae",
    "imputation_rmse",
    "fit_seconds",
    "predict_seconds",
    "status",
    "error_message",
    "n_train",
    "n_test",
    "model_n_iter",
    "fit_warnings",
    "imputer_warnings",
    "is_reused_baseline",
    "timestamp",
    "python_version",
    "scikit_learn_version",
]


def _append_row(csv_path: Path, row: dict[str, Any]) -> None:
    df = pd.DataFrame([row])
    df.to_csv(csv_path, mode="a", header=not csv_path.exists(), index=False, encoding="utf-8")


def _archive_if_exists(csv_path: Path) -> None:
    """重跑时归档旧结果而不是删除/覆盖用户可见的历史结果。"""
    if csv_path.exists():
        archive_dir = csv_path.parent / "archive"
        archive_dir.mkdir(parents=True, exist_ok=True)
        stamp = local_timestamp().replace(":", "").replace(" ", "_")
        csv_path.rename(archive_dir / f"{csv_path.stem}_{stamp}{csv_path.suffix}")


def _base_row(
    phase: str,
    pattern: str,
    rate: float,
    train_stats: dict,
    test_stats: dict,
    train_total: dict,
    test_total: dict,
    mask_seed: int,
    split_seed: int,
    model_seed: int,
) -> dict[str, Any]:
    return {
        "experiment_type": phase,
        "missing_pattern": pattern,
        "target_simulated_missing_rate": float(rate),
        "actual_added_missing_rate_train": train_stats["actual_added_rate"],
        "actual_added_missing_rate_test": test_stats["actual_added_rate"],
        "actual_total_missing_rate_train": train_total["total_missing_rate"],
        "actual_total_missing_rate_test": test_total["total_missing_rate"],
        "n_masked_train": train_stats["n_masked_actual"],
        "n_masked_test": test_stats["n_masked_actual"],
        "mask_seed": mask_seed,
        "split_seed": split_seed,
        "model_random_state": model_seed,
        "n_train": train_stats["n_total_cells"] // len(train_stats["per_column"]),
        "n_test": test_stats["n_total_cells"] // len(test_stats["per_column"]),
        "is_reused_baseline": False,
        "timestamp": local_timestamp(),
        **get_versions(),
    }


def run_main_experiment(config: dict, pilot: bool = True, mask_seed: int | None = None) -> dict[str, Any]:
    """主实验：MCAR 均匀随机缺失 × 3 插补 × 3 模型。"""
    exp = config["experiment"]
    seeds = [mask_seed] if mask_seed is not None else list(exp["pilot_mask_seeds" if pilot else "main_mask_seeds"])
    return run_experiment(
        config,
        phase="main",
        mask_seeds=seeds,
        rates=list(exp["main_missing_rates"]),
        patterns=[exp["main_pattern"]],
        pilot=pilot,
    )


def run_extension_experiment(config: dict, pilot: bool = True, mask_seed: int | None = None) -> dict[str, Any]:
    """扩展实验：相同新增缺失预算下 MCAR 与关键临床特征集中缺失对照。"""
    exp = config["experiment"]
    seeds = [mask_seed] if mask_seed is not None else list(exp["pilot_mask_seeds" if pilot else "extension_mask_seeds"])
    return run_experiment(
        config,
        phase="extension",
        mask_seeds=seeds,
        rates=list(exp["extension_missing_rates"]),
        patterns=list(exp["extension_patterns"]),
        pilot=pilot,
    )


def run_experiment(
    config: dict,
    phase: str,
    mask_seeds: list[int],
    rates: list[float],
    patterns: list[str],
    pilot: bool = True,
) -> dict[str, Any]:
    """统一实验执行器（主实验与扩展实验共用同一实现保证口径一致）。"""
    root = project_root(config)
    stamp = local_timestamp().replace(":", "").replace(" ", "_").replace("-", "")
    log_path = root / "outputs" / "logs" / f"{phase}_{'pilot' if pilot else 'formal'}_{stamp}.log"
    logger = setup_logger(f"b1.{phase}", log_path)

    csv_path = root / "outputs" / "tables" / (
        f"{phase}_pilot_results.csv" if pilot else f"{phase}_results.csv"
    )
    _archive_if_exists(csv_path)

    # ---------- 数据与划分（全实验共享，只做一次） ----------
    data_path = resolve_path(config, config["paths"]["data"])
    X, y = data_mod.load_dataset(data_path)
    split = make_train_test_split(
        X, y,
        test_size=config["split"]["test_size"],
        random_state=config["split"]["random_state"],
    )
    X_train, X_test = split["X_train"], split["X_test"]
    y_train, y_test = split["y_train"], split["y_test"]
    split_seed = config["split"]["random_state"]
    logger.info(
        "数据划分完成: train=%d(test+=%.4f) test=%d(test+=%.4f) split_seed=%d",
        split["summary"]["n_train"], split["summary"]["train_positive_rate"],
        split["summary"]["n_test"], split["summary"]["test_positive_rate"], split_seed,
    )

    cont = list(config["features"]["continuous"])
    cat = list(config["features"]["categorical"])
    key_cols = list(config["features"]["key_clinical"])
    if set(cont) | set(cat) != set(data_mod.FEATURE_COLS):
        raise ValueError("配置中的特征分组与数据模块的 15 特征清单不一致。")

    imputer_names = list(VALID_IMPUTERS)
    model_names = list(VALID_MODELS)
    threshold = float(config["metrics"]["threshold"])

    total = len(mask_seeds) * len(rates) * len(patterns) * len(imputer_names) * len(model_names)
    logger.info(
        "开始%s: phase=%s rates=%s patterns=%s seeds=%s 总组合数=%d",
        "Pilot" if pilot else "正式实验", phase, rates, patterns, mask_seeds, total,
    )

    results: list[dict[str, Any]] = []
    error_records: list[dict[str, Any]] = []
    imputation_error_records: list[dict[str, Any]] = []
    done = failed = 0
    t_start = time.perf_counter()

    # 模型随机状态固定（Word 方案 §5.1：model_seed=2026，不随 mask_seed 变化）
    model_seed = int(config["models"]["model_seed"])
    # 0% 基线复用缓存：首个 mask_seed 的 0% 结果行（数据不随 seed 变化）
    baseline_cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    first_seed = mask_seeds[0]

    for mask_seed in mask_seeds:
        for pattern in patterns:
            for rate in rates:
                # ---- 掩码：每个 (seed, pattern, rate) 生成一次并共享 ----
                train_mask, train_stats = miss_mod.make_missing_mask(
                    X_train, rate, pattern, mask_seed, key_cols=key_cols
                )
                test_mask, test_stats = miss_mod.make_missing_mask(
                    X_test, rate, pattern, mask_seed, key_cols=key_cols
                )
                X_train_m = miss_mod.apply_missing_mask(X_train, train_mask)
                X_test_m = miss_mod.apply_missing_mask(X_test, test_mask)
                train_total = miss_mod.summarize_missingness(X_train_m)
                test_total = miss_mod.summarize_missingness(X_test_m)

                base = _base_row(
                    phase, pattern, rate, train_stats, test_stats,
                    train_total, test_total, mask_seed, split_seed, model_seed,
                )
                logger.info(
                    "掩码 seed=%d pattern=%s rate=%.2f: train新增%d(实际%.4f) test新增%d(实际%.4f)",
                    mask_seed, pattern, rate,
                    train_stats["n_masked_actual"], train_stats["actual_added_rate"],
                    test_stats["n_masked_actual"], test_stats["actual_added_rate"],
                )

                # ---- 0% 基线复用（执行指南 §3.4）：数据与首个种子完全一致，直接复用 ----
                if float(rate) == 0.0 and mask_seed != first_seed:
                    n_reused = 0
                    for imputer_name in imputer_names:
                        for model_name in model_names:
                            key = (pattern, imputer_name, model_name)
                            src_row = baseline_cache.get(key)
                            if src_row is None:
                                raise RuntimeError(
                                    f"0% 基线缓存缺失: {key}；首个 mask_seed 必须先完整运行。"
                                )
                            row = dict(src_row)
                            row.update(
                                _run_id(phase, pattern, rate, mask_seed, imputer_name, model_name)
                            )
                            row["mask_seed"] = mask_seed
                            row["timestamp"] = local_timestamp()
                            row["is_reused_baseline"] = True
                            row = _conform(row)
                            results.append(row)
                            _append_row(csv_path, row)
                            done += 1
                            n_reused += 1
                    logger.info(
                        "0%% 基线复用 seed=%d pattern=%s: %d 行复用首个种子结果（is_reused_baseline=True，不计独立重复）",
                        mask_seed, pattern, n_reused,
                    )
                    continue

                # ---- 插补：每个 imputer 对所有模型共享同一份插补后的矩阵 ----
                for imputer_name in imputer_names:
                    imputer_warn_str = ""
                    imputer_params = config["imputers"][imputer_name]
                    try:
                        pre = build_preprocessor(
                            imputer_name, model_seed, cont, cat, imputer_params,
                            binary_cols=[c for c in cat if c != "education"],
                            education_col="education",
                        )
                        with warnings.catch_warnings(record=True) as wimp:
                            warnings.simplefilter("always")
                            pre.fit(X_train_m)
                            Z_train = pre.transform(X_train_m)
                            Z_test = pre.transform(X_test_m)
                        imputer_warn_msgs = sorted({str(w.message)[:200] for w in wimp})
                        imputer_warn_str = " | ".join(imputer_warn_msgs)[:500]
                        if imputer_warn_msgs:
                            logger.warning(
                                "插补警告 imputer=%s: %s",
                                imputer_name, " | ".join(imputer_warn_msgs)[:300],
                            )
                        n_nan = int(np.isnan(Z_train).sum() + np.isnan(Z_test).sum())
                        if n_nan:
                            raise RuntimeError(
                                f"预处理后残留 {n_nan} 个 NaN（train/test 拼接统计），"
                                "插补流水线未消尽缺失，终止该插补方法的全部模型组合。"
                            )

                        # ---- 插补误差：仅人为遮蔽的连续特征单元（测试集） ----
                        scaler = get_numeric_scaler(pre)
                        imputed_scaled = Z_test[:, : len(cont)]
                        imputed_raw = scaler.inverse_transform(imputed_scaled)
                        original_scaled = scaler.transform(X_test[cont].to_numpy(dtype=float))
                        err = compute_imputation_errors(
                            original_raw=X_test,
                            imputed_raw=pd.DataFrame(
                                imputed_raw, columns=cont, index=X_test.index
                            ),
                            original_scaled=original_scaled,
                            imputed_scaled=imputed_scaled,
                            mask_scaled=test_mask[cont].to_numpy(dtype=bool),
                            continuous_cols=cont,
                        )
                        imputation_mae = err["pooled"]["mae"]
                        imputation_rmse = err["pooled"]["rmse"]
                        # 插补误差与模型无关，仅按 (seed, pattern, rate, imputer) 记录一次
                        imputation_error_records.append(
                            {
                                "experiment_type": phase,
                                "missing_pattern": pattern,
                                "mask_seed": mask_seed,
                                "split_seed": split_seed,
                                "target_simulated_missing_rate": float(rate),
                                "imputer": imputer_name,
                                "feature": "ALL_POOLED_STD_SPACE",
                                "n_cells": err["pooled"]["n_cells"],
                                "mae": imputation_mae,
                                "rmse": imputation_rmse,
                            }
                        )
                        for col_name, fe in err["by_feature"].items():
                            imputation_error_records.append(
                                {
                                    "experiment_type": phase,
                                    "missing_pattern": pattern,
                                    "mask_seed": mask_seed,
                                    "split_seed": split_seed,
                                    "target_simulated_missing_rate": float(rate),
                                    "imputer": imputer_name,
                                    "feature": col_name,
                                    "n_cells": fe["n_cells"],
                                    "mae": fe["mae"],
                                    "rmse": fe["rmse"],
                                }
                            )
                    except Exception as exc:  # 单组合失败不中断批量任务
                        failed += 1
                        tb = traceback.format_exc()
                        logger.error("插补失败 imputer=%s: %s\n%s", imputer_name, exc, tb)
                        error_records.append(
                            {"phase": phase, "stage": "imputer", "imputer": imputer_name,
                             "mask_seed": mask_seed, "pattern": pattern, "rate": rate,
                             "error": str(exc), "traceback": tb}
                        )
                        for model_name in model_names:
                            row = {**base, **_run_id(phase, pattern, rate, mask_seed, imputer_name, model_name),
                                   "imputer": imputer_name, "model": model_name,
                                   "roc_auc": np.nan, "accuracy": np.nan,
                                   "balanced_accuracy": np.nan, "precision": np.nan,
                                   "recall": np.nan, "f1": np.nan, "average_precision": np.nan,
                                   "imputation_mae": np.nan, "imputation_rmse": np.nan,
                                   "fit_seconds": np.nan, "predict_seconds": np.nan,
                                   "status": "failed",
                                   "error_message": f"[imputer:{imputer_name}] {exc}"[:500],
                                   "model_n_iter": np.nan, "fit_warnings": "",
                                   "imputer_warnings": imputer_warn_str,
                                   "python_version": base.get("python_version", ""),
                                   "scikit_learn_version": base.get("scikit_learn_version", "")}
                            row = _conform(row)
                            if float(rate) == 0.0 and mask_seed == first_seed:
                                baseline_cache[(pattern, imputer_name, model_name)] = dict(row)
                            results.append(row)
                            _append_row(csv_path, row)
                            done += 1
                        continue

                    for model_name in model_names:
                        run_id = _run_id(phase, pattern, rate, mask_seed, imputer_name, model_name)
                        try:
                            model = models_mod.build_model(
                                model_name, model_seed, config["models"][model_name]
                            )
                            t0 = time.perf_counter()
                            with warnings.catch_warnings(record=True) as wlist:
                                warnings.simplefilter("always")
                                model.fit(Z_train, y_train)
                            fit_seconds = time.perf_counter() - t0
                            warn_msgs = sorted({str(w.message)[:200] for w in wlist})
                            if warn_msgs:
                                logger.warning(
                                    "模型训练警告 %s/%s rate=%.1f: %s",
                                    imputer_name, model_name, rate, " | ".join(warn_msgs)[:300],
                                )

                            t0 = time.perf_counter()
                            proba = model.predict_proba(Z_test)[:, 1]
                            pred = (proba >= threshold).astype(int)
                            predict_seconds = time.perf_counter() - t0

                            ev = metrics_mod.evaluate_classifier(y_test, pred, proba)
                            m = ev["metrics"]
                            n_iter = _extract_n_iter(model)

                            row = {**base, **run_id,
                                   "imputer": imputer_name, "model": model_name,
                                   "roc_auc": m["roc_auc"],
                                   "accuracy": m["accuracy"],
                                   "balanced_accuracy": m["balanced_accuracy"],
                                   "precision": m["precision"],
                                   "recall": m["recall"],
                                   "f1": m["f1"],
                                   "average_precision": m["average_precision"],
                                   "imputation_mae": imputation_mae,
                                   "imputation_rmse": imputation_rmse,
                                   "fit_seconds": fit_seconds,
                                   "predict_seconds": predict_seconds,
                                   "status": "success", "error_message": "",
                                   "model_n_iter": n_iter,
                                   "fit_warnings": " | ".join(warn_msgs)[:500],
                                   "imputer_warnings": imputer_warn_str,
                                   "python_version": base.get("python_version", ""),
                                   "scikit_learn_version": base.get("scikit_learn_version", "")}
                            row = _conform(row)
                            status_word = "success"
                        except Exception as exc:
                            failed += 1
                            tb = traceback.format_exc()
                            logger.error("模型失败 %s/%s: %s\n%s", imputer_name, model_name, exc, tb)
                            error_records.append(
                                {"phase": phase, "stage": "model", "imputer": imputer_name,
                                 "model": model_name, "mask_seed": mask_seed,
                                 "pattern": pattern, "rate": rate, "error": str(exc),
                                 "traceback": tb}
                            )
                            row = {**base, **run_id,
                                   "imputer": imputer_name, "model": model_name,
                                   "roc_auc": np.nan, "accuracy": np.nan,
                                   "balanced_accuracy": np.nan, "precision": np.nan,
                                   "recall": np.nan, "f1": np.nan, "average_precision": np.nan,
                                   "imputation_mae": np.nan, "imputation_rmse": np.nan,
                                   "fit_seconds": np.nan, "predict_seconds": np.nan,
                                   "status": "failed",
                                   "error_message": f"[model:{model_name}] {exc}"[:500],
                                   "model_n_iter": np.nan, "fit_warnings": "",
                                   "imputer_warnings": imputer_warn_str,
                                   "python_version": base.get("python_version", ""),
                                   "scikit_learn_version": base.get("scikit_learn_version", "")}
                            row = _conform(row)
                            status_word = "failed"

                        if float(rate) == 0.0 and mask_seed == first_seed:
                            baseline_cache[(pattern, imputer_name, model_name)] = dict(row)
                        results.append(row)
                        _append_row(csv_path, row)
                        done += 1
                        logger.info(
                            "进度 %d/%d (失败%d): %s rate=%.1f %s/%s -> %s",
                            done, total, failed, pattern, rate, imputer_name,
                            model_name, status_word,
                        )

    elapsed = time.perf_counter() - t_start
    logger.info("%s 完成: 共 %d 组, 成功 %d, 失败 %d, 用时 %.1fs, 结果: %s",
                "Pilot" if pilot else "正式实验", done, done - failed, failed, elapsed, csv_path)

    results_df = pd.DataFrame(results)
    if not results_df.empty:
        results_df = results_df[MAIN_RESULT_COLUMNS]

    return {
        "phase": phase,
        "pilot": pilot,
        "results_df": results_df,
        "csv_path": str(csv_path),
        "log_path": str(log_path),
        "error_records": error_records,
        "imputation_error_records": imputation_error_records,
        "total": done,
        "failed": failed,
        "elapsed_seconds": elapsed,
        "split_summary": split["summary"],
    }


def _run_id(phase: str, pattern: str, rate: float, seed: int, imputer: str, model: str) -> dict[str, str]:
    return {
        "run_id": f"{phase}_{pattern}_s{seed}_r{rate:.1f}_{imputer}_{model}",
    }


def _extract_n_iter(model) -> float:
    for attr in ("n_iter_",):
        v = getattr(model, attr, None)
        if v is not None:
            try:
                return int(np.ravel(v)[0])
            except Exception:
                return np.nan
    return np.nan


def _conform(row: dict[str, Any]) -> dict[str, Any]:
    """按 MAIN_RESULT_COLUMNS 顺序补齐/裁剪字段。"""
    out = {k: row.get(k, np.nan) for k in MAIN_RESULT_COLUMNS}
    return out


_SUMMARY_METRICS = ["roc_auc", "accuracy", "balanced_accuracy", "recall", "f1", "average_precision"]

_SUMMARY_FILENAMES = {
    "main": {"summary": "main_summary_by_rate.csv", "boundaries": "main_degradation_boundaries.csv"},
    "extension": {
        "summary": "extension_summary_by_pattern.csv",
        "boundaries": "extension_degradation_boundaries.csv",
    },
}


def _mean0(s: pd.Series) -> float:
    return float(np.nanmean(s)) if s.notna().any() else float("nan")


def _std0(s: pd.Series) -> float:
    """单次运行（Pilot 单种子）时标准差为 0；ddof=0 保证有限值。"""
    return float(np.nanstd(s.to_numpy(dtype=float), ddof=0))


def _suffixed(name: str, suffix: str) -> str:
    """给文件名主干插入后缀（正式实验产物与 Pilot 隔离，不互相覆盖）。"""
    if not suffix:
        return name
    stem, _, ext = name.rpartition(".")
    return f"{stem}{suffix}.{ext}"


def build_summary_tables(
    results_df: pd.DataFrame,
    imputation_error_records: list[dict[str, Any]],
    config: dict,
    phases: tuple[str, ...] = ("main", "extension"),
    name_suffix: str = "",
) -> dict[str, str]:
    """从原始结果构建规定的 4 类汇总表（全部由真实结果计算，不手填）。"""
    root = project_root(config)
    tables_dir = root / "outputs" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    out_paths: dict[str, str] = {}

    for phase in phases:
        if results_df is None or results_df.empty:
            continue
        sub = results_df[(results_df["experiment_type"] == phase) & (results_df["status"] == "success")]
        if sub.empty:
            continue
        # 0% 基线在多种子模式下仅首个 mask_seed 实际训练，其余行是复用副本。
        # 协议 §4.3 明确复用行“不计独立重复”：汇总统计与断崖方向校验只用独立运行。
        reuse_flag = sub.get("is_reused_baseline", pd.Series(False, index=sub.index))
        if reuse_flag.dtype == object:
            reuse_flag = reuse_flag.astype(str).str.strip().str.lower().isin({"true", "1"})
        stat_sub = sub[~reuse_flag.astype(bool)]
        if stat_sub.empty:
            stat_sub = sub
        names = {k: _suffixed(v, name_suffix) for k, v in _SUMMARY_FILENAMES[phase].items()}

        # ---- 按缺失率/模式汇总均值±标准差 ----
        rows = []
        for keys, g in stat_sub.groupby(
            ["missing_pattern", "imputer", "model", "target_simulated_missing_rate"],
            dropna=False,
        ):
            row = {
                "missing_pattern": keys[0],
                "imputer": keys[1],
                "model": keys[2],
                "target_simulated_missing_rate": float(keys[3]),
                "n_runs": int(len(g)),
            }
            for m in _SUMMARY_METRICS:
                row[f"{m}_mean"] = _mean0(g[m])
                row[f"{m}_std"] = _std0(g[m])
            rows.append(row)
        summary_df = pd.DataFrame(rows).sort_values(
            ["missing_pattern", "imputer", "model", "target_simulated_missing_rate"]
        )
        summary_path = tables_dir / names["summary"]
        summary_df.to_csv(summary_path, index=False, encoding="utf-8")
        out_paths[names["summary"]] = str(summary_path)

        # ---- 退化起点与断崖候选区间（按 模型×插补×模式 的均值曲线判定） ----
        drop_thr = float(config["metrics"]["degradation_drop"])
        rebound = float(config["metrics"]["rebound_tolerance"])
        boundary_rows = []
        # 主实验（>=2 个 mask_seed）按 Word 方案 Table 13 追加"同方向下降比例 >= 0.8"校验；
        # 扩展实验 3 个种子无法满足 4/5，方向校验仅用于主实验（Word 方案原文口径）。
        repeat_aucs = None
        if phase == "main":
            piv = stat_sub.pivot_table(
                index="target_simulated_missing_rate",
                columns="mask_seed",
                values="roc_auc",
                aggfunc="mean",
            )
            if piv.shape[1] >= 2:
                # 逐缺失率收集可用（未失败、非复用）的种子结果；0% 只有 1 条独立运行，
                # 其相邻梯度在 detect_degradation_boundary 中会自动跳过方向校验。
                repeat_aucs = {}
                for r in piv.index:
                    vals = [float(v) for v in piv.loc[r].tolist() if pd.notna(v)]
                    if vals:
                        repeat_aucs[float(r)] = vals
        for keys, g in stat_sub.groupby(["missing_pattern", "imputer", "model"], dropna=False):
            curve = (
                g.groupby("target_simulated_missing_rate")["roc_auc"]
                .mean()
                .reset_index()
                .rename(columns={"roc_auc": "roc_auc_mean"})
            )
            det = metrics_mod.detect_degradation_boundary(
                curve, drop_threshold=drop_thr, rebound_tolerance=rebound,
                repeat_aucs=repeat_aucs,
            )
            cliff_str = "; ".join(
                f"[{c['rate_from']:.1f}->{c['rate_to']:.1f}] drop={c['drop']:.4f} "
                f"rebound={'NA' if c['next_rebound'] is None else format(c['next_rebound'], '.4f')}"
                + (
                    f" dir={c['direction_count']}/{c['n_repeats']}"
                    if c.get("direction_count") is not None
                    else ""
                )
                for c in det["cliff_candidates"]
            )
            boundary_rows.append(
                {
                    "missing_pattern": keys[0],
                    "imputer": keys[1],
                    "model": keys[2],
                    "baseline_auc": det["baseline_auc"],
                    "baseline_note": det["baseline_note"],
                    "degradation_start_rate": det["degradation_start_rate"],
                    "n_cliff_candidates": len(det["cliff_candidates"]),
                    "cliff_candidates": cliff_str,
                    "criterion_note": det["note"],
                }
            )
        boundary_df = pd.DataFrame(boundary_rows).sort_values(
            ["missing_pattern", "imputer", "model"]
        )
        boundary_path = tables_dir / names["boundaries"]
        boundary_df.to_csv(boundary_path, index=False, encoding="utf-8")
        out_paths[names["boundaries"]] = str(boundary_path)

    # ---- 插补误差汇总（标准化空间汇总 + 逐特征原始量纲） ----
    if imputation_error_records:
        err_df = pd.DataFrame(imputation_error_records).sort_values(
            ["missing_pattern", "imputer", "target_simulated_missing_rate", "feature"]
        )
        err_path = tables_dir / _suffixed("imputation_error_summary.csv", name_suffix)
        err_df.to_csv(err_path, index=False, encoding="utf-8")
        out_paths["imputation_error_summary.csv"] = str(err_path)

    return out_paths

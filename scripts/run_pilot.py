"""单种子完整 Pilot 入口（默认）与正式多种子实验入口（--formal）。

用法:
    # Pilot（默认）：mask_seed=42 单种子，主 90 组 + 扩展 72 组 = 162 组
    python scripts/run_pilot.py --config config/experiment.yaml --seed 42 [--phase both]

    # 正式实验：主 5 种子 450 组 + 扩展 3 种子 216 组 = 666 组（0% 基线按协议复用）
    # 正式结果/汇总/图表/摘要均带 _formal 后缀，与 Pilot 产物完全隔离
    python scripts/run_pilot.py --config config/experiment.yaml --formal [--phase both]

产出（Pilot）:
- outputs/tables/main_pilot_results.csv、extension_pilot_results.csv
- outputs/tables/{main_summary_by_rate, main_degradation_boundaries,
  extension_summary_by_pattern, extension_degradation_boundaries,
  imputation_error_summary}.csv
- outputs/figures/03–07 规定图表
- outputs/reports/environment.txt、pilot_run_summary.json
- outputs/logs/*.log
正式模式（--formal）: 上述文件名改为 *_results.csv 与 *_formal.csv/png/json。

注意：--formal 须由项目负责人检查 Pilot 后明确授权执行。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd  # noqa: E402

from b1_framingham import plotting  # noqa: E402
from b1_framingham.config import VALID_IMPUTERS, VALID_MODELS, load_config, project_root  # noqa: E402
from b1_framingham.experiment import (
    build_summary_tables,
    run_extension_experiment,
    run_main_experiment,
)  # noqa: E402
from b1_framingham.utils import dump_json, get_versions, local_timestamp, sha256_of_file  # noqa: E402


def write_environment_report(root: Path, cfg: dict) -> Path:
    versions = get_versions()
    try:
        pip_freeze = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, timeout=120
        ).stdout
    except Exception as exc:
        pip_freeze = f"pip freeze 获取失败: {exc}"
    data_path = project_root(cfg) / cfg["paths"]["data"]
    lines = [
        "B1-Framingham 运行环境记录",
        "=" * 40,
        f"生成时间: {local_timestamp()}",
        f"Python: {versions['python_version']}",
        f"Platform: {versions['platform']}",
        f"numpy: {versions['numpy_version']}",
        f"pandas: {versions['pandas_version']}",
        f"scikit-learn: {versions['scikit_learn_version']}",
        f"matplotlib: {versions['matplotlib_version']}",
        f"b1-framingham: {versions['b1_framingham_version']}",
        f"数据文件: {data_path}",
        f"数据 SHA-256: {sha256_of_file(data_path) if data_path.is_file() else 'N/A'}",
        "",
        "pip freeze:",
        pip_freeze,
    ]
    path = root / "outputs" / "reports" / "environment.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Pilot（默认单种子 162 组）/ 正式实验（--formal，666 组）")
    parser.add_argument("--config", default=None)
    parser.add_argument("--seed", type=int, default=42, help="Pilot 缺失掩码种子（默认 42）")
    parser.add_argument("--phase", choices=["both", "main", "extension"], default="both")
    parser.add_argument(
        "--formal", action="store_true",
        help="运行正式多种子实验（主 [42-46] 450 组 + 扩展 [52-54] 216 组）；"
             "结果带 _formal 后缀与 Pilot 隔离。须项目负责人授权。",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = project_root(cfg)
    for d in ("outputs/tables", "outputs/figures", "outputs/reports", "outputs/logs"):
        (root / d).mkdir(parents=True, exist_ok=True)

    mode = "formal" if args.formal else "pilot"
    suffix = "_formal" if args.formal else ""
    print(f"[{mode}] 配置: {cfg['_config_path']}")
    if args.formal:
        print(f"[formal] 正式多种子实验: 主种子 {cfg['experiment']['main_mask_seeds']}, "
              f"扩展种子 {cfg['experiment']['extension_mask_seeds']}, model_seed={cfg['models']['model_seed']}")
    else:
        print(f"[{mode}] mask_seed={args.seed}, phase={args.phase}")

    env_path = write_environment_report(root, cfg)
    print(f"[{mode}] 环境记录: {env_path}")

    results_frames: list[pd.DataFrame] = []
    error_records: list[dict] = []
    err_records: list[dict] = []
    run_infos: dict[str, dict] = {}

    if args.phase in ("both", "main"):
        info = run_main_experiment(cfg, pilot=not args.formal,
                                   mask_seed=None if args.formal else args.seed)
        run_infos["main"] = {k: v for k, v in info.items() if k != "results_df"}
        results_frames.append(info["results_df"])
        error_records += info["error_records"]
        err_records += info["imputation_error_records"]
        print(f"[{mode}] 主实验完成: 共 {info['total']} 组, 失败 {info['failed']}, "
              f"用时 {info['elapsed_seconds']:.1f}s -> {info['csv_path']}")

    if args.phase in ("both", "extension"):
        info = run_extension_experiment(cfg, pilot=not args.formal,
                                        mask_seed=None if args.formal else args.seed)
        run_infos["extension"] = {k: v for k, v in info.items() if k != "results_df"}
        results_frames.append(info["results_df"])
        error_records += info["error_records"]
        err_records += info["imputation_error_records"]
        print(f"[{mode}] 扩展实验完成: 共 {info['total']} 组, 失败 {info['failed']}, "
              f"用时 {info['elapsed_seconds']:.1f}s -> {info['csv_path']}")

    results_df = pd.concat(results_frames, ignore_index=True) if results_frames else pd.DataFrame()

    # ---- 汇总表（正式模式带 _formal 后缀，与 Pilot 产物隔离） ----
    summary_paths = build_summary_tables(results_df, err_records, cfg,
                                         phases=("main", "extension"), name_suffix=suffix)
    for name, p in summary_paths.items():
        print(f"[{mode}] 汇总表: {name} -> {p}")

    # ---- 图表（5 类规定图；正式模式带 _formal 后缀） ----
    figures_dir = root / "outputs" / "figures"
    figure_paths: dict[str, str] = {}
    try:
        figure_paths["03_main_auc_by_model_imputer"] = plotting.plot_metric_curves(
            results_df, "roc_auc", figures_dir / f"03_main_auc_by_model_imputer{suffix}.png", phase="main"
        )
        figure_paths["04_main_accuracy_curves"] = plotting.plot_metric_curves(
            results_df, "accuracy", figures_dir / f"04_main_accuracy_curves{suffix}.png", phase="main"
        )
        figure_paths["05_main_balanced_accuracy_curves"] = plotting.plot_metric_curves(
            results_df, "balanced_accuracy", figures_dir / f"05_main_balanced_accuracy_curves{suffix}.png", phase="main"
        )
        figure_paths["06_extension_auc_pattern_comparison"] = plotting.plot_metric_curves(
            results_df, "roc_auc", figures_dir / f"06_extension_auc_pattern_comparison{suffix}.png",
            phase="extension", title_extra="same added-missing-cell budget",
        )
        err_df = pd.DataFrame(err_records)
        figure_paths["07_imputation_error_curves"] = plotting.plot_imputation_error_curves(
            err_df, figures_dir / f"07_imputation_error_curves{suffix}.png"
        )
        for k, v in figure_paths.items():
            print(f"[{mode}] 图表: {k} -> {v}")
    except Exception as exc:
        print(f"[{mode}][警告] 图表生成出现问题: {exc}")

    # ---- 运行摘要 JSON ----
    n_success = int((results_df["status"] == "success").sum()) if not results_df.empty else 0
    n_failed = int((results_df["status"] == "failed").sum()) if not results_df.empty else 0
    # 计划组合数按当前配置动态计算（主实验含 0% 基线；0% 仅首个种子实际训练，其余复用）
    n_cell = len(VALID_IMPUTERS) * len(VALID_MODELS)
    if args.formal:
        n_main_seeds = len(cfg["experiment"]["main_mask_seeds"])
        n_ext_seeds = len(cfg["experiment"]["extension_mask_seeds"])
    else:
        n_main_seeds = n_ext_seeds = len(cfg["experiment"]["pilot_mask_seeds"])
    expected_main = len(cfg["experiment"]["main_missing_rates"]) * n_cell * n_main_seeds
    expected_ext = (
        len(cfg["experiment"]["extension_missing_rates"])
        * len(cfg["experiment"]["extension_patterns"])
        * n_cell
        * n_ext_seeds
    )
    expected = {"both": expected_main + expected_ext, "main": expected_main,
                "extension": expected_ext}[args.phase]
    run_summary = {
        "timestamp": local_timestamp(),
        "mask_seed": None if args.formal else args.seed,
        "phase": args.phase,
        "mode": mode,
        "pilot": not args.formal,
        "total_combinations": int(len(results_df)),
        "success": n_success,
        "failed": n_failed,
        "expected": expected,
        "split_summary": run_infos.get("main", run_infos.get("extension", {})).get("split_summary"),
        "results_csv": {
            "main": run_infos.get("main", {}).get("csv_path"),
            "extension": run_infos.get("extension", {}).get("csv_path"),
        },
        "logs": {
            "main": run_infos.get("main", {}).get("log_path"),
            "extension": run_infos.get("extension", {}).get("log_path"),
        },
        "summary_tables": summary_paths,
        "figures": figure_paths,
        "environment_report": str(env_path),
        "failures": [
            {k: e[k] for k in e if k != "traceback"} for e in error_records
        ],
        "note": (
            "正式多种子实验结果（--formal），汇总带 _formal 后缀，与 Pilot 产物隔离。"
            if args.formal
            else "Pilot 仅验证方案可执行；单种子结果不作为最终科学结论；正式多种子实验用 --formal 运行。"
        ),
    }
    summary_json = root / "outputs" / "reports" / f"{mode}_run_summary.json"
    dump_json(run_summary, summary_json)
    print(f"[{mode}] 运行摘要: {summary_json}")

    print(f"\n[{mode}] ===== {'正式实验' if args.formal else 'Pilot'} 汇总 =====")
    print(f"  组合总数: {len(results_df)}（预期 {run_summary['expected']}），成功 {n_success}，失败 {n_failed}")
    if n_failed:
        print("  失败明细（详见日志与 pilot_run_summary.json）:")
        for e in error_records[:20]:
            print(f"    - phase={e['phase']} stage={e['stage']} "
                  f"seed={e.get('mask_seed')} rate={e.get('rate')} "
                  f"imputer={e.get('imputer')} model={e.get('model', '')}: {e['error'][:160]}")
        return 1
    print(
        "  全部组合成功。下一步：由项目负责人检查 Pilot 结果后决定是否以 --formal 启动正式多种子实验。"
        if not args.formal
        else "  正式实验全部成功。可进行统一分析与报告撰写。"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

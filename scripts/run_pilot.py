"""单种子完整 Pilot 入口：主实验 90 组 + 扩展实验 90 组 = 180 组。

用法:
    python scripts/run_pilot.py --config config/experiment.yaml --seed 42 [--phase both]

产出:
- outputs/tables/main_pilot_results.csv、extension_pilot_results.csv
- outputs/tables/{main_summary_by_rate, main_degradation_boundaries,
  extension_summary_by_pattern, extension_degradation_boundaries,
  imputation_error_summary}.csv
- outputs/figures/03–07 规定图表
- outputs/reports/environment.txt、pilot_run_summary.json
- outputs/logs/*.log

注意：本脚本只运行 Pilot；正式多种子实验须由项目负责人检查 Pilot 后明确授权。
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
    parser = argparse.ArgumentParser(description="单种子完整 Pilot（180 组）")
    parser.add_argument("--config", default=None)
    parser.add_argument("--seed", type=int, default=42, help="Pilot 缺失掩码种子（默认 42）")
    parser.add_argument("--phase", choices=["both", "main", "extension"], default="both")
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = project_root(cfg)
    for d in ("outputs/tables", "outputs/figures", "outputs/reports", "outputs/logs"):
        (root / d).mkdir(parents=True, exist_ok=True)

    print(f"[pilot] 配置: {cfg['_config_path']}")
    print(f"[pilot] mask_seed={args.seed}, phase={args.phase}")

    env_path = write_environment_report(root, cfg)
    print(f"[pilot] 环境记录: {env_path}")

    results_frames: list[pd.DataFrame] = []
    error_records: list[dict] = []
    err_records: list[dict] = []
    run_infos: dict[str, dict] = {}

    if args.phase in ("both", "main"):
        info = run_main_experiment(cfg, pilot=True, mask_seed=args.seed)
        run_infos["main"] = {k: v for k, v in info.items() if k != "results_df"}
        results_frames.append(info["results_df"])
        error_records += info["error_records"]
        err_records += info["imputation_error_records"]
        print(f"[pilot] 主实验完成: 共 {info['total']} 组, 失败 {info['failed']}, "
              f"用时 {info['elapsed_seconds']:.1f}s -> {info['csv_path']}")

    if args.phase in ("both", "extension"):
        info = run_extension_experiment(cfg, pilot=True, mask_seed=args.seed)
        run_infos["extension"] = {k: v for k, v in info.items() if k != "results_df"}
        results_frames.append(info["results_df"])
        error_records += info["error_records"]
        err_records += info["imputation_error_records"]
        print(f"[pilot] 扩展实验完成: 共 {info['total']} 组, 失败 {info['failed']}, "
              f"用时 {info['elapsed_seconds']:.1f}s -> {info['csv_path']}")

    results_df = pd.concat(results_frames, ignore_index=True) if results_frames else pd.DataFrame()

    # ---- 汇总表 ----
    summary_paths = build_summary_tables(results_df, err_records, cfg, phases=("main", "extension"))
    for name, p in summary_paths.items():
        print(f"[pilot] 汇总表: {name} -> {p}")

    # ---- 图表（5 类规定图） ----
    figures_dir = root / "outputs" / "figures"
    figure_paths: dict[str, str] = {}
    try:
        figure_paths["03_main_auc_by_model_imputer"] = plotting.plot_metric_curves(
            results_df, "roc_auc", figures_dir / "03_main_auc_by_model_imputer.png", phase="main"
        )
        figure_paths["04_main_accuracy_curves"] = plotting.plot_metric_curves(
            results_df, "accuracy", figures_dir / "04_main_accuracy_curves.png", phase="main"
        )
        figure_paths["05_main_balanced_accuracy_curves"] = plotting.plot_metric_curves(
            results_df, "balanced_accuracy", figures_dir / "05_main_balanced_accuracy_curves.png", phase="main"
        )
        figure_paths["06_extension_auc_pattern_comparison"] = plotting.plot_metric_curves(
            results_df, "roc_auc", figures_dir / "06_extension_auc_pattern_comparison.png",
            phase="extension", title_extra="same added-missing-cell budget",
        )
        err_df = pd.DataFrame(err_records)
        figure_paths["07_imputation_error_curves"] = plotting.plot_imputation_error_curves(
            err_df, figures_dir / "07_imputation_error_curves.png"
        )
        for k, v in figure_paths.items():
            print(f"[pilot] 图表: {k} -> {v}")
    except Exception as exc:
        print(f"[pilot][警告] 图表生成出现问题: {exc}")

    # ---- 运行摘要 JSON ----
    n_success = int((results_df["status"] == "success").sum()) if not results_df.empty else 0
    n_failed = int((results_df["status"] == "failed").sum()) if not results_df.empty else 0
    # 计划组合数按当前配置动态计算（主实验含 0% 基线；0% 仅首个种子实际训练）
    n_cell = len(VALID_IMPUTERS) * len(VALID_MODELS)
    n_pilot_seeds = len(cfg["experiment"]["pilot_mask_seeds"])
    expected_main = len(cfg["experiment"]["main_missing_rates"]) * n_cell * n_pilot_seeds
    expected_ext = (
        len(cfg["experiment"]["extension_missing_rates"])
        * len(cfg["experiment"]["extension_patterns"])
        * n_cell
        * n_pilot_seeds
    )
    expected = {"both": expected_main + expected_ext, "main": expected_main,
                "extension": expected_ext}[args.phase]
    run_summary = {
        "timestamp": local_timestamp(),
        "mask_seed": args.seed,
        "phase": args.phase,
        "pilot": True,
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
        "note": "Pilot 仅验证方案可执行；单种子结果不作为最终科学结论；正式多种子实验需用户授权。",
    }
    summary_json = root / "outputs" / "reports" / "pilot_run_summary.json"
    dump_json(run_summary, summary_json)
    print(f"[pilot] 运行摘要: {summary_json}")

    print("\n[pilot] ===== Pilot 汇总 =====")
    print(f"  组合总数: {len(results_df)}（预期 {run_summary['expected']}），成功 {n_success}，失败 {n_failed}")
    if n_failed:
        print("  失败明细（详见日志与 pilot_run_summary.json）:")
        for e in error_records[:20]:
            print(f"    - phase={e['phase']} stage={e['stage']} "
                  f"seed={e.get('mask_seed')} rate={e.get('rate')} "
                  f"imputer={e.get('imputer')} model={e.get('model', '')}: {e['error'][:160]}")
        return 1
    print("  全部组合成功。下一步：由项目负责人检查 Pilot 结果后决定是否启动正式多种子实验。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

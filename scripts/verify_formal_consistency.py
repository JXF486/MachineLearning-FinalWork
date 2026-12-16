"""正式实验结果与报告数字的一致性核验（2026-12-16）。

用途：在报告/结果更新后快速确认关键事实未被破坏。只读，不修改任何产物。
运行：python scripts/verify_formal_consistency.py
退出码：0 = 全部通过；1 = 有失败项（逐项打印）。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
REPORTS = ROOT / "outputs" / "reports"
REPORT_MD = ROOT / "docs" / "report" / "report_v0.1.md"


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    checks: list[tuple[str, bool, str]] = []

    def ck(name: str, cond: bool, detail: str = "") -> None:
        checks.append((name, bool(cond), detail))

    main_df = pd.read_csv(TABLES / "main_results.csv")
    ext_df = pd.read_csv(TABLES / "extension_results.csv")
    summary = pd.read_csv(TABLES / "main_summary_by_rate_formal.csv")
    err = pd.read_csv(TABLES / "imputation_error_summary_formal.csv")
    bounds = pd.read_csv(TABLES / "main_degradation_boundaries_formal.csv")
    ext_sum = pd.read_csv(TABLES / "extension_summary_by_pattern_formal.csv")
    run_summary = json.loads((REPORTS / "formal_run_summary.json").read_text(encoding="utf-8"))
    report = REPORT_MD.read_text(encoding="utf-8")

    # 1. 规模与状态
    ck("main_results 450 行", len(main_df) == 450, str(len(main_df)))
    ck("extension_results 216 行", len(ext_df) == 216, str(len(ext_df)))
    ck("全部 success", (main_df.status == "success").all() and (ext_df.status == "success").all())
    ck("运行摘要 666/666/0", run_summary["success"] == 666 and run_summary["failed"] == 0
       and run_summary["expected"] == 666)

    # 2. 0% 基线复用
    ck("is_reused_baseline 合计 36", int(main_df.is_reused_baseline.sum()) == 36,
       str(int(main_df.is_reused_baseline.sum())))

    # 3. 关键 AUC（与报告表格一致）
    def auc(imputer: str, model: str, rate: float) -> float:
        row = summary[(summary.imputer == imputer) & (summary.model == model)
                      & (summary.target_simulated_missing_rate == rate)]
        return float(row.roc_auc_mean.iloc[0])

    ck("LR×iterative 90% AUC=0.5472", abs(auc("iterative", "logistic_regression", 0.9) - 0.5472) < 1e-4)
    ck("RF×median 90% AUC=0.5284", abs(auc("median_mode", "random_forest", 0.9) - 0.5284) < 1e-4)
    ck("LR×median 90% AUC=0.5533", abs(auc("median_mode", "logistic_regression", 0.9) - 0.5533) < 1e-4)

    # 4. 插补误差（90% 档，标准化空间 pooled）
    pooled = err[(err.experiment_type == "main") & (err.feature == "ALL_POOLED_STD_SPACE")
                 & (err.target_simulated_missing_rate == 0.9)].groupby("imputer").mae.mean()
    ck("iterative MAE 90%=0.7536", round(float(pooled["iterative"]), 4) == 0.7536,
       str(round(float(pooled["iterative"]), 4)))
    ck("median MAE 90%=2.2500", round(float(pooled["median_mode"]), 4) == 2.25,
       str(round(float(pooled["median_mode"]), 4)))

    # 5. 扩展实验差值（MCAR − 集中，三插补平均）
    piv = ext_sum.pivot_table(index=["model", "imputer", "target_simulated_missing_rate"],
                              columns="missing_pattern", values="roc_auc_mean")
    diff = piv["mcar_all_features"] - piv["concentrated_key_features"]
    ck("扩展 LR 平均差=-0.0111", round(float(diff.loc["logistic_regression"].mean()), 4) == -0.0111)
    ck("扩展 RF 平均差=-0.0030", round(float(diff.loc["random_forest"].mean()), 4) == -0.0030)

    # 6. 断崖候选
    knn_mlp = bounds[(bounds.imputer == "knn") & (bounds.model == "mlp")].cliff_candidates.iloc[0]
    med_mlp = bounds[(bounds.imputer == "median_mode") & (bounds.model == "mlp")].cliff_candidates.iloc[0]
    ck("knn×MLP 断崖 0.0810 / 4-of-5", "0.0810" in knn_mlp and "4/5" in knn_mlp, knn_mlp)
    ck("median×MLP 断崖 0.0892 / 4-of-5", "0.0892" in med_mlp and "4/5" in med_mlp, med_mlp)
    non_mlp = bounds[bounds.model != "mlp"]
    ck("LR/RF 无断崖候选", int(non_mlp.n_cliff_candidates.sum()) == 0,
       str(int(non_mlp.n_cliff_candidates.sum())))

    # 7. 报告结构、引用与图
    for heading in ("一、简介", "二、数据集与预处理", "三、算法介绍", "四、实验设计",
                    "五、实验结果与分析", "六、总结与展望", "参考文献", "个人贡献说明"):
        ck(f"报告含「{heading}」", heading in report)
    ck("参考文献 8 篇", len(re.findall(r"^\[\d+\]", report, re.M)) == 8)
    fig_links = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", report)
    ck("报告嵌入 7 张图", len(fig_links) == 7, str(len(fig_links)))
    missing = [p for p in fig_links if not (REPORT_MD.parent / p).resolve().exists()]
    ck("图片路径全部存在", not missing, "; ".join(missing))

    # 8. 报告关键数字与 CSV 对账（防止正文与表脱节）
    for value in ("0.5472", "0.5284", "0.5533", "2.2500", "0.7536", "−0.0111", "−0.0030",
                  "0.0810", "0.0892", "3,392", "848", "15.19%", "81 行"):
        ck(f"报告含关键值 {value}", value in report)

    failed = [c for c in checks if not c[1]]
    for name, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail and not ok else ""))
    print(f"\n合计 {len(checks)} 项，通过 {len(checks) - len(failed)}，失败 {len(failed)}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())

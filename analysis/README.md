# analysis/ —— 探索性分析（非正式结果）

本目录存放成员 C 的**探索性**插补误差分析，不属于正式实验流水线。正式结果一律以
`outputs/tables/` 下的文件为准。

## 1. 与正式流水线的关系

| 项目 | 正式流水线 | 本目录 |
|---|---|---|
| 入口 | `python scripts/run_pilot.py` | `python analysis/run_imputation_error_experiment.py` |
| 误差表 | `outputs/tables/imputation_error_summary.csv` | `analysis/imputation_error_summary_5seed.csv` |
| 掩码种子 | Pilot 1 个 / 正式主实验 5 个 | 固定 5 个（默认 42–46），仅 MCAR |
| 用途 | 报告与结论的唯一依据 | 检查误差排序在不同掩码种子下是否稳定 |

**本目录的任何数字都不得作为正式实验结论引用。**

## 2. 文件

| 文件 | 内容 |
|---|---|
| `run_imputation_error_experiment.py` | 5 种子 × 10 缺失率 × 3 插补的误差计算（复用正式包的 split/mask/preprocessor/error 函数） |
| `imputation_error_summary_5seed.csv` | 逐特征 + `__ALL__` 汇总（1350 行） |
| `plot_imputation_compare.py` | 由图 1（误差）、图 2（AUC）、图 3（双证据链） |
| `figures/c01–c03_*.png` | 上述三张图 |

## 3. 复现

在仓库根目录：

```bash
python analysis/run_imputation_error_experiment.py
python analysis/plot_imputation_compare.py \
  --errors analysis/imputation_error_summary_5seed.csv \
  --results outputs/tables/main_pilot_results.csv \
  --out-dir analysis/figures
```

## 4. 2026-12-13 集成时做的修正（重要）

成员 C 最初上传的独立实现与正式包有三处口径差异，集成时已统一：

1. **median_mode 的处理顺序**：原实现对所有方法都“先标准化后插补”；正式协议是
   `SimpleImputer(median) → 标准化`（protocol §5）。顺序不同会改变标准化尺度，
   从而改变标准化空间的误差——这是原分析“迭代在 0.4 起被中位数反超”这一结论的主要来源。
   按正式口径重算后，**迭代插补在 0.1–0.9 全部缺失率上误差最低**，与
   `outputs/tables/imputation_error_summary.csv` 一致。
2. **掩码**：原实现测试集用 `seed+1000`、按率独立 `rng.choice`；现改用正式
   `make_missing_mask`（训练/测试同 seed、逐率嵌套、预算口径一致）。
3. **随机种子**：原实现插补器 `random_state=mask_seed`；现固定 `model_seed=2026`（decision_log #14）。

因此 `docs/report_sections/成员C_插补方法报告部分.docx` 的 5.C.1 数值与结论需由成员 C
按正式表更新；在更新前，以 `outputs/tables/imputation_error_summary.csv` 为准。
（2026-12-15 成员 C 已完成更新，5.C.3 也已用扩展表填实；本目录继续保留为探索性记录。）

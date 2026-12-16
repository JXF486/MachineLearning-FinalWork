# B1-Framingham 三成员文件归属与学习分区

> 依据《B1_机器学习结课项目实施方案.docx》§6 三人分工制定。
> 归属 = 该文件的**主讲人/第一责任人**（负责能逐行讲解、维护与答辩问答）；
> 归属不等于独占——所有成员都应通读全流程，负责人（A）对集成质量负最终责任。

## 1. 文件归属总表

| 成员 | 源码（src/b1_framingham/） | 脚本（scripts/） | 测试（tests/） | 数据/文档/产出 |
|---|---|---|---|---|
| **A** 项目负责人 40% | `models.py`、`metrics.py`、`experiment.py`、`config.py`、`utils.py`、`plotting.py`、`split.py`(集成口径) | `run_pilot.py`、`run_smoke_test.py`、`verify_formal_consistency.py` | `test_models.py`、`test_config.py`、`test_pipeline.py`、`conftest.py` | `config/experiment.yaml`、`README.md`、`docs/experiment_protocol.md`、`docs/decision_log.md`、`docs/merge_review_*.md`、`outputs/tables/main_*.csv`、`docs/pilot_validation_report.md`、`docs/formal_results_analysis.md`、`docs/report/` |
| **B** 数据与缺失机制 30% | `data.py`、`split.py`、`missingness.py` | `download_data.py`、`inspect_dataset.py`、`analyze_missingness.py` | `test_data.py`、`test_missingness.py` | `data/raw/`(SOURCE.md+CSV)、`docs/data_dictionary.md`、`outputs/reports/dataset_audit.*`、`outputs/figures/01、02`、`outputs/tables/eda/`、`outputs/figures/eda/`、`notebooks/01_data_exploration.ipynb`、`docs/report_sections/member_b_report_section.md` |
| **C** 插补方法 30% | `imputers.py`、`preprocessing.py` | （随 A 学习 run_pilot 中插补分支） | `test_imputers.py` | `outputs/tables/imputation_error_summary.csv`、`outputs/figures/07`、`analysis/`（探索性误差分析，非正式结果）、`docs/report_sections/成员C_插补方法报告部分.docx`、插补算法说明与参数验证记录 |

## 2. 跨界共有文件（共同维护，改动需三方知会）

| 文件 | 为什么共有 |
|---|---|
| `config/experiment.yaml` | 三方参数的唯一来源：B 看缺失率/种子，C 看插补参数，A 看模型/指标；改动必须记入 `docs/decision_log.md` |
| `outputs/tables/main_pilot_results.csv` 等结果表 | A 生成，B/C 用于各自分析；字段含义见 `experiment.py::MAIN_RESULT_COLUMNS` |
| `docs/decision_log.md` | 任何口径调整的唯一记录入口 |

## 3. 数据流与归属关系（谁产出→谁消费）

```text
B: download_data → load_dataset → make_train_test_split
B: make_missing_mask / apply_missing_mask        （掩码，三种插补×三模型共享）
        ↓ X_train_m / X_test_m / mask
C: build_preprocessor(median_mode|knn|iterative) （仅训练集 fit）
C: compute_imputation_errors                     （仅人为遮蔽的连续单元）
        ↓ Z_train / Z_test / 插补误差
A: build_model(LR|RF|MLP) → evaluate_classifier  （7 指标 + 断崖判定）
A: run_experiment（调度）→ build_summary_tables → plotting
        ↓ 结果 CSV / 汇总表 / 图表
全组：报告（12篇教学）与 PPT
```

## 4. 学习分区入口（FinalWork 根目录）

- `成员A_模型与实验集成.md`
- `成员B_数据与缺失机制.md`
- `成员C_插补方法.md`
- 总览：《..\三成员分工与学习指南.md》（含核验结论与口径统一清单）
- 共用教材：`..\教学\00—14`（14 篇，每篇标注"谁最该精读"）

# B1-Framingham：结构化医学数据缺失下的分类模型性能退化与插补策略有效性研究

以公开流通的 **Framingham 十年冠心病风险预测教学子集** 为对象，人为模拟不同程度
（0–90%）与不同位置（全部特征均匀 MCAR / 8 个关键临床连续特征集中缺失）的缺失，
比较 **3 种插补方法 × 3 类分类模型** 的分类性能退化规律，并按预设规则定位候选断崖区间。

> 本项目为《机器学习与模式识别》课程实验（B1 题），不构成临床工具，模型输出不代表
> 真实个体诊断；数据为公开教学镜像，不是 Framingham Heart Study 完整原始数据库。

## 0. 新成员首次接手（5 分钟清单）

1. `git clone git@github.com:JXF486/MachineLearning-FinalWork.git` 并 `cd MachineLearning-FinalWork`；
2. 将负责人提供的教学数据集放到 `data/raw/framingham.csv`（**不入 Git**）；
3. 核对数据完整性：`python scripts/inspect_dataset.py`，或比对 SHA-256 应为
   `63618ce2dcbef80363ca7fbe4fba3214b5d5976d7fbd96e53b783e5b32a83e06`（见 `data/raw/SOURCE.md`）；
4. 按 §1 安装环境后依次跑 §2 的 1–5 步（下载脚本会跳过已存在文件、审计、pytest、冒烟、Pilot 162 组）；
5. **创建自己的分支再开始改动**（Agent 规则见 `AGENTS.md` "三人协作规范"）：成员 A 用
   `member-a/*`、成员 B 用 `member-b/*`、成员 C 用 `member-c/*`；改动经 PR 合入 `main`。

## 1. 环境安装

要求 Python ≥ 3.10。已在以下环境实测通过（详见 `outputs/reports/environment.txt`）：
Python 3.12.10 / Windows 11 x64，numpy 2.5.4，pandas 3.1.1，scikit-learn 1.9.1，
matplotlib 3.11.2，PyYAML 6.0.3，joblib 1.6.0，pytest 9.2.0。

Windows PowerShell：

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Linux / macOS / Git Bash：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

可选：探索用 Notebook 依赖 `pip install jupyter`（流水线与测试不依赖它）。

## 2. 一键复现（命令统一口径）

在项目根目录 `B1-Framingham/` 内依次运行：

```bash
# 1. 下载数据（已存在则跳过；记录 URL/日期/大小/SHA-256 到 data/raw/SOURCE.md）
python scripts/download_data.py

# 2. 数据审计（字段/样本量/标签分布/自然缺失/重复行；输出 JSON+MD+2 张图+字段字典）
python scripts/inspect_dataset.py

# 2b. 缺失机制核验（可选；输出到 outputs/tables/eda 与 outputs/figures/eda）
python scripts/analyze_missingness.py

# 3. 单元测试（数据、掩码、插补、模型、流水线、配置）
pytest -q

# 4. 端到端最小验证（小子集 × 30% 缺失 × median_mode × 逻辑回归）
python scripts/run_smoke_test.py

# 5. 单种子完整 Pilot：主实验 90 组 + 扩展实验 72 组 = 162 组
python scripts/run_pilot.py --config config/experiment.yaml --seed 42

# 6. 正式多种子实验（须项目负责人授权）：主 5 种子 450 组 + 扩展 3 种子 216 组 = 666 组
#    产物带 _formal 后缀（*_results.csv、*_formal.csv/png、formal_run_summary.json），与 Pilot 隔离
python scripts/run_pilot.py --config config/experiment.yaml --formal

# 7. 正式结果与报告数字一致性核验（需先完成步骤 6；39 项断言）
python scripts/verify_formal_consistency.py
```

每个命令都可在干净环境中独立运行，不依赖 Notebook 中先前执行过的变量。

## 3. 目录结构

```text
B1-Framingham/
├── AGENTS.md                  # Agent 项目规则
├── README.md
├── pyproject.toml / requirements.txt / .gitignore
├── config/experiment.yaml     # 统一实验参数（唯一参数来源）
├── data/raw/                  # framingham.csv（只读）+ SOURCE.md（来源/SHA-256）
├── data/processed/            # 派生数据（如有）
├── docs/
│   ├── data_dictionary.md         # 字段字典（脚本自动生成统计值）
│   ├── experiment_protocol.md     # 冻结实验协议
│   ├── decision_log.md            # 技术性调整记录
│   ├── member_ownership.md        # 三人文件归属
│   ├── merge_review_2026-12-13.md # B/C 合并复审报告
│   ├── pilot_validation_report.md # Pilot 验证报告
│   ├── formal_results_analysis.md # 正式 666 组结果分析（Q1–Q3/断崖）
│   ├── report/                    # 实验报告初版（report_v0.1.md）与说明
│   └── report_sections/           # B/C 报告章节原稿与使用说明
├── src/b1_framingham/         # 核心模块（config/utils/data/split/missingness/
│                              # preprocessing/imputers/models/metrics/experiment/plotting）
├── scripts/                   # download_data / inspect_dataset / analyze_missingness
│                              # / run_smoke_test / run_pilot
├── tests/                     # 单元测试（pytest）
├── notebooks/01_data_exploration.ipynb  # B 的 EDA（已执行，仅探索）
├── analysis/                  # C 的探索性误差分析（非正式结果，见 analysis/README.md）
└── outputs/
    ├── logs/                  # 运行日志
    ├── reports/               # 审计 JSON/MD、环境记录、Pilot 运行摘要
    ├── tables/                # 逐组结果 CSV 与汇总表（重跑时旧文件归档至 archive/）
    │   └── eda/               # EDA/缺失机制核验表
    └── figures/               # 01–07 规定图表
        └── eda/               # EDA/缺失机制核验图
```

## 4. 实验设计要点（详见 docs/experiment_protocol.md）

- **划分**：一次固定分层 80:20（`split_seed=42`，model_seed 固定 2026，Word 方案 §5.1）；先划分后造缺失；预处理器只在训练集 fit。
- **缺失率口径**：`r_sim = 新增遮蔽单元 / 原本可观测单元`，按 `round(rate × 可观测单元数)` 精确遮蔽；
  0% 表示不额外制造缺失（自然缺失仍在），结果同时记录目标率与实际新增率。
- **掩码共享**：同一 (mask_seed, rate, pattern) 的掩码被全部插补/模型组合共用；
  同种子下不同缺失率的掩码嵌套（便于配对比较）。
- **主实验**：10 个缺失率 × 3 插补 × 3 模型 × 5 mask_seed（0% 基线复用）；**扩展实验**：4 个缺失率 × 2 模式 × 3 插补 × 3 模型 × 3 mask_seed
  （两种模式新增缺失单元总数预算严格相同；正式合计 450+216=666 组）。
- **指标**：ROC-AUC 主指标（正类概率）；Accuracy/Balanced Accuracy/Precision/Recall/F1
  统一 0.5 阈值；Average Precision 附加。
- **断崖判据**（操作性约定）：相邻缺失率 AUC 下降 ≥0.05 且下一梯度反弹 ≤0.02，主实验正式
  运行另需 ≥4/5 重复同方向下降；退化起点为首次 D(r) ≥ 0.05。无满足者如实报告"未观察到明确断崖"。

## 5. 输出说明

| 文件 | 内容 |
|---|---|
| `outputs/tables/main_pilot_results.csv` | 主实验 90 组逐组结果（状态、指标、掩码统计、耗时） |
| `outputs/tables/extension_pilot_results.csv` | 扩展实验 72 组逐组结果 |
| `outputs/tables/main_summary_by_rate.csv` | 按模型×插补×缺失率的均值/标准差 |
| `outputs/tables/main_degradation_boundaries.csv` | 退化起点与候选断崖区间 |
| `outputs/tables/extension_summary_by_pattern.csv` | 两种缺失模式对照汇总 |
| `outputs/tables/imputation_error_summary.csv` | 插补 MAE/RMSE（汇总 + 逐特征） |
| `outputs/reports/dataset_audit.{json,md}` | 数据审计报告 |
| `outputs/reports/pilot_run_summary.json` | Pilot 运行摘要（成功/失败计数、路径） |
| `outputs/reports/environment.txt` | 环境版本与数据 SHA-256 |
| `outputs/figures/01–07_*.png` | 规定图表（审计 2 张 + 实验 5 类） |
| `outputs/logs/*.log` | 逐组合进度、掩码统计、警告与失败 traceback |
| `docs/report/report_v0.1.md` | 实验报告初版（20–25 页目标；数字已按正式 666 组填实，排版待统稿） |

失败处理：任何单组失败都会保留 `status=failed`、`error_message` 与完整 traceback
（日志内），批量任务继续执行；重跑时旧结果归档不删除。

## 6. 阶段边界（重要）

本仓库当前完成的是**第一阶段：工程骨架 + 数据审计 + 实现代码 + 单种子 Pilot（162 组，
2026-11-30 口径统一后重跑）**。正式多种子实验（主实验 5 种子 450 组 + 扩展实验 3 种子
216 组，合计 666 组）须在项目负责人检查 Pilot 结果并明确同意后才会运行；正式结果与
Pilot 分文件保存，不混合汇总。

## 7. 数据来源与声明

- CSV 主地址：<https://raw.githubusercontent.com/stanford-mse-125/book/main/data/framingham/framingham.csv>
- 数据说明页：<https://github.com/stanford-mse-125/book/blob/main/data/framingham/README.md>
- 该 CSV 是教学/课程用途的公开流通子集（约 4,240 行 × 16 列），**不是** Framingham Heart
  Study 完整原始研究数据库。实际 SHA-256 与下载信息见 `data/raw/SOURCE.md`。
- 医学边界：仅为课程机器学习实验，不提供诊断或风险决策建议。

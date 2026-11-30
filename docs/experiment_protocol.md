# B1 实验协议（冻结版）

> 本文件固化实验设计，权威依据为《B1_机器学习结课项目实施方案.docx》（Word 方案）与
> 《B1_AI_Agent_项目执行指南》。2026-11-30 项目负责人拍板：此前跟随旧阶段指南的 5 处口径
> （split 种子 / 扩展缺失率档数 / 扩展掩码种子 / model_seed 派生 / 断崖方向校验）全部统一到
> Word 方案，详见 `docs/decision_log.md` #14。代码实现与文档如与之冲突，以本协议为准；
> 任何调整先记入 `docs/decision_log.md` 并经项目负责人确认。

## 1. 研究定义

- **题目**：结构化医学数据缺失下分类模型性能退化规律及插补策略有效性研究——以 Framingham 十年冠心病风险预测为例。
- **任务**：二分类，预测 `TenYearCHD`；输入 15 个预测特征（8 连续 + 7 类别）。
- **研究问题**：
  - Q1 缺失率升高时 LR / RF / MLP 的分类性能如何变化（主实验）；
  - Q2 中位数/众数、KNN、迭代插补的效果差异与退化边界延后能力（主实验）；
  - Q3 相同新增缺失预算下均匀缺失 vs 关键临床特征集中缺失（扩展实验）。

## 2. 数据与划分

- 数据：Framingham 教学 CSV（约 4,240 行版本），来源与 SHA-256 见 `data/raw/SOURCE.md`。
- 划分：一次固定分层 80:20；`train_test_split(test_size=0.2, stratify=y, random_state=42)`（split_seed=42，Word 方案 §5.1）。
- **先划分，后造缺失**；训练/测试集分别生成掩码；掩码生成不读取标签。
- 同一 (mask_seed, rate, pattern) 的训练/测试掩码被 3 种插补 × 3 种模型全部共用。

## 3. 缺失率口径

- `r_sim = 新增遮蔽的特征单元数 / 该划分中原本可观测的特征单元数`（只统计 15 个特征，不含标签）。
- 每个划分内按目标比例**精确**抽取可观测单元（不放回）：
  `n_masked = round(rate × observable_cell_count)`（记录因 round 产生的 ≤1 单元整数化误差）。
- 原始自然缺失不参与新增遮蔽候选；0% 表示“不额外制造缺失”，不表示数据无缺失。
- 报告同时记录：目标率 `target_simulated_missing_rate`、实际新增率
  `actual_added_missing_rate_{train,test}`、插补前总缺失率 `actual_total_missing_rate_{train,test}`。

## 4. 实验设计

### 4.1 主实验：MCAR 均匀随机缺失

- 模式 `mcar_all_features`：在 15 个特征的可观测单元中均匀抽取。
- 缺失率梯度：`[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]`。

### 4.2 扩展实验：缺失位置对照

- 模式对照：`mcar_all_features` vs `concentrated_key_features`（仅在 8 个关键连续特征中抽取：
  age, cigsPerDay, totChol, sysBP, diaBP, BMI, heartRate, glucose）。
- 缺失率：`[0.1, 0.2, 0.3, 0.4]`（4 档，Word 方案 §3.4）；两种模式使用**相同新增缺失单元总数预算**
  （分母 = 全部 15 特征可观测单元）。预算超过 8 列候选时程序报错，不自动缩减。
- 额外记录 8 列内部实际遮蔽比例 `key_features_internal`。
- 扩展实验只用于研究“缺失位置”的影响，不与主实验混为一条曲线。

### 4.3 随机种子与重复

| 用途 | Pilot | 正式 |
|---|---|---|
| 数据划分 | 42（固定一次，Word 方案 §5.1） | 42 |
| 主实验掩码 | [42] | [42, 43, 44, 45, 46] |
| 扩展实验掩码 | [42] | [52, 53, 54]（Word 方案 §5.1） |
| 模型随机状态 | **固定 model_seed=2026**（Word 方案 §5.1），写入结果文件 | 同左 |

组合数：主实验正式 10×3×3×5=450；扩展正式 4×2×3×3=216；合计 666。
Pilot（本阶段）：42 单种子 → 主 90 + 扩展 72 = 162。
0% 基线：数据不随 mask_seed 变化，仅首个 mask_seed 实际训练，其余种子复用结果并以
`is_reused_baseline=True` 标记（执行指南 §3.4），不得当作独立重复。

## 5. 插补方法（差异只在 8 个连续特征）

| 名称 | 连续变量处理 | 类别变量处理（三方案一致） |
|---|---|---|
| `median_mode` | SimpleImputer(median) → 标准化 | 众数插补 |
| `knn` | NaN感知标准化(仅训练集统计) → KNNImputer(k=5, weights=distance) | 众数插补 |
| `iterative` | NaN感知标准化(仅训练集统计) → IterativeImputer(BayesianRidge, initial_strategy=median, max_iter=10, sample_posterior=False, random_state=model_seed=2026) | 众数插补 |

- 类别变量：7 列统一众数插补；`education` 再 One-Hot（handle_unknown=ignore）；6 个二元列保持 0/1。
- 所有预处理器只在训练集 `fit`；`keep_empty_features=True` 防止极端全遮蔽列导致维度漂移。
- 术语：`iterative` 称为“基于 IterativeImputer 的 MICE 思想迭代插补”，**不声称完整 MICE
  多重插补与 Rubin 规则合并推断**。

## 6. 分类模型（参数冻结）

| 模型 | 参数 |
|---|---|
| Logistic Regression | `max_iter=2000, solver=lbfgs, class_weight=None` |
| Random Forest | `n_estimators=300, min_samples_leaf=2, n_jobs=-1, class_weight=None`（接收标准化输入可运行；树模型本身不依赖标准化） |
| MLP | `hidden_layer_sizes=(32,16), activation=relu, max_iter=500, early_stopping=True`（记录收敛迭代数与警告） |

不针对缺失率单独调参；不以测试集调参；不启用类别加权与过采样。

## 7. 指标与断崖判定

- 主指标 `roc_auc`（正类概率）；辅助 `accuracy, balanced_accuracy, precision, recall, f1`（阈值 0.5）；
  附加 `average_precision`。
- 测试标签单类时 AUC 记 NaN 并记录原因；Accuracy 因正类约 15% 不作唯一指标。
- **退化起点**：首次 `D(r) = AUC(0) − AUC(r) ≥ 0.05` 的缺失率。
- **候选断崖区间**：相邻缺失率 AUC 下降 ≥0.05 且下一梯度反弹 ≤0.02，且（主实验正式运行时）
  **≥4/5 次重复呈现同方向下降**（Word 方案 Table 13）；0.05/0.02 是本项目
  预设的操作性判据，不是通用标准；无满足者如实报告“未观察到明确断崖”。

## 8. 插补误差口径

- 只对**人为遮蔽且原值可知**的连续特征单元计算；自然缺失与未遮蔽单元一律不纳入。
- 逐特征按原始量纲给 MAE/RMSE；跨特征汇总用训练集拟合的标准化空间（避免量纲混合），
  记录在结果行 `imputation_mae/imputation_rmse`（测试集口径）与
  `imputation_error_summary.csv`（含逐特征）。

## 9. 结果文件

- `outputs/tables/main_pilot_results.csv`（90 行）与 `extension_pilot_results.csv`（72 行）；
  字段见 `src/b1_framingham/experiment.py::MAIN_RESULT_COLUMNS`。
- 汇总表：`main_summary_by_rate.csv`、`main_degradation_boundaries.csv`、
  `extension_summary_by_pattern.csv`、`extension_degradation_boundaries.csv`、
  `imputation_error_summary.csv`。
- 图表（outputs/figures/）：01 自然缺失率、02 标签分布、03 主实验 AUC、04 主实验 Accuracy、
  05 主实验 Balanced Accuracy、06 扩展实验 AUC 模式对照、07 插补 MAE/RMSE。
- 日志：`outputs/logs/`；环境：`outputs/reports/environment.txt`；Pilot 摘要：
  `outputs/reports/pilot_run_summary.json`。

## 10. 验收（本阶段）

Pilot 162 组全部有明确状态；全部单元测试通过；审计报告与来源记录完整；5 类规定图表生成；
`docs/pilot_validation_report.md` 回答指南第 14 节 12 个问题。完成后停止，等待项目负责人
决定是否启动正式 666 组实验。

正式实验入口（2026-11-30 加入）：`python scripts/run_pilot.py --formal`；正式结果写入
`{main,extension}_results.csv`，汇总表/图表/摘要带 `_formal` 后缀，与 Pilot 产物完全隔离；
0% 基线复用自动生效（首个种子实际训练，其余种子复用并标记 `is_reused_baseline=True`）。

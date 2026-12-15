# 二、数据集与预处理（成员 B 素材）

## 2.1 数据来源与锁定

本研究使用公开流通的 Framingham 十年冠心病风险预测教学子集。
冻结文件为 `data/raw/framingham.csv`，SHA-256 为
`63618ce2dcbef80363ca7fbe4fba3214b5d5976d7fbd96e53b783e5b32a83e06`。
原始数据包含 4,240 条记录、15 个预测特征和 1 个目标变量；数据中无重复记录。
目标变量 `TenYearCHD` 中正例 644 条，负例 3,596 条，正例比例约 15.19%。

## 2.2 自然缺失

自然缺失保留，不删除行；特征缺失是原始观测的一部分，不计入额外缺失率。
数据共包含 645 个自然缺失特征单元。缺失主要集中在 `glucose`
（388 个）、`education`（105 个）、`BPMeds`（53 个）和 `totChol`
（50 个）；完整统计见 `outputs/tables/eda/natural_missingness.csv`。

自然缺失分布图见 `outputs/figures/eda/natural_missingness.png`。

## 2.3 数据划分与标签隔离

按 `TenYearCHD` 分层抽样，在固定 `split_seed=42` 下划分为训练集
（3,392 条）和测试集（848 条）。划分后先生成掩码；目标列从未进入掩码、
缺失统计或特征矩阵。

## 2.4 模拟缺失机制

额外缺失率定义为新增遮蔽单元数除以划分内原本可观测特征单元数。
自然缺失不计入分母。0% 表示不增加缺失，不表示数据完全无缺失。

主实验在原本可观测单元中采用固定种子的 MCAR 均匀随机遮蔽。
掩码按固定种子随机排列后取前 N 个，新增缺失率逐级增加时掩码保持嵌套。
测试集和训练集都使用相同口径独立生成掩码。

集中缺失模式只遮蔽 8 个连续关键特征：
`age`、`cigsPerDay`、`totChol`、`sysBP`、`diaBP`、`BMI`、
`heartRate` 和 `glucose`。预算 N 与同一划分中的均匀模式相同，
且分母仍为全部 15 个特征的原本可观测单元数；若关键列可观测单元不足，
程序会报错而不会缩减预算。

实际新增数采用 `round(rate * 可观测单元数)` 精确抽取。
训练集和测试集的新增缺失率对应、自然缺失保留情况及关键列各自遮蔽比例
分别见 `outputs/tables/eda/missing_pattern_comparison.csv` 和
`outputs/tables/eda/concentrated_key_feature_stats.csv`。

## 2.5 缺失与标签、特征与标签的描述性对比

本节三组对比均为描述性统计，**非因果推断**；完整计算见
`notebooks/01_data_exploration.ipynb` 的 §3.1、§4.1、§4.2。

**缺失率 × 标签。** 正例组总体特征缺失率为 1.02%，负例组为 1.01%，
相差约 0.01 个百分点；差异最大的两项是 `glucose`（负例 9.40% vs 正例 7.76%）
与 `BMI`（0.25% vs 1.55%），单项差异均不足 2 个百分点。
15 个特征中只有 7 个存在自然缺失，其余 8 个在两组中都无缺失，
因此自然缺失本身不构成区分正负例的信号，也不支持“缺失携带疾病信息（MNAR）”的推断。
逐特征数值见 `outputs/tables/eda/label_missing_rates.csv`。

**8 个连续特征按标签分组。** 8 个特征的组均值在正例组一致偏高；
按标准化均值差（|SMD|，以负例组标准差为分母）排序为 `age`（0.66）、`sysBP`（0.56）、`diaBP`（0.38）、
`glucose`（0.26）、`totChol`（0.22）、`BMI`（0.20）、`cigsPerDay`（0.16）、
`heartRate`（0.06）。其中 `age` 由 48.76 岁升至 54.15 岁、`sysBP` 由 130.34 升至
143.62 mmHg，而 `heartRate` 的组间差异可忽略。`cigsPerDay` 分布高度偏态
（中位数 0.0 vs 2.5），其均值差不宜单独引用。
数值见 `outputs/tables/eda/label_group_comparison.csv`。

**类别特征风险率。** 以各水平内的十年冠心病发生率计，差距最大的是
`prevalentHyp`（10.91% → 24.68%）、`BPMeds`（14.57% → 33.06%）与
`diabetes`（14.62% → 36.70%），`male` 为 12.44% → 18.85%；
`currentSmoker` 几乎无差异（14.50% vs 15.89%），`education` 则呈非单调
（18.78% → 11.73% → 12.77% → 14.80%），不宜按有序等级解读。
需注意高差值水平多为小样本：`prevalentStroke` 仅 25 例（44.00%）、
`diabetes` 109 例、`BPMeds` 124 例，点估计不稳定，引用时须同时给出样本量；
全样本基准风险率为 15.19%。数值见 `outputs/tables/eda/category_risk_rates.csv`。

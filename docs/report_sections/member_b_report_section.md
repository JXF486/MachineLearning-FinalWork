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

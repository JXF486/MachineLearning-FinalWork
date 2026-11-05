# Framingham 数据集审计报告

- 审计对象: `data/raw/framingham.csv`
- SHA-256: `63618ce2dcbef80363ca7fbe4fba3214b5d5976d7fbd96e53b783e5b32a83e06`
- 样本量: 4240 行 × 15 个预测特征 + 1 个标签
- 重复行（仅统计报告，不自动删除）: 0
- 全表自然缺失单元: 645 / 63600（1.01%）
- 标签: 正类 644（15.19%），负类 3596（84.81%），缺失 0 个
- 运行环境: Python 3.12.10, pandas 3.1.1

## 版本参考值核对（信息性，不作为通过标准）

- 参考值: {'n_rows': 4240, 'n_cols': 16, 'positive': 644, 'positive_rate': 0.152}
- 核对结果: {"rows_match_reference": true, "cols_match_reference": true, "positive_count_match_reference": true, "positive_rate_close_to_reference": true}
- 说明: 参考值仅用于版本核对；不一致时记录差异并交项目负责人确认，不自动替换数据。

## 分列统计

| 字段 | 含义 | 处理分组 | 类型 | 缺失数 | 缺失率 | 唯一值 | 最小值 | Q1 | 中位数 | Q3 | 最大值 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| age | 年龄（岁） | continuous | int64 | 0 | 0.00% | 39 | 32.00 | 42.00 | 49.00 | 56.00 | 70.00 |
| cigsPerDay | 每日吸烟支数 | continuous | float64 | 29 | 0.68% | 33 | 0.00 | 0.00 | 0.00 | 20.00 | 70.00 |
| totChol | 总胆固醇 (mg/dL) | continuous | float64 | 50 | 1.18% | 248 | 107.00 | 206.00 | 234.00 | 263.00 | 696.00 |
| sysBP | 收缩压 (mmHg) | continuous | float64 | 0 | 0.00% | 234 | 83.50 | 117.00 | 128.00 | 144.00 | 295.00 |
| diaBP | 舒张压 (mmHg) | continuous | float64 | 0 | 0.00% | 146 | 48.00 | 75.00 | 82.00 | 90.00 | 142.50 |
| BMI | 身体质量指数 | continuous | float64 | 19 | 0.45% | 1364 | 15.54 | 23.07 | 25.40 | 28.04 | 56.80 |
| heartRate | 心率 (次/分) | continuous | float64 | 1 | 0.02% | 73 | 44.00 | 68.00 | 75.00 | 83.00 | 143.00 |
| glucose | 血糖 (mg/dL) | continuous | float64 | 388 | 9.15% | 143 | 40.00 | 71.00 | 78.00 | 87.00 | 394.00 |
| male | 性别 | categorical (binary) | int64 | 0 | 0.00% | 2 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 |
| education | 教育水平（1–4，有序类别） | categorical (ordinal) | float64 | 105 | 2.48% | 4 | 1.00 | 1.00 | 2.00 | 3.00 | 4.00 |
| currentSmoker | 是否当前吸烟 | categorical (binary) | int64 | 0 | 0.00% | 2 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 |
| BPMeds | 是否服用降压药 | categorical (binary) | float64 | 53 | 1.25% | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |
| prevalentStroke | 是否有既往卒中史 | categorical (binary) | int64 | 0 | 0.00% | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |
| prevalentHyp | 是否患有高血压 | categorical (binary) | int64 | 0 | 0.00% | 2 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 |
| diabetes | 是否患有糖尿病 | categorical (binary) | int64 | 0 | 0.00% | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |

## 口径说明

- 本报告统计的是 CSV 中已有的 **自然缺失**；后续实验中的 0% 指不额外制造模拟缺失，不表示数据完全无缺失。
- 标签列 TenYearCHD 完整且仅含 0/1；任何缺失模拟、插补与特征处理均不作用于标签。
- 连续特征 8 个、类别特征 7 个，与 `config/experiment.yaml` 一致。

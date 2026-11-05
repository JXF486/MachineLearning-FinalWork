# 数据字段字典（docs/data_dictionary.md）

字段含义与处理分组依据已冻结的实验方案（docs/experiment_protocol.md）；
统计值由 `scripts/inspect_dataset.py` 从实际数据自动生成。

| 字段 | 含义 | 处理分组 | 缺失数 | 缺失率 | 唯一值数 |
|---|---|---|---:|---:|---:|
| age | 年龄（岁） | continuous | 0 | 0.00% | 39 |
| cigsPerDay | 每日吸烟支数 | continuous | 29 | 0.68% | 33 |
| totChol | 总胆固醇 (mg/dL) | continuous | 50 | 1.18% | 248 |
| sysBP | 收缩压 (mmHg) | continuous | 0 | 0.00% | 234 |
| diaBP | 舒张压 (mmHg) | continuous | 0 | 0.00% | 146 |
| BMI | 身体质量指数 | continuous | 19 | 0.45% | 1364 |
| heartRate | 心率 (次/分) | continuous | 1 | 0.02% | 73 |
| glucose | 血糖 (mg/dL) | continuous | 388 | 9.15% | 143 |
| male | 性别 | categorical | 0 | 0.00% | 2 |
| education | 教育水平（1–4，有序类别） | categorical | 105 | 2.48% | 4 |
| currentSmoker | 是否当前吸烟 | categorical | 0 | 0.00% | 2 |
| BPMeds | 是否服用降压药 | categorical | 53 | 1.25% | 2 |
| prevalentStroke | 是否有既往卒中史 | categorical | 0 | 0.00% | 2 |
| prevalentHyp | 是否患有高血压 | categorical | 0 | 0.00% | 2 |
| diabetes | 是否患有糖尿病 | categorical | 0 | 0.00% | 2 |

## 处理规则摘要

- 连续变量（8）: 参与中位数 / KNN / 迭代三种插补比较；按模型需要做训练集拟合的标准化。
- 二元变量（6）: 三种方案统一训练集众数插补，保持 0/1 表示。
- education（有序类别）: 训练集众数插补后 One-Hot 编码（handle_unknown=ignore）。
- TenYearCHD: 仅作标签 y；严禁参与缺失模拟、插补与特征输入。

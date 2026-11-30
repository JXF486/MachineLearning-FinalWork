# B1 Pilot 验证报告（第一阶段最终验收）

> 生成时间：2026-11-06（本报告全部数字来自 `mask_seed=42` 单种子 Pilot 的真实运行结果，
> 仅供检验方案与代码可执行性，**不作为最终科学结论**；正式多种子实验尚未启动。）

> **⚠️ 2026-11-30 口径统一增补（见 decision_log #14）：** 项目负责人拍板将 5 处口径全部
> 统一到 Word 方案（split_seed 2026→42、扩展缺失率 5 档→4 档、扩展正式种子→[52,53,54]、
> model_seed→固定 2026 + 0% 基线复用标记、断崖判定补 ≥4/5 同方向校验）。**下方正文的数字
> 均为统一前（旧口径 180 组）的 Pilot 记录，仅供历史追溯**；统一后已全量重跑 Pilot：
> **162/162 组全部成功**（主实验 90 + 扩展实验 72，split 后 3392/848、正类率 15.18%，
> AUC 范围 [0.4593, 0.7000]），结果与日志见 `outputs/tables/`、`outputs/logs/*_20261130_*.log`
> 与 `outputs/reports/pilot_run_summary.json`。旧口径结果已归档于 `outputs/tables/archive/`。

## 0. 结论速览

| 验收项 | 结果 |
|---|---|
| CSV 下载 + 来源/SHA-256 记录 | ✅ 通过 |
| 数据审计（字段/标签/自然缺失） | ✅ 通过 |
| 单元测试 | ✅ 71 passed, 0 failed |
| 主实验 90 组 | ✅ 90/90 success |
| 扩展实验 90 组 | ✅ 90/90 success |
| 汇总表 5 张 + 规定图表 7 张 | ✅ 全部生成 |
| 复现性抽查 | ✅ 两次独立运行指标最大差异 1.1e-16 |
| **是否具备进入正式多种子实验条件** | **具备，待项目负责人授权** |

---

## 1. 数据来源、下载日期、SHA-256、样本量、字段数

- 实际下载 URL：<https://raw.githubusercontent.com/stanford-mse-125/book/main/data/framingham/framingham.csv>（Stanford MSE 125 指定主地址，一次成功，未启用备用镜像）。
- 下载日期：2026-11-05 23:46:29（本地时区）；文件 191,803 字节。
- **SHA-256：`63618ce2dcbef80363ca7fbe4fba3214b5d5976d7fbd96e53b783e5b32a83e06`**（脚本计算与 `sha256sum` 独立复核一致，见 `data/raw/SOURCE.md`）。
- 样本量 **4,240 行 × 16 列**（15 个预测特征 + 1 个标签 `TenYearCHD`），与常见教学版本参考值完全一致。
- 仓库最近提交信息：GitHub API 因限流（HTTP 403）未能取得，已在 SOURCE.md 中如实记录失败原因（不影响数据本身与哈希锁定）。

## 2. 实际标签分布与各列自然缺失率

- 标签：正类 644（**15.19%**），负类 3,596（84.81%），缺失 0，仅含 0/1。
- 自然缺失共 **645 / 63,600 个特征单元（1.01%）**，分布：

| 字段 | 缺失数 | 缺失率 | | 字段 | 缺失数 | 缺失率 |
|---|---:|---:|---|---|---:|---:|
| glucose | 388 | 9.15% | | cigsPerDay | 29 | 0.68% |
| education | 105 | 2.48% | | BMI | 19 | 0.45% |
| BPMeds | 53 | 1.25% | | heartRate | 1 | 0.02% |
| totChol | 50 | 1.18% | | 其余 8 列 | 0 | 0% |

- 完全重复行 **0**（仅统计报告，未删除）；无 `Unnamed: 0` 等多余列；字段类型全部可解析为数值。
- 口径提醒：实验中的 0% 指"不额外制造模拟缺失"，上述自然缺失始终存在并单独统计。

## 3. 划分后的训练/测试样本量与正类比例

`train_test_split(test_size=0.2, stratify=y, random_state=2026)`，一次固定：

| 划分 | 样本量 | 正类 | 正类比例 |
|---|---:|---:|---:|
| 训练集 | 3,392 | 515 | 15.18% |
| 测试集 | 848 | 129 | 15.21% |

分层有效（两侧比例几乎一致）。掩码在划分后分别生成，同一种子下训练/测试掩码被
全部 3 插补 × 3 模型共用（日志记录了每个 (seed, rate, pattern) 的实际遮蔽数）。

## 4. 三种插补器是否全部运行成功

- `median_mode` / `knn` / `iterative` 在全部 180 个组合中 fit/transform **全部成功**，
  插补后训练与测试矩阵 **0 残留 NaN**（代码内置硬检查，残留即终止该组合）。
- `iterative`（IterativeImputer, BayesianRidge, max_iter=10）有 **12/60 次拟合触发
  `ConvergenceWarning: Early stopping criterion not reached`**（每次拟合对应 3 行模型
  结果，共 36 行记录），全部捕获并记录在结果 CSV 的 `imputer_warnings` 列与运行日志中
  （主实验 5 次、扩展实验 7 次；属高缺失下的预期现象，未中断流程）。
- `median_mode` 与 `knn` 无任何警告。

## 5. 三种模型是否全部运行成功、收敛警告

- LR / RF / MLP 全部 180 组训练与预测成功，`fit_warnings` 列为空（模型本身无收敛警告）。
- LR：`n_iter` 27–52（max_iter=2000 内收敛）；MLP：early_stopping 触发，`n_iter` 恒为
  14（内部验证集早停）；RF：不适用 `n_iter`（列为空属设计内）。
- 每组记录了 `model_random_state = (mask_seed × 1,000,003 + 2026) mod (2³¹−1)`（本轮
  mask_seed=42 → 派生值已写入每行结果）。

## 6. 主实验 90 组与扩展实验 90 组成功/失败计数

| 实验 | 计划 | 成功 | 失败 | 结果文件 |
|---|---:|---:|---:|---|
| 主实验（10 rate × 3 imputer × 3 model） | 90 | **90** | 0 | `outputs/tables/main_pilot_results.csv` |
| 扩展实验（5 rate × 2 pattern × 3 imputer × 3 model） | 90 | **90** | 0 | `outputs/tables/extension_pilot_results.csv` |
| 合计 | **180** | **180** | **0** | — |

实际新增缺失率与目标率逐档一致，偏差仅为 round 整数化误差（≤1 个单元，如 0.9 档
train 实际 0.89999007 = 45,328/50,365，偏差 9.9e-06）；集中模式 train 新增数
5,036→25,182 逐档精确命中预算。总用时约 95 秒，单组合最长 0.63 秒。

## 7. AUC / Accuracy / Balanced Accuracy 基本结果范围（仅描述 Pilot）

- 全部 180 组成功组合：
  - `roc_auc` ∈ [**0.4469**, **0.7125**]；
  - `accuracy` ∈ [0.8337, 0.8585]（受 85% 负类主导，区间很窄，不作主要依据）；
  - `balanced_accuracy` ∈ [0.4980, 0.5444]（0.5 固定阈值下正类召回很低所致，符合
    预期；正式报告将以 AUC 为主、均衡准确率与 AP 为辅解释）。
- 0%（仅自然缺失）基线 AUC：**LR 0.7125 > RF 0.6821 > MLP 0.6064**（median_mode 下）。
- 90% 缺失最低 AUC：**0.4715**（knn + Random Forest），LR 在 90% 仍保持 ~0.536。
- 主实验按缺失率（跨插补平均）：AUC 从 0%≈0.667 平滑下滑至 90%≈0.515，
  KNN 在 ≥0.5 后明显弱于 iterative/median_mode。

## 8. 性能下降与候选断崖区间（按预设规则）

退化起点（首次 D(r)=AUC(0)−AUC(r) ≥ 0.05）在主实验 9 个"模型×插补"组合中的分布：
0.3×1、0.4×5、0.5×1、0.6×2。

候选断崖区间（下降 ≥0.05 且下一梯度反弹 ≤0.02）：

- 主实验 **5/9** 组合出现候选区间，**全部位于 [0.8→0.9]**：
  iterative+LR（drop 0.0758）、iterative+RF（0.0900）、knn+LR（0.0546）、
  knn+RF（0.0933）、median_mode+RF（0.0688）；
  因 0.9 为最后一个梯度，无后续梯度可验证反弹，`next_rebound=NA` 已在
  `main_degradation_boundaries.csv` 标注，**解读为"候选"而非确认**。
- LR+median_mode 与全部 3 个 MLP 组合 **未观察到明确断崖**（MLP 退化更平缓）。
- 扩展实验 18 个"模式×插补×模型"组合中 3 个候选区间（2 个集中在
  concentrated + MLP：[0.2→0.3] drop 0.0528 与 [0.4→0.5] drop 0.0791）。
- 提示：以上为单种子结果，正式实验需 5 种子均值±标准差复核，并要求 ≥4/5 重复
  同方向下降方可升级为确认区间。

## 9. 插补 MAE/RMSE 是否成功计算、计算位置

- ✅ 成功计算，**仅针对人为遮蔽且原值可知的测试集连续特征单元**；自然缺失（无真值）
  与未遮蔽单元一律不纳入；单元数与掩码精确对账（如 50% 时逐特征 ≈420 单元/列，
  合计 = round(0.5 × 可观测连续单元数)）。
- 汇总口径（训练集拟合的标准化空间，避免量纲混合），主实验 MCAR：
  - iterative：MAE 0.645–0.804（全程最稳）；
  - knn：MAE 0.755–0.876；
  - median_mode：MAE 1.087→2.347 随缺失率单调恶化（标准化空间中恒定中位数
    预测的劣势随被遮蔽质量放大），90% 时 RMSE 达 3.194。
- 逐特征原始量纲误差（如 50% 时 knn 对 totChol 的 MAE=38.65 mg/dL、sysBP 的
  MAE=19.39 mmHg）保存于 `outputs/tables/imputation_error_summary.csv`。
- 有趣现象（留待正式实验验证）：median_mode 插补误差最大，但其下游 AUC 并非最差，
  即"插补数值误差大 ≠ 分类性能一定差"，与方案预期的问题 6 相符。

## 10. 数据泄漏、预处理一致性、类型异常、测试失败、性能瓶颈

- **数据泄漏**：未发现。先分层划分后造缺失；预处理器仅训练集 `fit`（含自定义
  NaNStandardScaler 仅用训练集非缺失值统计，单元测试 `test_nan_scaler_train_stats_not_leaked_from_test`
  专项验证）；掩码模块强制拒绝标签列；education One-Hot 类别集合仅来自训练集
  （`handle_unknown="ignore"`），二元列仅出现 0/1（专项测试验证）。
- **预处理一致性**：三方案类别变量处理完全一致，差异仅在 8 连续特征插补器；
  训练/测试预处理后维度一致（18 列：8 标准化连续 + 6 二元 + 4 education One-Hot）。
- **类型异常**：无；全部字段数值化成功。
- **测试失败**：无（71 项全部通过）。开发过程中修复的 4 个实现问题已记入
  `docs/decision_log.md` 与本报告附录：pandas 3.x 下 `.loc` 重复标签叉积 bug、
  `actual_added_rate` 分母口径错误、IterativeImputer 警告未入档、`model_n_iter`
  列名笔误。修复后全量重跑并通过。
- **非确定性说明**：RF 在 `n_jobs=-1` 下两次运行 AUC 最大差异 1.1e-16（并行浮点
  求和顺序），统计上完全等价；其余指标差异为 0。
- **性能瓶颈**：无。180 组合计约 95 秒（普通 Windows 笔记本），正式 720 组预计
  <15 分钟，无需缩减规模。

## 11. 是否具备进入正式多种子实验的条件

**具备。** 理由：验收清单全部通过（见 §0）；掩码/种子/口径全部按冻结协议实现并有
测试护栏；结果 schema 完整且重跑自动归档不覆盖；正式运行只需将 `--phase` 相关注
释切换（`run_main_experiment(pilot=False)` 使用 `[42,43,44,45,46]`，扩展使用
`[42,43,44]`），预计总时长 <15 分钟；0% 基线复用将按协议以 `is_reused_baseline`
标记，不计作独立重复。

**等待项目负责人明确授权后才开始正式实验。**

## 12. 未通过项与已知限制

无未通过验收项。已知限制（不影响验收，正式报告须如实讨论）：

1. 单种子 Pilot：所有均值无重复方差信息，断崖候选不可升级为确认结论。
2. IterativeImputer 36/60 次未达早停准则（max_iter=10 上限内），属预期；正式实验
   保持参数冻结不改。
3. 0.5 固定阈值下正类 recall 仅 0–9.3%，Accuracy/Balanced Accuracy 区间窄；解释
   性能差异以 AUC/AP 为主。
4. `is_reused_baseline` 已预留但 Pilot 单种子下全为 False；正式 5 种子运行时 0%
   基线的 5 条记录数据相同，须按协议标记复用。
5. GitHub API 限流导致提交版本信息未取得，数据锁定以 SHA-256 为准（已足够）。

## 附录：产出物清单

- 结果：`outputs/tables/{main,extension}_pilot_results.csv`（各 90 行，schema 见
  `src/b1_framingham/experiment.py::MAIN_RESULT_COLUMNS`）
- 汇总：`main_summary_by_rate.csv`、`main_degradation_boundaries.csv`、
  `extension_summary_by_pattern.csv`、`extension_degradation_boundaries.csv`、
  `imputation_error_summary.csv`
- 图表：`outputs/figures/01_missingness_by_feature.png`、`02_target_distribution.png`、
  `03_main_auc_by_model_imputer.png`、`04_main_accuracy_curves.png`、
  `05_main_balanced_accuracy_curves.png`、`06_extension_auc_pattern_comparison.png`、
  `07_imputation_error_curves.png`、`smoke_test_proba_distribution.png`
- 日志：`outputs/logs/main_pilot_20261106_001759.log`、`extension_pilot_20261106_001842.log`
  （每组合进度、每档掩码统计、插补/模型警告、失败 traceback 均在档）
- 环境：`outputs/reports/environment.txt`（Python 3.12.10 / numpy 2.5.4 / pandas 3.1.1 /
  scikit-learn 1.9.1 / matplotlib 3.11.2 + 完整 pip freeze + 数据 SHA-256）
- 运行摘要：`outputs/reports/pilot_run_summary.json`（180/180 success，含路径索引）

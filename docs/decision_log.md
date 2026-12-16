# 决策日志（Decision Log）

> 记录对实验方案的全部技术性调整：原方案、调整原因、影响范围、是否需项目负责人确认。
> 会改变数据集、研究问题、实验口径或结论含义的事项必须先确认，不在此"先斩后奏"。

| # | 日期 | 决策 | 原方案/依据 | 原因 | 影响范围 | 需负责人确认 |
|---|---|---|---|---|---|---|
| 1 | 2026-11-05 | 数据划分种子采用 `2026` | 第一阶段指南 §3.1 明确 `random_state=2026`（总指南曾写 42） | 两份指南不一致，第一阶段指南为本阶段最高规范 | 全部实验的固定划分；可复现性记录 | 否（指南明文规定） |
| 2 | 2026-11-05 | 扩展实验缺失率取 `[0.1–0.5]` 共 5 档 | 第一阶段指南 §3.4（总指南曾写 4 档） | 与指南一致；扩展实验组合数为 5×2×3×3=90（单种子） | 扩展实验规模 | 否（指南明文规定） |
| 3 | 2026-11-05 | 扩展实验正式种子取 `[42,43,44]` | 第一阶段指南 §3.5（总指南曾写 52–54） | 以第一阶段指南为准 | 正式扩展实验种子 | 否（指南明文规定） |
| 4 | 2026-11-05 | 自实现 `NaNStandardScaler`（仅训练集非缺失值统计） | 指南 §4.4 允许：若 StandardScaler 对 NaN 行为不兼容可用自写可测试变换器 | 行为显式、可测试、与 sklearn 版本解耦；KNN 距离必须在插补前尺度统一 | 连续特征分支 | 否（指南授权的选项） |
| 5 | 2026-11-05 | 类别/数值 SimpleImputer 设 `keep_empty_features=True` | sklearn 默认 False（全 NaN 列被丢弃） | 90% 缺失时稀有二元列（如 prevalentStroke）可能在训练集全被遮蔽；不保留会导致列消失、KNN 分支残留 NaN、训练/测试维度漂移。保留时全 NaN 数值列补 0（对 0/1 二元列语义安全） | 预处理器与测试 `test_binary_columns_imputed_with_mode_only` | 否（工程细节） |
| 6 | 2026-11-05 | IterativeImputer 固定 `sample_posterior=False` | 总指南要求"固定并记录 sample_posterior 配置" | 本项目为单次点估计，非多重插补；与术语要求一致 | iterative 插补 | 否（工程细节） |
| 7 | 2026-11-05 | 仅 `education` 做 One-Hot；6 个二元列保持 0/1 直通 | Word 方案 4.4 与总指南 §4.4 | 避免二元列无意义地分裂为两列，同时满足"education One-Hot"要求 | 特征维度（连续8标准化 + 二元6 + education OHE） | 否（方案明文规定） |
| 8 | 2026-11-05 | 插补误差主口径取测试集人为遮蔽单元；跨特征汇总用训练集标准化空间 | 总指南 6.3（误差在测试集遮蔽前副本上计算；跨量纲不得直接混合 MAE） | 满足"不可直接混合不同量纲"要求；逐特征原始量纲值另存于 `imputation_error_summary.csv` | 结果行 `imputation_mae/rmse` 与误差汇总表 | 否（口径细化，符合方案） |
| 9 | 2026-11-05 | 模型随机状态派生公式 `(mask_seed×1_000_003+2026) mod (2^31−1)` | 指南 §3.5"模型随机状态从 mask_seed 派生并写入结果" | 指南未定公式，需确定性可复现 | 全部模型训练 | 否（工程细节） |
| 10 | 2026-11-05 | 图表文字使用英文 | 无明文规定 | Windows 服务器无中文字体时避免乱码；报告可用中文图注 | 全部图片 | 否（工程细节） |
| 11 | 2026-11-05 | 结果 CSV 增补列：`average_precision`、`n_train/n_test`、`model_n_iter`、`fit_warnings`、`is_reused_baseline`、`timestamp`、版本列 | 指南 §9.1"可增加" | 总指南/Word 方案要求 AP 与 MLP 收敛记录；`is_reused_baseline` 为正式多种子 0% 基线复用预留 | 结果表 schema | 否（指南允许） |
| 12 | 2026-11-05 | Pilot 重跑时旧结果 CSV 归档至 `outputs/tables/archive/` 而非覆盖/删除 | 指南 §15.9 不擅自清理 outputs 历史结果 | 保证结果文件名稳定（main_pilot_results.csv）且历史可追溯 | outputs/tables | 否（工程细节） |
| 13 | 2026-11-05 | `requirements.txt` 将 `jupyter` 列为可选依赖（注释说明） | 指南 §10"若使用 Notebook，可保留 Jupyter" | 流水线与测试不依赖 Notebook；避免无必要大型依赖 | 环境安装 | 否（指南允许） |
| 14 | 2026-11-30 | **口径统一**：split_seed 2026→**42**；扩展缺失率 5 档→**4 档 [0.1–0.4]**；扩展正式种子 [42,43,44]→**[52,53,54]**；model_seed 由 mask_seed 派生→**固定 2026**（0% 基线按执行指南 §3.4 复用并标记 `is_reused_baseline`）；断崖判定补 **≥4/5 重复同方向下降**（主实验正式口径）；Pilot 随之重跑（180→**162** 组） | 原 #1–#3、#9（跟随旧阶段指南）；Word 方案 §5.1/Table13 与执行指南 §3.4/§6.2 为最终验收口径 | 两份指导文件冲突，项目负责人 2026-11-30 拍板"全部按 Word 方案统一"，旧阶段指南文件移除 | config/experiment.yaml、split.py、utils.py、experiment.py、metrics.py、run_pilot.py、run_smoke_test.py、test_config.py、全部结果产物 | 已确认（负责人拍板） |
| 15 | 2026-12-13 | **交付物落位整改**（不改变任何冻结口径）：B/C 的根目录交付物分别归入 `notebooks/`、`scripts/`、`docs/report_sections/`、`analysis/`；删除与 `src/b1_framingham/` 同名的平行副本、根目录数据副本与重复结果表；C 的 5 种子误差分析改用正式 split/mask/preprocessor 重算，并明确标注"探索性、非正式结果" | PR #1/#2 将文件直接上传到仓库根目录 | 根 `__init__.py` 使 pytest 71 项全部 error；平行实现与正式包的模式名/统计键/预处理顺序不一致，存在误用与口径污染风险 | 文件位置、C 的探索性误差表数值；`src/`、`config/`、正式结果 CSV 与 162 组 Pilot 均未改动 | 已确认（2026-12-13 负责人授权全权整改） |
| 16 | 2026-12-16 | 正式实验汇总口径修正：`build_summary_tables` 统计均值/标准差与断崖方向校验时**排除 `is_reused_baseline=True` 的 0% 复用行**；`repeat_aucs` 改为逐缺失率收集非复用种子，0% 仅有 1 条独立运行，其相邻梯度自动跳过 4/5 方向校验；新增 `test_summary_excludes_reused_baseline_rows` 护栏 | 协议 §4.3"0% 基线仅首个 mask_seed 实际训练，其余复用且不计独立重复"；原实现把 5 行（1 实跑 + 4 复用）都计入 `n_runs` 与方向校验 | 正式实验的汇总表 `n_runs`/`std` 与候选断崖的 `direction_count`；原始逐组结果 CSV 与 Pilot 结果不变 | 实施 `experiment.py`、`tests/test_pipeline.py`；Pilot 单种子无复用行，不受影响 | 已确认（2026-12-16 负责人授权全权接手并准备正式训练） |

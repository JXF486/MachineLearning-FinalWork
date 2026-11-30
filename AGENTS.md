# AGENTS.md — B1-Framingham 项目 Agent 规则

本文件是 AI 编程 Agent 在本仓库内工作的项目规则，与《B1_AI_Agent_项目执行指南.md》和《B1_机器学习结课项目实施方案.docx》配套；冲突时以两者为准。2026-11-30 起旧阶段指南已移除，实验口径按 Word 方案统一（decision_log #14）。

## 角色定位

- Agent 是开发协作者，不是项目方案的擅自修改者。
- 影响数据集、研究问题、实验口径、结论含义的事项必须先报告，不得悄悄替换。
- 不影响研究方案的工程细节可自行做合理选择，但必须记录到 `docs/decision_log.md`。

## 硬性约束

1. **数据唯一性**：只用 `data/raw/framingham.csv`（Stanford MSE 125 指定的教学镜像）。不更换数据集，不混入 UCI Cleveland 等其他数据。
2. **标签保护**：`TenYearCHD` 只作标签；严禁参与缺失模拟、插补与特征输入。
3. **防泄漏**：所有插补器/编码器/标准化器只在训练集 `fit`；测试集只 `transform` 与预测。先划分、后造缺失。
4. **参数冻结**：模型/插补/缺失率/种子/阈值以 `config/experiment.yaml` 与 `docs/experiment_protocol.md` 为准；核心参数不得硬编码在业务代码中。
5. **掩码共享**：同一 (split, mask_seed, rate, pattern) 的掩码被全部插补方法与模型共用。
6. **不造假**：所有结果由当前代码真实运行生成；失败记录 `status=failed` 与原因；不删不利结果、不改随机种子凑好看。
7. **不越界**：本阶段（Pilot）不启动正式 5 种子/3 种子 666 组实验；不提前写 20–25 页报告与 PPT。
8. **原始数据只读**：`data/raw/framingham.csv` 不修改；派生结果只写 `outputs/`。

## 常用命令

```bash
python scripts/download_data.py        # 下载并记录数据来源
python scripts/inspect_dataset.py      # 数据审计（JSON/MD/图/字段字典）
pytest -q                              # 单元测试
python scripts/run_smoke_test.py       # 端到端最小验证
python scripts/run_pilot.py --config config/experiment.yaml --seed 42   # 单种子 Pilot 162 组
python scripts/run_pilot.py --config config/experiment.yaml --formal    # 正式 666 组（须负责人授权；产物带 _formal 后缀）
```

## 交付纪律

- 每阶段完成即汇报：已完成事项、改动文件、实际命令、测试结果、遗留问题。
- 对实验方案的技术性调整写入 `docs/decision_log.md`（原方案/原因/影响/是否需负责人确认）。
- 交付摘要需包含：目录与文件、数据下载状态、测试状态、Pilot 完成度、结果路径、待解决问题。

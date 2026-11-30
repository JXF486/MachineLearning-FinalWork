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

## 三人协作规范（AI Agent 必读；2026-11-30 补充）

本仓库是三人小组的**共享基线**（当前 Pilot 结果为基线样本，最终实验由全组改动完成后统一运行）。
每位成员带各自的 AI Agent 在**自己的分支**上增删改与创新，Agent 在协作场景下额外遵守：

### 分支与合并

1. 每位成员的 Agent 只在 `member-a/*`、`member-b/*`、`member-c/*` 前缀分支上工作；**禁止直接 push `main`**，禁止 force-push 任何分支。
2. 改动合入 `main` 一律通过 **Pull Request**；PR 描述必须写明：改动范围（哪些文件）、动机、是否触及实验口径（config/种子/数据集/指标）。
3. 请求合并前必须本地通过：`pytest -q` 全绿 + `python scripts/run_smoke_test.py` 13/13；未通过不得发起 PR。
4. 遇到合并冲突**不得自动取舍**：报告给自己的成员，由成员间协商解决；Agent 不得擅自删除他人改动。

### 文件归属边界

5. Agent 默认只修改本成员负责区域的文件（见 `docs/member_ownership.md` 的 A/B/C 归属表）；跨区域改动必须在 PR 描述中显著标注，由该文件归属成员评审确认。
6. `config/experiment.yaml` 与 `docs/decision_log.md` 是公共文件：任何参数改动必须同步记入 decision_log（改了什么、为什么、影响哪些实验）；成员指南（A/B/C 学习指南 md）中各自的"必会答辩问题"是改动合理性的第一道自查。
7. 新增模块/新文件先放入本成员区域，并在 `docs/member_ownership.md` 补登记归属。

### 实验与产物

8. 不在共享路径重跑会覆盖他人分析结果的实验；Pilot/正式结果 CSV 是生成产物，重跑依赖既有 `outputs/tables/archive/` 归档机制，不得手工删除历史结果。
9. **Agent 不得自行启动 `--formal` 正式实验**——须负责人（成员 A）明确授权后才可运行，运行日志与摘要随分支提交留档。
10. 禁止伪造指标、删除失败记录、调整随机种子凑结果；决策日志、结果归档与测试护栏不允许绕过。

### 多 Agent 协调

11. Agent 只操作自己成员的分支与本地工作区；不 pull / rebase / push 其他成员的分支。
12. 发现其他分支的代码问题：通过自己的成员转达对方，不直接修改他人分支；紧急问题（如泄漏、口径破坏）直接报告负责人。

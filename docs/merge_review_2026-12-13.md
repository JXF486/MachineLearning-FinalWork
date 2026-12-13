# B/C 合并复审报告（2026-12-13）

> 复审对象：`1dd19f5` 之后合入 `main` 的 PR #1（成员 B）与 PR #2（成员 C）。
> 复审人：成员 A（项目负责人）。本报告记录复审证据、结论与整改结果。

## 1. 提交与改动清单

| 提交 | 作者 | 归属 | 内容 |
|---|---|---|---|
| `16c43a7`（PR #1） | yangzimin123 | B | `data.py`、`split.py`、`missingness.py`、`inspect_dataset.py`、`01_data_exploration.ipynb`、`member_b_report_section.md`、`framingham.csv` |
| `75c6f64`（PR #2） | Wangqi284 | C | `imputers.py`、`preprocessing.py`、`__init__.py`、`test_imputers.py`、`run_imputation_error_experiment.py`、`plot_imputation_compare.py`、误差 CSV、两份结果 CSV、3 张 PNG、报告 docx |

- 两个 PR 共 23 个文件，**全部为新增，0 个既有文件被修改**；全部落在仓库根目录。
- 分支名为 `yangzimin123/main`、`Wangqi284/main`，不符合 `member-b/*`、`member-c/*` 约定；
  提交信息为 "Add files via upload"；`docs/decision_log.md` 无新增条目。

## 2. 复审结论

### ① 口径完整性：通过（正式代码未被改动）

`config/experiment.yaml`、`split.py`、`metrics.py`、`utils.py` 与基线逐字节一致：
split_seed=42、扩展 4 档 `[0.1–0.4]`、扩展种子 `[52,53,54]`、`model_seed=2026`、
0% 基线复用标记、断崖 0.05/0.02 + 4/5 方向校验均符合 decision_log #14。

### ② 归属边界：不合格

- B 未修改 `notebooks/01_data_exploration.ipynb`，而是另传根目录同名文件；
- C 未修改 `tests/test_imputers.py`，而是另传根目录副本；
- 两人均上传了与 `src/b1_framingham/` 同名的平行模块（`data/split/missingness/imputers/preprocessing`），
  接口与常量名不同；
- C 上传的根目录 `__init__.py` 不在任何成员归属表中，且改变了 pytest 的包收集行为；
- C 将 A 归属的 `main_pilot_results.csv`、`main_summary_by_rate.csv` 复制到根目录；
- B 将 `framingham.csv` 提交入库，违反"原始数据不入 Git"；
- 无 decision_log 记录、无 `member_ownership.md` 登记。

### ③ 代码质量

- **测试**：B 无新增测试；C 的 `test_imputers.py` 位于根目录，不被 `testpaths=["tests"]` 收集，
  显式运行也因 `ImportError: cannot import name 'IMPUTER_NAMES'` 与 API 不兼容而失败。
- **无伪造数据**：C 的根目录 `main_pilot_results.csv` 与 A 的 90 行正式结果逐组对齐
  （AUC 最大差 0.0）；B 报告中的数据集统计与实测一致。
- **无绝对路径/硬编码用户目录**。
- **口径自创**：B 的 `analyze_missingness.py` 测试集用 seed=43；C 的脚本测试集用 `seed+1000`、
  插补器 `random_state=mask_seed`、掩码非嵌套；C 的 `__ALL__` 原始量纲 MAE 混合了不同量纲。

### ④ 交付完整性

- B 的 EDA 由 4 格扩充到 12 格，但未执行，且调用 `"mcar"/"concentrated"` 与正式模式名不符。
- C 的插补算法说明与误差分析在档，结论与数据自洽；但其误差分析基于"先标准化后插补"的
  平行实现，与正式 `median_mode`（先插补后标准化）不一致，导致"迭代在 0.4 起被反超"
  的结论与正式误差表相反。

## 3. 关键回归

根目录 `__init__.py` 使 pytest 将仓库根识别为 `Package`，在每个用例 setup 时执行
`importtestmodule(root/"__init__.py")`，触发相对导入 `ImportError`：

| 版本 | pytest 结果 |
|---|---|
| `1dd19f5`（基线） | 70 passed + 1 skipped（worktree 无真实数据；真实仓库为 71 passed） |
| `2f6d7a6`（仅 B） | 70 passed + 1 skipped |
| `2994b78`（并入 C） | **71 errors** |

## 4. 验证（整改前）

| 命令 | 结果 |
|---|---|
| `pytest` | 71 errors |
| `run_smoke_test.py` | 13/13 |
| Pilot 162 组 | 既有 `pilot_run_summary.json`：162 success / 0 failed，未重跑 |
| 数据 SHA-256 | `63618ce2…3e06` 未变 |
| 依赖 | `requirements.txt` 未变，`pip check` 无冲突 |

## 5. 整改结果（2026-12-13，负责人授权）

1. 删除根 `__init__.py`、`git rm --cached` 根 `framingham.csv`，`.gitignore` 增加根级规则
   → `pytest` **71 passed**、冒烟 **13/13**。
2. 归位并修正交付物：
   - `notebooks/01_data_exploration.ipynb`：改用正式模式名/统计键/`CONTINUOUS_COLS`，
     输出到 `outputs/{tables,figures}/eda`，已用 nbconvert 执行通过（6 个代码单元、0 错误）；
   - `scripts/analyze_missingness.py`：改用正式 API，输出到 `outputs/*/eda`，已运行；
   - `docs/report_sections/`：存放 B 的 md 与 C 的 docx，并附使用说明；
   - `analysis/`：C 的 5 种子误差分析改用正式 split/mask/preprocessor 重算，
     明确标注"探索性、非正式"，并附 README 说明与正式表的差异。
3. 删除与 `src/` 同名的平行副本、根目录重复结果表与 `test_imputers.py` 副本。
4. 更新 `docs/member_ownership.md` 与 `docs/decision_log.md` #15。

## 6. 遗留事项（由 B/C 在各自分支完成）

- B：在已归位的 Notebook 基础上补充字段分布/缺失交叉分析的文字解读；脚本输出与报告路径已对齐。
- C：按正式误差表更新 docx 5.C.1 的数值与结论；补 5.C.3 扩展实验章节；确认是否把
  `keep_empty_features` 等实现细节写入算法说明。
- 全员：报告统稿前复核 `outputs/tables/imputation_error_summary.csv` 与
  `analysis/` 的表述边界，避免把探索性数字写成正式结论。

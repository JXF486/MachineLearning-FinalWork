# docs/report_sections/ —— 成员供稿原稿

本目录保存 B/C 交来的报告章节原稿，便于统稿时直接取用。**原稿不等于定稿**：
引用前请对照仓库内的正式结果表。

| 文件 | 作者 | 对应章节 | 状态 |
|---|---|---|---|
| `member_b_report_section.md` | 成员 B | §二 数据集与预处理 | 数值已核对（4,240 行 / 644 正例 / 645 自然缺失 / 3,392+848 划分），路径已改为 `outputs/` |
| `成员C_插补方法报告部分.docx` | 成员 C | §三 算法介绍（插补）+ §五 插补误差 | 算法说明可用；5.C.1 数值与结论需按正式表更新；5.C.3 扩展实验仍为【待填入】 |

## 使用注意（2026-12-13 负责人复审）

1. **C 的 5.C.1 误差数字来自其独立实现**（对所有方法先标准化后插补），与正式协议
   （`median_mode` 先插补后标准化）不同。正式口径下迭代插补在 0.1–0.9 全程误差最低，
   而 C 原稿写的是“0.4 起被中位数反超”。定稿时必须以
   `outputs/tables/imputation_error_summary.csv` 为准。差异说明见 `analysis/README.md` §4。
2. **B 的路径引用**已由 `results/…` 修正为 `outputs/tables/eda/…` 与
   `outputs/figures/eda/…`；对应产物由 `python scripts/analyze_missingness.py` 生成。
3. C 原稿提到的 5 种子误差表已按正式口径重算，落在
   `analysis/imputation_error_summary_5seed.csv`（探索性，非正式结果）。

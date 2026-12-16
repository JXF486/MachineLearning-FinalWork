# docs/report_sections/ —— 成员供稿原稿

本目录保存 B/C 交来的报告章节原稿，便于统稿时直接取用。**原稿不等于定稿**：
引用前请对照仓库内的正式结果表。

| 文件 | 作者 | 对应章节 | 状态 |
|---|---|---|---|
| `member_b_report_section.md` | 成员 B | §二 数据集与预处理 | 已核对：数值与数据实测一致，含 2.5 节；路径为 `outputs/` |
| `成员C_插补方法报告部分.docx` | 成员 C | §三 算法介绍（插补）+ §五 插补误差 | 2026-12-15 已按正式表更新 5.C.1/5.C.3；负责人复核修正两处区间端点（0.619–0.755、0.648–0.777） |

## 使用注意（2026-12-16 更新）

1. C 的 5.C.1 已改为正式表口径（迭代插补 0.1–0.9 全程 MAE 最低），旧稿“0.4 起被反超”已作废；
   负责人复核时将两处区间端点改为 0.619–0.755 与 0.648–0.777，其余数值与
   `outputs/tables/imputation_error_summary.csv` 一致。
2. B 的路径引用已为 `outputs/tables/eda/…` 与 `outputs/figures/eda/…`；对应产物由
   `python scripts/analyze_missingness.py` 与 Notebook 生成。
3. C 原稿提到的 5 种子误差表已按正式口径重算，落在
   `analysis/imputation_error_summary_5seed.csv`（探索性，非正式结果）。

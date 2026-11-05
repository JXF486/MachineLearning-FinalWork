"""数据集审计入口：字段、样本量、标签分布、自然缺失率、重复行、数值范围。

输出:
- outputs/reports/dataset_audit.json / dataset_audit.md
- outputs/figures/01_missingness_by_feature.png
- outputs/figures/02_target_distribution.png
- docs/data_dictionary.md（字段字典：含义 + 实测统计）
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd  # noqa: E402

from b1_framingham import data as data_mod  # noqa: E402
from b1_framingham.config import load_config, project_root, resolve_path  # noqa: E402
from b1_framingham.plotting import plot_missingness_by_feature, plot_target_distribution  # noqa: E402
from b1_framingham.utils import dump_json, get_versions, sha256_of_file  # noqa: E402

FIELD_MEANINGS = {
    "male": ("性别", "categorical (binary)"),
    "age": ("年龄（岁）", "continuous"),
    "education": ("教育水平（1–4，有序类别）", "categorical (ordinal)"),
    "currentSmoker": ("是否当前吸烟", "categorical (binary)"),
    "cigsPerDay": ("每日吸烟支数", "continuous"),
    "BPMeds": ("是否服用降压药", "categorical (binary)"),
    "prevalentStroke": ("是否有既往卒中史", "categorical (binary)"),
    "prevalentHyp": ("是否患有高血压", "categorical (binary)"),
    "diabetes": ("是否患有糖尿病", "categorical (binary)"),
    "totChol": ("总胆固醇 (mg/dL)", "continuous"),
    "sysBP": ("收缩压 (mmHg)", "continuous"),
    "diaBP": ("舒张压 (mmHg)", "continuous"),
    "BMI": ("身体质量指数", "continuous"),
    "heartRate": ("心率 (次/分)", "continuous"),
    "glucose": ("血糖 (mg/dL)", "continuous"),
    "TenYearCHD": ("10年内是否发生冠心病（标签，不得插补/遮蔽）", "target"),
}


def audit_markdown(audit: dict, ref_check: dict, sha256: str, versions: dict) -> str:
    lines = [
        "# Framingham 数据集审计报告",
        "",
        f"- 审计对象: `data/raw/framingham.csv`",
        f"- SHA-256: `{sha256}`",
        f"- 样本量: {audit['n_rows']} 行 × {audit['n_feature_cols']} 个预测特征 + 1 个标签",
        f"- 重复行（仅统计报告，不自动删除）: {audit['duplicate_rows']}",
        f"- 全表自然缺失单元: {audit['total_missing_cells']} / {audit['total_feature_cells']}"
        f"（{audit['natural_missing_rate_overall'] * 100:.2f}%）",
        f"- 标签: 正类 {audit['target']['n_positive']}（{audit['target']['positive_rate'] * 100:.2f}%），"
        f"负类 {audit['target']['n_negative']}（{audit['target']['negative_rate'] * 100:.2f}%），"
        f"缺失 {audit['target']['n_missing']} 个",
        f"- 运行环境: Python {versions['python_version']}, pandas {versions['pandas_version']}",
        "",
        "## 版本参考值核对（信息性，不作为通过标准）",
        "",
        f"- 参考值: {ref_check['reference']}",
        f"- 核对结果: {json.dumps(ref_check['checks'], ensure_ascii=False)}",
        f"- 说明: {ref_check['note']}",
        "",
        "## 分列统计",
        "",
        "| 字段 | 含义 | 处理分组 | 类型 | 缺失数 | 缺失率 | 唯一值 | 最小值 | Q1 | 中位数 | Q3 | 最大值 |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for col, s in audit["per_column"].items():
        meaning, group = FIELD_MEANINGS.get(col, ("", ""))
        vals = [
            f"{s['min']:.2f}" if s.get("min") is not None else "—",
            f"{s['q1']:.2f}" if s.get("q1") is not None else "—",
            f"{s['median']:.2f}" if s.get("median") is not None else "—",
            f"{s['q3']:.2f}" if s.get("q3") is not None else "—",
            f"{s['max']:.2f}" if s.get("max") is not None else "—",
        ]
        lines.append(
            f"| {col} | {meaning} | {group} | {s['dtype']} | {s['missing_count']} "
            f"| {s['missing_rate'] * 100:.2f}% | {s['n_unique']} "
            f"| {vals[0]} | {vals[1]} | {vals[2]} | {vals[3]} | {vals[4]} |"
        )
    lines += [
        "",
        "## 口径说明",
        "",
        "- 本报告统计的是 CSV 中已有的 **自然缺失**；后续实验中的 0% 指不额外制造模拟缺失，"
        "不表示数据完全无缺失。",
        "- 标签列 TenYearCHD 完整且仅含 0/1；任何缺失模拟、插补与特征处理均不作用于标签。",
        "- 连续特征 8 个、类别特征 7 个，与 `config/experiment.yaml` 一致。",
        "",
    ]
    return "\n".join(lines)


def data_dictionary_markdown(audit: dict) -> str:
    lines = [
        "# 数据字段字典（docs/data_dictionary.md）",
        "",
        "字段含义与处理分组依据已冻结的实验方案（docs/experiment_protocol.md）；",
        "统计值由 `scripts/inspect_dataset.py` 从实际数据自动生成。",
        "",
        "| 字段 | 含义 | 处理分组 | 缺失数 | 缺失率 | 唯一值数 |",
        "|---|---|---|---:|---:|---:|",
    ]
    group_map = {c: "continuous" for c in audit["continuous_cols"]}
    group_map.update({c: "categorical" for c in audit["categorical_cols"]})
    for col, s in audit["per_column"].items():
        meaning, declared = FIELD_MEANINGS.get(col, ("", ""))
        grp = "target" if col == "TenYearCHD" else group_map.get(col, declared)
        lines.append(
            f"| {col} | {meaning} | {grp} | {s['missing_count']} | {s['missing_rate'] * 100:.2f}% "
            f"| {s['n_unique']} |"
        )
    lines += [
        "",
        "## 处理规则摘要",
        "",
        "- 连续变量（8）: 参与中位数 / KNN / 迭代三种插补比较；按模型需要做训练集拟合的标准化。",
        "- 二元变量（6）: 三种方案统一训练集众数插补，保持 0/1 表示。",
        "- education（有序类别）: 训练集众数插补后 One-Hot 编码（handle_unknown=ignore）。",
        "- TenYearCHD: 仅作标签 y；严禁参与缺失模拟、插补与特征输入。",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Framingham 数据集审计")
    parser.add_argument("--config", default=None, help="配置文件路径（默认自动查找）")
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = project_root(cfg)
    data_path = resolve_path(cfg, cfg["paths"]["data"])
    if not data_path.is_file():
        print(f"[audit] 数据文件不存在: {data_path}")
        print("[audit] 请先运行: python scripts/download_data.py")
        return 2

    X, y = data_mod.load_dataset(data_path)
    audit = data_mod.audit_dataset(X, y)
    ref_check = data_mod.reference_check(audit)
    audit["reference_check"] = ref_check
    audit["sha256"] = sha256_of_file(data_path)
    audit["dropped_index_cols"] = list(X.attrs.get("dropped_index_cols", []))
    audit["source_path"] = str(data_path)
    audit["versions"] = get_versions()

    # 交叉校验：配置特征分组与实际数据一致
    cfg_cols = set(cfg["features"]["continuous"]) | set(cfg["features"]["categorical"])
    data_cols = set(X.columns)
    audit["config_feature_match"] = bool(cfg_cols == data_cols)
    if not audit["config_feature_match"]:
        print(f"[audit][错误] 配置特征与数据字段不一致: 配置-数据={cfg_cols - data_cols}, 数据-配置={data_cols - cfg_cols}")
        return 3

    reports_dir = root / "outputs" / "reports"
    figures_dir = root / "outputs" / "figures"
    docs_dir = root / "docs"
    for d in (reports_dir, figures_dir, docs_dir):
        d.mkdir(parents=True, exist_ok=True)

    dump_json(audit, reports_dir / "dataset_audit.json")
    md = audit_markdown(audit, ref_check, audit["sha256"], audit["versions"])
    (reports_dir / "dataset_audit.md").write_text(md, encoding="utf-8")

    fig1 = plot_missingness_by_feature(audit, figures_dir / "01_missingness_by_feature.png")
    fig2 = plot_target_distribution(audit, figures_dir / "02_target_distribution.png")
    (docs_dir / "data_dictionary.md").write_text(data_dictionary_markdown(audit), encoding="utf-8")

    print("[audit] ===== 数据审计摘要 =====")
    print(f"  样本量: {audit['n_rows']} 行 × {audit['n_feature_cols']} 特征 + 1 标签")
    print(f"  标签分布: 正类 {audit['target']['n_positive']} ({audit['target']['positive_rate'] * 100:.2f}%), "
          f"负类 {audit['target']['n_negative']}")
    print(f"  自然缺失单元: {audit['total_missing_cells']} ({audit['natural_missing_rate_overall'] * 100:.2f}%)")
    print(f"  重复行: {audit['duplicate_rows']}（仅报告，不删除）")
    print(f"  配置特征与数据一致: {audit['config_feature_match']}")
    print(f"  参考值核对: {audit['reference_check']['checks']}")
    print(f"  输出: {reports_dir / 'dataset_audit.json'}")
    print(f"        {reports_dir / 'dataset_audit.md'}")
    print(f"        {fig1}")
    print(f"        {fig2}")
    print(f"        {docs_dir / 'data_dictionary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

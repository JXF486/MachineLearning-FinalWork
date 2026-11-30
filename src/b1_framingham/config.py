"""统一实验配置的读取与校验。

所有核心参数只能从 config/experiment.yaml 读取，禁止在代码中散落硬编码。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

VALID_IMPUTERS = ("median_mode", "knn", "iterative")
VALID_MODELS = ("logistic_regression", "random_forest", "mlp")
VALID_PATTERNS = ("mcar_all_features", "concentrated_key_features")


def find_config_path(explicit: str | Path | None = None) -> Path:
    """定位 config/experiment.yaml。

    优先使用显式路径；否则从当前目录逐级向上查找（脚本可从任意目录调用）。
    """
    if explicit is not None:
        p = Path(explicit).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"指定配置文件不存在: {p}")
        return p
    for start in [Path.cwd(), *Path.cwd().parents]:
        cand = start / "config" / "experiment.yaml"
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "未找到 config/experiment.yaml；请从项目根目录运行，或用 --config 显式指定。"
    )


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """读取并校验 YAML 配置；返回普通 dict。"""
    cfg_path = find_config_path(path)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"配置文件格式错误（顶层必须为映射）: {cfg_path}")
    validate_config(cfg)
    cfg["_config_path"] = str(cfg_path)
    cfg["_project_root"] = str(cfg_path.parent.parent)
    return cfg


def project_root(cfg: dict[str, Any]) -> Path:
    return Path(cfg["_project_root"])


def resolve_path(cfg: dict[str, Any], rel: str) -> Path:
    """把配置中的相对路径解析为基于项目根目录的绝对路径。"""
    p = Path(rel)
    return p if p.is_absolute() else project_root(cfg) / p


def validate_config(cfg: dict[str, Any]) -> None:
    """校验配置合法性；不合法时抛出 ValueError 并说明原因。"""
    for section in ("project", "paths", "split", "features", "experiment", "imputers", "models", "metrics"):
        if section not in cfg:
            raise ValueError(f"配置缺少必需节: [{section}]")

    # ---- 路径 ----
    if "data" not in cfg["paths"] or "output" not in cfg["paths"]:
        raise ValueError("paths 节必须包含 data 与 output。")

    # ---- 划分 ----
    split = cfg["split"]
    ts = split.get("test_size")
    if not (isinstance(ts, (int, float)) and 0.0 < ts < 1.0):
        raise ValueError(f"split.test_size 必须在 (0,1) 内，当前为 {ts!r}")
    if not isinstance(split.get("random_state"), int):
        raise ValueError("split.random_state 必须为整数。")
    if split.get("stratify") is not True:
        raise ValueError("本项目要求分层划分：split.stratify 必须为 true。")

    # ---- 特征 ----
    feats = cfg["features"]
    for key in ("continuous", "categorical", "key_clinical"):
        cols = feats.get(key)
        if not isinstance(cols, list) or not cols:
            raise ValueError(f"features.{key} 必须为非空列表。")
        if len(set(cols)) != len(cols):
            raise ValueError(f"features.{key} 存在重复列名。")
    cont, cat, key = feats["continuous"], feats["categorical"], feats["key_clinical"]
    if set(cont) & set(cat):
        raise ValueError("continuous 与 categorical 列不能重叠。")
    if not set(key) <= set(cont):
        raise ValueError("key_clinical 必须是 continuous 的子集（8 个关键连续临床特征）。")

    target = cfg["project"].get("target_column")
    if not target:
        raise ValueError("project.target_column 必须指定。")
    if target in cont or target in cat or target in key:
        raise ValueError("目标列不得出现在特征分组中。")

    # ---- 实验参数 ----
    exp = cfg["experiment"]
    for key_name in (
        "main_missing_rates",
        "extension_missing_rates",
        "pilot_mask_seeds",
        "main_mask_seeds",
        "extension_mask_seeds",
    ):
        vals = exp.get(key_name)
        if not isinstance(vals, list) or not vals:
            raise ValueError(f"experiment.{key_name} 必须为非空列表。")
    for rate_name in ("main_missing_rates", "extension_missing_rates"):
        for r in exp[rate_name]:
            if not (isinstance(r, (int, float)) and 0.0 <= r <= 1.0):
                raise ValueError(f"{rate_name} 中的缺失率 {r!r} 超出 [0, 1] 范围。")
    if exp.get("main_pattern") not in VALID_PATTERNS:
        raise ValueError(f"main_pattern 非法: {exp.get('main_pattern')!r}")
    for pat in exp.get("extension_patterns", []):
        if pat not in VALID_PATTERNS:
            raise ValueError(f"extension_patterns 含非法模式: {pat!r}")
    for seed_list in ("pilot_mask_seeds", "main_mask_seeds", "extension_mask_seeds"):
        for s in exp[seed_list]:
            if not isinstance(s, int):
                raise ValueError(f"{seed_list} 必须全部为整数。")

    # ---- 插补器 ----
    imputers = cfg["imputers"]
    for name in VALID_IMPUTERS:
        if name not in imputers:
            raise ValueError(f"imputers 缺少 {name} 的参数配置。")
    if imputers["knn"].get("n_neighbors", 0) < 1:
        raise ValueError("knn.n_neighbors 必须 >= 1。")
    if imputers["iterative"].get("max_iter", 0) < 1:
        raise ValueError("iterative.max_iter 必须 >= 1。")

    # ---- 模型 ----
    models = cfg["models"]
    for name in VALID_MODELS:
        if name not in models:
            raise ValueError(f"models 缺少 {name} 的参数配置。")
    if not isinstance(models.get("model_seed"), int):
        raise ValueError("models.model_seed 必须为整数（Word 方案冻结 model_seed=2026）。")

    # ---- 指标 ----
    metrics = cfg["metrics"]
    thr = metrics.get("threshold")
    if not (isinstance(thr, (int, float)) and 0.0 < thr < 1.0):
        raise ValueError(f"metrics.threshold 必须在 (0,1) 内，当前为 {thr!r}")
    if metrics.get("primary") != "roc_auc":
        raise ValueError("本项目主指标固定为 roc_auc。")

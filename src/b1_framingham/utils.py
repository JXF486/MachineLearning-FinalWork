"""通用工具：日志、路径、随机种子派生、哈希、版本记录。"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# 模型随机状态由 mask_seed 确定性派生，公式固定并写入实验协议文档。
MODEL_SEED_OFFSET = 2026
MODEL_SEED_MULTIPLIER = 1_000_003
MODEL_SEED_MODULUS = 2**31 - 1


def derive_model_seed(mask_seed: int) -> int:
    """从 mask_seed 确定性派生模型随机状态（可复现且写入结果文件）。"""
    return (mask_seed * MODEL_SEED_MULTIPLIER + MODEL_SEED_OFFSET) % MODEL_SEED_MODULUS


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def local_timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def sha256_of_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def setup_logger(name: str, log_file: str | Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """带控制台与文件双输出的日志器；重复调用不会叠加 handler。"""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if logger.handlers:
        return logger
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", "%H:%M:%S")
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    logger.addHandler(console)
    if log_file is not None:
        ensure_dir(Path(log_file).parent)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(fh)
    logger.propagate = False
    return logger


def get_versions() -> dict[str, str]:
    """当前运行环境的关键软件版本（写入结果与报告，保证可追溯）。"""
    def _ver(pkg: str) -> str:
        try:
            return importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            return "unknown"

    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy_version": _ver("numpy"),
        "pandas_version": _ver("pandas"),
        "scikit_learn_version": _ver("scikit-learn"),
        "matplotlib_version": _ver("matplotlib"),
        "b1_framingham_version": _ver("b1-framingham"),
    }


def to_native(obj: Any) -> Any:
    """递归把 numpy 标量/数组转换为 JSON 可序列化的原生 Python 类型。"""
    import numpy as np

    if isinstance(obj, dict):
        return {str(k): to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_native(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return to_native(obj.tolist())
    if isinstance(obj, float):
        return obj if json_finite(obj) else None
    return obj


def json_finite(v: float) -> bool:
    import math

    return math.isfinite(v)


def dump_json(obj: Any, path: str | Path) -> None:
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_native(obj), f, ensure_ascii=False, indent=2)

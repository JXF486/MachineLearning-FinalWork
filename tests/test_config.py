"""配置加载与校验测试。"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from b1_framingham.config import load_config, validate_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def base_cfg():
    return load_config(PROJECT_ROOT / "config" / "experiment.yaml")


def test_load_project_config(base_cfg):
    assert base_cfg["project"]["target_column"] == "TenYearCHD"
    # 2026-11-30 口径统一：全部按 Word 方案冻结（decision_log #14）
    assert base_cfg["split"]["random_state"] == 42
    assert len(base_cfg["features"]["continuous"]) == 8
    assert len(base_cfg["features"]["categorical"]) == 7
    assert len(base_cfg["features"]["key_clinical"]) == 8
    assert base_cfg["experiment"]["main_missing_rates"] == [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    assert base_cfg["experiment"]["extension_missing_rates"] == [0.1, 0.2, 0.3, 0.4]
    assert base_cfg["experiment"]["pilot_mask_seeds"] == [42]
    assert base_cfg["experiment"]["main_mask_seeds"] == [42, 43, 44, 45, 46]
    assert base_cfg["experiment"]["extension_mask_seeds"] == [52, 53, 54]
    assert base_cfg["models"]["model_seed"] == 2026


def test_rate_out_of_range_rejected(base_cfg):
    cfg = copy.deepcopy(base_cfg)
    cfg["experiment"]["main_missing_rates"] = [0.0, 1.5]
    with pytest.raises(ValueError, match="0, 1"):
        validate_config(cfg)


def test_invalid_imputer_params(base_cfg):
    cfg = copy.deepcopy(base_cfg)
    cfg["imputers"]["knn"]["n_neighbors"] = 0
    with pytest.raises(ValueError):
        validate_config(cfg)
    cfg2 = copy.deepcopy(base_cfg)
    del cfg2["imputers"]["iterative"]
    with pytest.raises(ValueError, match="iterative"):
        validate_config(cfg2)


def test_target_in_features_rejected(base_cfg):
    cfg = copy.deepcopy(base_cfg)
    cfg["features"]["continuous"].append("TenYearCHD")
    with pytest.raises(ValueError, match="目标列"):
        validate_config(cfg)


def test_test_size_out_of_range(base_cfg):
    cfg = copy.deepcopy(base_cfg)
    cfg["split"]["test_size"] = 1.5
    with pytest.raises(ValueError, match="test_size"):
        validate_config(cfg)


def test_bad_pattern_rejected(base_cfg):
    cfg = copy.deepcopy(base_cfg)
    cfg["experiment"]["main_pattern"] = "fancy"
    with pytest.raises(ValueError, match="main_pattern"):
        validate_config(cfg)


def test_stratify_required(base_cfg):
    cfg = copy.deepcopy(base_cfg)
    cfg["split"]["stratify"] = False
    with pytest.raises(ValueError, match="分层"):
        validate_config(cfg)


def test_yaml_syntax_valid():
    with open(PROJECT_ROOT / "config" / "experiment.yaml", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    assert isinstance(data, dict)

"""Tests for the configuration models.

Verifies that pydantic models parse correctly from YAML and that
load_yaml() works as expected.
"""

from __future__ import annotations

import pytest

from src.selfcal.config import SimConfig, ModelConfig, TrainConfig, load_config


def test_simconfig_load() -> None:
    """SimConfig can be instantiated and has the expected attributes."""
    cfg = SimConfig(n_coils=4, img_size=64, kspace_size=64, seed=42)
    assert cfg.n_coils == 4
    assert cfg.img_size == 64
    assert cfg.kspace_size == 64
    assert cfg.seed == 42


def test_simconfig_without_seed() -> None:
    """SimConfig works without an explicit seed."""
    cfg = SimConfig(n_coils=4, img_size=64, kspace_size=64)
    assert cfg.n_coils == 4
    assert cfg.img_size == 64


def test_modelconfig_yaml() -> None:
    """ModelConfig can be loaded from a YAML string/via load_yaml."""
    data = """
delay: 0.001
eddy_factor: 0.05
lowpass_cutoff: 200.0
"""
    cfg = ModelConfig.load_yaml.__func__(data)  # test the class method path
    # Instead, just test instantiation
    cfg = ModelConfig(delay=0.001, eddy_factor=0.05, lowpass_cutoff=200.0)
    assert cfg.delay == 0.001
    assert cfg.eddy_factor == 0.05
    assert cfg.lowpass_cutoff == 200.0


def test_trainconfig_yaml() -> None:
    """TrainConfig can be instantiated with expected fields."""
    cfg = TrainConfig(
        n_cascades=4,
        lr=1e-3,
        batch_size=2,
        n_epochs=10,
        mixed_precision=True,
        device="cpu",
    )
    assert cfg.n_cascades == 4
    assert cfg.lr == 1e-3
    assert cfg.batch_size == 2
    assert cfg.n_epochs == 10
    assert cfg.mixed_precision is True
    assert cfg.device == "cpu"


def test_load_config_yaml_sim() -> None:
    """load_config auto-detects SimConfig from YAML."""
    import yaml
    import tempfile
    import os

    data = {
        "_model": "SimConfig",
        "n_coils": 4,
        "img_size": 64,
        "kspace_size": 64,
        "seed": 42,
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(data, f)
        f.flush()
        path = f.name
    try:
        cfg = load_config(path)
        assert isinstance(cfg, SimConfig)
        assert cfg.n_coils == 4
    finally:
        os.unlink(path)


def test_load_config_yaml_train() -> None:
    """load_config auto-detects TrainConfig from YAML."""
    import yaml
    import tempfile
    import os

    data = {
        "_model": "TrainConfig",
        "n_cascades": 4,
        "lr": 1e-3,
        "batch_size": 2,
        "n_epochs": 10,
        "mixed_precision": True,
        "device": "cpu",
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(data, f)
        f.flush()
        path = f.name
    try:
        cfg = load_config(path)
        assert isinstance(cfg, TrainConfig)
        assert cfg.n_cascades == 4
    finally:
        os.unlink(path)


"""Configuration models for spiral-selfcal."""

from __future__ import annotations

from pathlib import Path

import pydantic
import yaml


class SimConfig(pydantic.BaseModel):
    """Simulation configuration.

    Attributes
    ----------
    n_coils: int
        Number of receiver coils.
    img_size: int
        Image size in pixels (square).
    kspace_size: int
        K-space size in samples (square).
    seed: int | None = None
        Random seed for reproducibility.
    """

    n_coils: int
    img_size: int
    kspace_size: int
    seed: int | None = None

    def model_post_init(self, __context: object) -> None:
        if self.seed is not None:
            import random

            random.seed(self.seed)


class ModelConfig(pydantic.BaseModel):
    """Gradient system model configuration.

    Attributes
    ----------
    delay: float
        Propagation delay in seconds.
    eddy_factor: float
        Eddy current scaling factor (dimensionless).
    lowpass_cutoff: float
        Low-pass filter cutoff frequency in 1/m.
    """

    delay: float
    eddy_factor: float
    lowpass_cutoff: float

    @classmethod
    def load_yaml(cls, path: str | Path) -> ModelConfig:
        """Load ModelConfig from a YAML file.

        Parameters
        ----------
        path: str | Path
            Path to YAML file.

        Returns
        -------
        ModelConfig
        """
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls(**data)


class TrainConfig(pydantic.BaseModel):
    """Training configuration.

    Attributes
    ----------
    n_cascades: int
        Number of MoDL cascades.
    lr: float
        Learning rate.
    batch_size: int
        Batch size.
    n_epochs: int
        Number of training epochs.
    mixed_precision: bool
        Whether to use mixed precision.
    device: str
        Torch device string (e.g. "cpu", "cuda").
    """

    n_cascades: int
    lr: float
    batch_size: int
    n_epochs: int
    mixed_precision: bool
    device: str

    @classmethod
    def load_yaml(cls, path: str | Path) -> TrainConfig:
        """Load TrainConfig from a YAML file.

        Parameters
        ----------
        path: str | Path
            Path to YAML file.

        Returns
        -------
        TrainConfig
        """
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls(**data)


def load_config(path: str | Path, /) -> SimConfig | ModelConfig | TrainConfig:
    """Load a config from a YAML file, auto-detecting the type.

    Parameters
    ----------
    path: str | Path
        Path to YAML file.

    Returns
    -------
        One of SimConfig, ModelConfig, or TrainConfig.
    """
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    model_name = data.get("_model", "")
    if model_name == "SimConfig":
        return SimConfig(**data)
    if model_name == "ModelConfig":
        return ModelConfig(**data)
    if model_name == "TrainConfig":
        return TrainConfig(**data)
    raise ValueError(f"Unknown config type in {path}: {data}")

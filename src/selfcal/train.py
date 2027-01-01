"""Generic training loop with autocast, grad clipping, and optional MLflow — STUB.

Placeholder for the core training infrastructure for training spiral-selfcal
reconstruction models on simulated or real MRI data.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import TrainConfig


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    *,
    scaler: torch.amp.GradScaler | None = None,
    grad_clip: float = 1.0,
) -> float:
    """Run one epoch of training — STUB.

    Parameters
    ----------
    model: nn.Module
        The reconstruction network.
    loader: DataLoader
        Dataset loader.
    optimizer: torch.optim.Optimizer
        Optimizer.
    criterion: nn.Module
        Loss function (e.g. MSE or L1).
    device: torch.device
        Device to run on.
    scaler: Optional[torch.amp.GradScaler]
        Gradient scaler for mixed precision.
    grad_clip: float
        Value for gradient clipping.

    Returns
    -------
    loss: float
        Average training loss for the epoch.
    """
    raise NotImplementedError(
        "TODO(niklas), week 5: train_one_epoch not implemented yet — "
        "forward pass with NUFFT operator, mixed precision, and gradient clipping pending."
    )


def train_loop(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    config: TrainConfig,
    checkpoint_dir: str | Path,
    *,
    use_mlflow: bool = False,
) -> None:
    """Main training loop — STUB.

    Parameters
    ----------
    model: nn.Module
        Network to train.
    train_loader: DataLoader
        Training data.
    val_loader: DataLoader, optional
        Validation data.
    config: TrainConfig
        Training hyperparameters.
    checkpoint_dir: str | Path
        Where to save model checkpoints.
    use_mlflow: bool, default False
        Whether to track experiments with MLflow.
    """
    raise NotImplementedError(
        "TODO(niklas), week 5: train_loop not implemented yet — "
        "optimizer setup, epoch loop, validation, checkpointing, and MLflow logging pending."
    )


if __name__ == "__main__":
    # Smoke test
    import sys

    sys.exit(0 if hasattr(train_one_epoch, "__name__") else 1)

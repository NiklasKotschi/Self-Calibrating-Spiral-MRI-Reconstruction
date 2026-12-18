"""Generic training loop with autocast, grad clipping, and optional MLflow.

Provides the core training infrastructure for training spiral-selfcal
reconstruction models on simulated or real MRI data.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import TrainConfig


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    *,
    scaler: Optional[torch.amp.GradScaler] = None,
    grad_clip: float = 1.0,
) -> float:
    """Run one epoch of training.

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
    model.train()
    total_loss = 0.0

    for batch_idx, (kspace, target_img, trajectory) in enumerate(loader):
        kspace = kspace.to(device)
        target_img = target_img.to(device)
        trajectory = trajectory.to(device)

        optimizer.zero_grad()

        # Forward pass with mixed precision
        with torch.amp.autocast(device_type=device.type, enabled=scaler is not None):
            # Forward pass needs the NUFFT operator which is created per-batch
            # or passed in if fixed.
            from .physics.operators import create_operator
            n_coils = kspace.shape[1]
            op = create_operator(trajectory[0], n_coils=n_coils) # simplify: assume same traj for batch

            pred_img = model(kspace, op)
            loss = criterion(pred_img, target_img)

        # Backward pass
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def train_loop(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    config: TrainConfig,
    checkpoint_dir: str | Path,
    *,
    use_mlflow: bool = False,
) -> None:
    """Main training loop.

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
    device = torch.device(config.device)
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    criterion = nn.MSELoss()
    scaler = torch.amp.GradScaler(enabled=config.mixed_precision)

    checkpoint_path = Path(checkpoint_dir)
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    print(f"Starting training for {config.n_epochs} epochs on {device}...")

    if use_mlflow:
        import mlflow
        mlflow.log_params(config.model_dump())

    for epoch in range(config.n_epochs):
        start_time = time.time()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device,
            scaler=scaler if config.mixed_precision else None
        )

        epoch_time = time.time() - start_time
        print(f"Epoch {epoch+1}/{config.n_epochs}: "
              f"Loss={train_loss:.6f}, Time={epoch_time:.1f}s")

        if use_mlflow:
            import mlflow
            mlflow.log_metric("train_loss", train_loss, step=epoch)

        # Save checkpoint
        if (epoch + 1) % 5 == 0 or (epoch + 1) == config.n_epochs:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": train_loss,
                },
                checkpoint_path / f"checkpoint_epoch_{epoch+1}.pt",
            )


if __name__ == "__main__":
    # Smoke test
    print("train module loaded successfully")

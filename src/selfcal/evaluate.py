"""Evaluation loop: runs a model over a test set, saves metrics CSV and figure.

Provides end-to-end evaluation of reconstruction models on simulated or
real MRI test data.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from .metrics import nrmse, psnr, ssim
from .data.simulate import SpiralSimDataset


def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    save_dir: str | Path | None = None,
) -> dict[str, float]:
    """Run evaluation and compute metrics.

    Parameters
    ----------
    model: torch.nn.Module
        The reconstruction model.
    loader: DataLoader
        Test dataset loader.
    device: torch.device
        Device to run on.
    save_dir: str | Path, optional
        If provided, saves per-sample metrics and a combined figure.

    Returns
    -------
    metrics: dict
        Average NRMSE, PSNR, SSIM across the test set.
    """
    model.eval()
    nrmse_vals: list[float] = []
    psnr_vals: list[float] = []
    ssim_vals: list[float] = []

    save_dir_path = Path(save_dir) if save_dir else None
    if save_dir_path is not None:
        save_dir_path.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for batch_idx, (kspace, target_img, trajectory) in enumerate(loader):
            kspace = kspace.to(device)
            target_img = target_img.to(device)

            # Create NUFFT operator
            from .physics.operators import create_operator
            n_coils = kspace.shape[1]
            op = create_operator(trajectory[0], n_coils=n_coils, wrt_data=True)

            # Forward pass
            with torch.amp.autocast(device.type):
                pred_img = model(kspace, op)

            # Compute metrics on magnitude
            pred_mag = torch.sqrt(torch.sum(pred_img**2, dim=-1))
            target_mag = torch.sqrt(torch.sum(target_img**2, dim=-1))

            nrmse_vals.append(nrmse(target_mag, pred_mag).item())
            psnr_vals.append(psnr(target_mag, pred_mag, max_val=1.0).item())
            ssim_vals.append(ssim(target_mag, pred_mag).item())

    avg_metrics = {
        "avg_nrmse": sum(nrmse_vals) / len(nrmse_vals),
        "avg_psnr": sum(psnr_vals) / len(psnr_vals),
        "avg_ssim": sum(ssim_vals) / len(ssim_vals),
    }

    # Save per-sample metrics if save_dir provided
    if save_dir_path is not None:
        metrics_path = save_dir_path / "metrics.csv"
        with open(metrics_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["batch", "nrmse", "psnr", "ssim"])
            for i, (n, p, s) in enumerate(zip(nrmse_vals, psnr_vals, ssim_vals)):
                writer.writerow([i, n, p, s])

        # Plot combined figure
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].hist(nrmse_vals, bins=20)
        axes[0].set_title(f"NRMSE (mean: {avg_metrics['avg_nrmse']:.4f})")
        axes[1].hist(psnr_vals, bins=20)
        axes[1].set_title(f"PSNR (mean: {avg_metrics['avg_psnr']:.2f} dB)")
        axes[2].hist(ssim_vals, bins=20)
        axes[2].set_title(f"SSIM (mean: {avg_metrics['avg_ssim']:.4f})")
        fig.tight_layout()
        fig.savefig(save_dir_path / "metrics_figure.png")
        plt.close(fig)

    return avg_metrics


if __name__ == "__main__":
    # Quick smoke test
    dataset = SpiralSimDataset(img_size=32, n_coils=4, seed=42)
    loader = DataLoader(dataset, batch_size=1)
    from torch.device import device
    dev = device("cpu")
    # model = None  # would be a real model
    print("evaluate module loaded successfully")

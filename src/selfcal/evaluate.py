"""Evaluation loop: runs a model over a test set, saves metrics CSV and figure — STUB.

Placeholder for end-to-end evaluation of reconstruction models on simulated or
real MRI test data.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader


def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    save_dir: str | Path | None = None,
) -> dict[str, float]:
    """Run evaluation and compute metrics — STUB.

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
    raise NotImplementedError(
        "TODO(niklas), week 6: evaluate_model not implemented yet — "
        "forward pass with NUFFT operator, metric computation, and CSV/figure saving pending."
    )


if __name__ == "__main__":
    # Quick smoke test
    import sys

    sys.exit(0 if hasattr(evaluate_model, "__name__") else 1)

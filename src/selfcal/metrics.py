"""Reconstruction quality metrics.

Provides NRMSE, PSNR, and SSIM for complex-valued MRI images,
implemented in PyTorch with support for autograd.
"""

from __future__ import annotations

import torch


def nrmse(
    gt: torch.Tensor,
    pred: torch.Tensor,
    *,
    complex_axis: int = -1,
) -> torch.Tensor:
    """Compute the Normalized Root Mean Square Error (NRMSE).

    NRMSE = ||gt - pred||_2 / ||gt||_2

    Parameters
    ----------
    gt: torch.Tensor
        Ground truth image.
    pred: torch.Tensor
        Predicted/reconstructed image.
    complex_axis: int, default -1
        Axis representing real/imaginary parts.

    Returns
    -------
    nrmse: torch.Tensor
        Scalar NRMSE value.
    """
    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: {gt.shape} != {pred.shape}")

    # Compute magnitude if complex-axis provided
    if complex_axis is not None:
        gt_mag = torch.sqrt(torch.sum(gt**2, dim=complex_axis))
        pred_mag = torch.sqrt(torch.sum(pred**2, dim=complex_axis))
    else:
        gt_mag, pred_mag = gt, pred

    diff = gt_mag - pred_mag
    mse = torch.mean(diff**2)
    norm = torch.mean(gt_mag**2)

    return torch.sqrt(mse / (norm + 1e-8))


def psnr(
    gt: torch.Tensor,
    pred: torch.Tensor,
    *,
    complex_axis: int = -1,
    max_val: float = 1.0,
) -> torch.Tensor:
    """Compute the Peak Signal-to-Noise Ratio (PSNR).

    PSNR = 20 * log10(max_val / RMSE)

    Parameters
    ----------
    gt: torch.Tensor
        Ground truth image.
    pred: torch.Tensor
        Predicted image.
    complex_axis: int, default -1
        Complex axis.
    max_val: float, default 1.0
        The peak value of the ground truth image.

    Returns
    -------
    psnr: torch.Tensor
        Scalar PSNR value in dB.
    """
    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: {gt.shape} != {pred.shape}")

    if complex_axis is not None:
        gt_mag = torch.sqrt(torch.sum(gt**2, dim=complex_axis))
        pred_mag = torch.sqrt(torch.sum(pred**2, dim=complex_axis))
    else:
        gt_mag, pred_mag = gt, pred

    mse = torch.mean((gt_mag - pred_mag) ** 2)
    if mse == 0:
        return torch.tensor(100.0)

    return 20 * torch.log10(torch.tensor(max_val) / torch.sqrt(mse))


def ssim(
    gt: torch.Tensor,
    pred: torch.Tensor,
    *,
    complex_axis: int = -1,
    window_size: int = 11,
) -> torch.Tensor:
    """Compute the Structural Similarity Index (SSIM).

    Simplified SSIM implementation for MRI images.

    Parameters
    ----------
    gt: torch.Tensor
        Ground truth image.
    pred: torch.Tensor
        Predicted image.
    complex_axis: int, default -1
        Complex axis.
    window_size: int, default 11
        Size of the SSIM window.

    Returns
    -------
    ssim: torch.Tensor
        Scalar SSIM value (range [-1, 1], 1 is perfect).
    """
    if complex_axis is not None:
        gt_mag = torch.sqrt(torch.sum(gt**2, dim=complex_axis))
        pred_mag = torch.sqrt(torch.sum(pred**2, dim=complex_axis))
    else:
        gt_mag, pred_mag = gt, pred

    # Ensure 4D (batch, channels, H, W) for SSIM
    if gt_mag.ndim == 2:
        gt_mag = gt_mag.unsqueeze(0).unsqueeze(0)
        pred_mag = pred_mag.unsqueeze(0).unsqueeze(0)
    elif gt_mag.ndim == 3:
        gt_mag = gt_mag.unsqueeze(1)
        pred_mag = pred_mag.unsqueeze(1)

    # Simplified SSIM: global mean/variance/covariance
    mu_x = gt_mag.mean()
    mu_y = pred_mag.mean()
    sigma_x_sq = gt_mag.var()
    sigma_y_sq = pred_mag.var()
    sigma_xy = torch.mean((gt_mag - mu_x) * (pred_mag - mu_y))

    c1 = (0.01 * 1.0) ** 2
    c2 = (0.03 * 1.0) ** 2

    ssim_val = (
        (2 * mu_x * mu_y + c1)
        * (2 * sigma_xy + c2)
        / ((mu_x**2 + mu_y**2 + c1) * (sigma_x_sq + sigma_y_sq + c2))
    )

    return ssim_val


if __name__ == "__main__":
    # Quick smoke test
    gt = torch.ones(32, 32, 2)
    pred = torch.ones(32, 32, 2) * 0.9
    print(f"NRMSE: {nrmse(gt, pred):.4f}")
    print(f"PSNR: {psnr(gt, pred):.4f} dB")
    print(f"SSIM: {ssim(gt, pred):.4f}")

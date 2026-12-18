"""Tests for reconstruction metrics (nrmse, psnr, ssim).

Verifies that metrics work correctly for known simple cases and support
torch autograd.
"""

from __future__ import annotations

import torch
import pytest

from src.selfcal.metrics import nrmse, psnr, ssim


def test_nrmse_identical() -> None:
    """NRMSE of identical images should be 0."""
    img = torch.randn(1, 32, 32, 2)
    assert nrmse(img, img).item() == 0.0


def test_nrmse_scaling() -> None:
    """NRMSE should be 1.0 if the predicted image is zero."""
    gt = torch.ones(1, 32, 32, 2)
    pred = torch.zeros_like(gt)
    assert abs(nrmse(gt, pred).item() - 1.0) < 1e-6


def test_psnr_identical() -> None:
    """PSNR of identical images should be a high value (e.g. 100)."""
    img = torch.randn(1, 32, 32, 2)
    assert psnr(img, img).item() == 100.0


def test_ssim_identical() -> None:
    """SSIM of identical images should be 1.0."""
    img = torch.randn(1, 32, 32, 2)
    assert abs(ssim(img, img).item() - 1.0) < 1e-6


def test_metrics_gradient() -> None:
    """Metrics should be differentiable w.r.t. the prediction."""
    gt = torch.randn(1, 32, 32, 2)
    pred = torch.randn(1, 32, 32, 2, requires_grad=True)

    val = nrmse(gt, pred)
    val.backward()
    assert pred.grad is not None
    assert not torch.isnan(pred.grad).any()

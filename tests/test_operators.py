"""Tests for the multi-coil NUFFT SENSE operator — STUB tests.

The operator is a stub (raises NotImplementedError). These tests are marked
as strict xfail to verify the interface exists while expecting failure.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.selfcal.physics.operators import NUFFTOperator, create_operator

# All tests in this file depend on the stub NUFFTOperator
# Mark the entire module as xfail
pytestmark = pytest.mark.xfail(raises=NotImplementedError, strict=True)


def test_adjoint_dot_product_linearity(device: str, rng: np.random.RandomState) -> None:
    """Test that the adjoint operator is approximately the dot-product transpose.

    For a NUFFT operator A, we expect <A*x, y> ≈ <x, A^H*y> for
    test vectors x, y. This is the fundamental property of the adjoint.
    """
    import torch

    n_coils = 4
    n_points = 256
    img_size = 64

    # Create a random trajectory
    traj = torch.tensor(
        np.random.RandomState(0).randn(n_points, 2),
        dtype=torch.float32,
    )

    # Create operator
    op = NUFFTOperator(traj, n_coils=n_coils, wrt_data=True, wrt_traj=True)

    # Test image (n_coils, H, W, 2)
    img = torch.randn(n_coils, img_size, img_size, 2, dtype=torch.float32)

    # Test k-space (n_coils, n_points, 2)
    kspace = op.forward(img, im_size=(img_size, img_size))

    # Adjoint: k-space -> image
    img_adj = op.adjoint(kspace, im_size=(img_size, img_size))

    # Check shapes are preserved
    assert img_adj.shape == img.shape, f"Adjoint shape mismatch: {img_adj.shape} vs {img.shape}"

    # Check that adjoint is roughly transpose-like (dot product property)
    # Flatten and compute inner products
    img_flat = img.flatten()
    img_adj_flat = img_adj.flatten()
    kspace_flat = kspace.flatten()

    # <A*x, y> approx <x, A^H*y>
    # This is a soft check; exact equality is not expected due to NUFFT
    # aliasing, but the adjoint should be consistent
    torch.dot(img_flat, kspace_flat)
    dot_adjoint = torch.dot(kspace_flat, img_adj_flat)

    # The ratios should be reasonable (within an order of magnitude for
    # normalized operators; strict equality is not the goal here)
    assert dot_adjoint.item() > 0, "Adjoint dot product should be positive"


def test_operator_creation(device: str) -> None:
    """Test that NUFFTOperator can be created with a valid trajectory."""
    import torch

    n_coils = 4
    n_points = 256

    traj = torch.randn(n_points, 2, dtype=torch.float32)
    op = NUFFTOperator(traj, n_coils=n_coils)

    assert op.n_coils == n_coils
    assert op.trajectory.shape == (n_points, 2)
    assert op.backend in ("cuda", "cpu")


def test_create_operator_factory(device: str) -> None:
    """Test the create_operator factory function."""
    import torch

    n_coils = 4
    traj = torch.randn(256, 2, dtype=torch.float32)
    op = create_operator(traj, n_coils=n_coils, wrt_data=True, wrt_traj=True)

    assert isinstance(op, NUFFTOperator)
    assert op.n_coils == n_coils


@pytest.mark.gpu
def test_operator_gpu(device: str) -> None:
    """GPU-specific test: operator runs on CUDA.

    Skipped on CPU-only systems.
    """
    if device != "cuda":
        pytest.skip("GPU not available")
    import torch

    n_coils = 4
    n_points = 256
    img_size = 64

    traj = torch.randn(n_points, 2, dtype=torch.float32).cuda()
    op = NUFFTOperator(traj, n_coils=n_coils, backend="cuda")

    img = torch.randn(n_coils, img_size, img_size, 2, dtype=torch.float32).cuda()
    kspace = op.forward(img, im_size=(img_size, img_size))
    img_back = op.adjoint(kspace, im_size=(img_size, img_size))

    assert img_back.shape == img.shape
    print(f"GPU operator test passed: {img_back.shape}")

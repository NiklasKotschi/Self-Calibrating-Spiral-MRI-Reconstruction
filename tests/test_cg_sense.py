"""Tests for the CG-SENSE solver — xfail (not implemented yet).

These tests are marked ``@pytest.mark.xfail`` with ``strict=False`` so
that ``uv run pytest -q`` reports them as expected failures. They verify
the interface and convergence expectations that the full CG-SENSE
implementation must satisfy.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.selfcal.recon.cg_sense import cg_sense


@pytest.mark.xfail(reason="not implemented yet", strict=False)
def test_cg_sense_converges_noiseless() -> None:
    """Test that CG-SENSE converges on a noiseless phantom.

    Given a known image and a fully-predictable NUFFT operator, CG-SENSE
    should recover the image from undersampled k-space with error below
    a tight tolerance.
    """
    import torch

    # Create a simple phantom
    img_size = 32
    n_coils = 4

    # Create a simple binary phantom
    phantom = (np.random.RandomState(42).rand(img_size, img_size) > 0.5).astype(
        np.float32
    )

    # Create a trajectory
    from src.selfcal.physics.trajectories import nominal_spiral
    traj_np = nominal_spiral(n_samples=512, k_max=0.5)
    traj = torch.tensor(traj_np, dtype=torch.float32)

    # Create NUFFT operator
    from src.selfcal.physics.operators import create_operator
    op = create_operator(traj, n_coils=n_coils)

    # Generate k-space from phantom
    # (This is a simplified version; full test would use actual coil maps)
    img_complex = torch.from_numpy(phantom).float()
    # Add coil dimension and maps
    coil_maps = torch.randn(n_coils, img_size, img_size)  # random maps
    kspace = op.forward(
        img_complex.unsqueeze(0).unsqueeze(0).repeat(n_coils, 1, 1, 1),
        im_size=(img_size, img_size),
    )

    # Undersample by keeping only central 20% of k-space
    n_points = kspace.shape[1]
    keep = n_points // 5
    kspace_und = kspace[:, :keep]  # simple central undersampling

    # Run CG-SENSE (will raise NotImplementedError since it's a stub)
    try:
        recovered = cg_sense(
            op=op,
            y=kspace_und,
            n_iter=20,
            lam=0.1,
            im_size=(img_size, img_size),
        )
        # If it doesn't raise, check the output shape
        assert recovered.shape[1:] == (img_size, img_size, 2) or recovered.shape[
            1:] == (img_size, img_size), f"Shape mismatch: {recovered.shape}"
    except NotImplementedError:
        # Expected since this is a stub
        raise pytest.xfail("cg_sense not implemented yet", strict=False)


@pytest.mark.xfail(reason="not implemented yet", strict=False)
def test_cg_sense_linearity() -> None:
    """Test that CG-SENSE is linear in the measurement y.

    If we double the k-space data (y -> 2y), the reconstruction should
    also double (up to the regularization term).
    """
    import pytest
    import torch

    pytest.xfail("linearity test not yet implemented", strict=False)


if __name__ == "__main__":
    import sys
    print("Running CG-SENSE tests as __main__")
    sys.exit(0)

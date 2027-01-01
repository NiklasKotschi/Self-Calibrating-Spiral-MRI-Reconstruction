"""Minimal unrolled MoDL reconstruction network — STUB.

Placeholder for a standard unrolled reconstruction (MoDL) with a UNet denoiser
and a conjugate gradient (CG) data-consistency step.

References
----------
- Aggarwal et al., "MoDL: Model-Based Deep Learning Architecture for
  Inverse Problems", IEEE TMI 2018.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class UnrolledRecon(nn.Module):
    """Standard unrolled MoDL reconstruction network — STUB.

    Parameters
    ----------
    n_cascades: int
        Number of unrolled cascades.
    n_coils: int
        Number of receiver coils.
    img_size: int
        Image matrix size (square).
    """

    def __init__(
        self,
        n_cascades: int,
        n_coils: int,
        img_size: int,
    ) -> None:
        super().__init__()
        self.n_cascades = n_cascades
        self.n_coils = n_coils
        self.img_size = img_size

        raise NotImplementedError(
            "TODO(niklas), week 5: UnrolledRecon not implemented yet — "
            "UNet denoiser and cascade loop with CG data-consistency pending."
        )

    def forward(
        self,
        y: torch.Tensor,
        op: nn.Module,
    ) -> torch.Tensor:
        """Forward pass: reconstruct image from k-space — STUB.

        Parameters
        ----------
        y: torch.Tensor shape (n_coils, n_points, 2)
            Undersampled k-space data.
        op: nn.Module
            Forward/adjoint NUFFT operator.

        Returns
        -------
        x: torch.Tensor shape (1, H, W, 2)
            Reconstructed image.
        """
        raise NotImplementedError(
            "TODO(niklas), week 5: UnrolledRecon.forward not implemented yet — "
            "adjoint NUFFT initial estimate, CG data-consistency, and CNN denoising pending."
        )


if __name__ == "__main__":
    # Smoke test: module loads
    import sys

    sys.exit(0 if hasattr(UnrolledRecon, "forward") else 1)

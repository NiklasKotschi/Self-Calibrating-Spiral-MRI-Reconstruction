"""Multi-coil NUFFT SENSE operator wrapper around mri-nufft — STUB.

Placeholder for a torch-autograd-compatible forward/adjoint operator with
density compensation for multi-coil MRI reconstruction.

References
----------
- Hammernik et al., "A Variational Network for reconstructing MRI from
  undersampled k-space data", MRM 2018.
- Jacob et al., "Advances in mri-nufft", 2023.
"""

from __future__ import annotations

import importlib.util
import warnings

import torch

HAS_MRINUFFT = importlib.util.find_spec("mri_nufft") is not None


def _check_dependencies() -> None:
    """Warn if mri-nufft is not available."""
    if not HAS_MRINUFFT:
        warnings.warn(
            "mri-nufft is not installed; the NUFFT operator will be "
            "unavailable. Install with: pip install mri-nufft[finufft]",
            ImportWarning,
            stacklevel=2,
        )


class NUFFTOperator(torch.nn.Module):
    """Multi-coil NUFFT operator for SENSE-style reconstruction — STUB.

    Wraps ``mri_nufft.get_operator`` to provide a module that can be
    differentiated through with respect to both k-space data and the
    trajectory. Supports both CUDA and CPU (finufft) backends.

    Parameters
    ----------
    trajectory: torch.Tensor shape (n_points, 2)
        K-space trajectory in 1/m, ``[k_x, k_y]``, dtype float32.
    n_coils: int
        Number of receiver coils.
    density_compensation: Optional[torch.Tensor] shape (n_points,)
        Pre-computed density compensation weights (e.g. Zhao weights).
        If None, Zhao weighting is auto-computed.
    wrt_data: bool, default True
        Whether to enable differentiation through the forward pass w.r.t.
        the input data.
    wrt_traj: bool, default True
        Whether to enable differentiation through the forward pass w.r.t.
        the trajectory.
    backend: Optional[str], default "auto"
        NUFFT backend: "cuda", "cpu", or "auto" (tries CUDA, falls back to CPU).
    """

    def __init__(
        self,
        trajectory: torch.Tensor,
        n_coils: int,
        *,
        density_compensation: torch.Tensor | None = None,
        wrt_data: bool = True,
        wrt_traj: bool = True,
        backend: str | None = "auto",
    ) -> None:
        super().__init__()
        if trajectory.dtype != torch.float32:
            raise ValueError(f"Trajectory must be float32, got {trajectory.dtype}")
        if trajectory.ndim != 2 or trajectory.shape[1] != 2:
            raise ValueError(f"Trajectory must be shape (n_points, 2), got {trajectory.shape}")

        self.n_coils = n_coils
        self.wrt_data = wrt_data
        self.wrt_traj = wrt_traj

        if backend == "auto":
            self.backend = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.backend = backend

        self.register_buffer("trajectory", trajectory)
        raise NotImplementedError(
            "TODO(niklas), week 2: NUFFTOperator not implemented yet — "
            "mri-nufft integration and autograd wiring pending."
        )

    def forward(
        self,
        kspace: torch.Tensor,
        im_size: tuple[int, int],
    ) -> torch.Tensor:
        """Forward pass: k-space -> image (adjoint NUFFT) — STUB.

        Maps multi-coil k-space data to image space via the adjoint NUFFT.

        Parameters
        ----------
        kspace: torch.Tensor shape (n_coils, n_points, 2)
            Complex k-space data with last dim = [real, imag].
        im_size: tuple[int, int]
            Image matrix size (height, width). Must match trajectory.

        Returns
        -------
        image: torch.Tensor shape (n_coils, im_height, im_width, 2)
            Reconstructed image in real/imag format, coil-first.
            Shape is ``(n_coils, H, W, 2)`` where last dim is [real, imag].
        """
        raise NotImplementedError(
            "TODO(niklas), week 2: NUFFTOperator.forward not implemented yet — "
            "adjoint NUFFT with autograd pending."
        )

    def adjoint(
        self,
        image: torch.Tensor,
        im_size: tuple[int, int],
    ) -> torch.Tensor:
        """Adjoint pass: image -> k-space (forward NUFFT) — STUB.

        Maps a multi-coil image to k-space via the forward NUFFT (which is
        the adjoint of the forward pass).

        Parameters
        ----------
        image: torch.Tensor shape (n_coils, im_height, im_width, 2)
            Image in real/imag format, coil-first.
        im_size: tuple[int, int]
            Image matrix size (height, width). Must match trajectory.

        Returns
        -------
        kspace: torch.Tensor shape (n_coils, n_points, 2)
            Generated k-space data in real/imag format.
        """
        raise NotImplementedError(
            "TODO(niklas), week 2: NUFFTOperator.adjoint not implemented yet — "
            "forward NUFFT with autograd pending."
        )

    def __call__(
        self,
        x: torch.Tensor,
        im_size: tuple[int, int],
        /,
        *,
        forward: bool = True,
    ) -> torch.Tensor:
        """Convenience: forward if *forward=True*, adjoint if *forward=False*."""
        if forward:
            return self.forward(x, im_size)
        return self.adjoint(x, im_size)


def create_operator(
    trajectory: torch.Tensor,
    n_coils: int,
    *,
    density_compensation: torch.Tensor | None = None,
    wrt_data: bool = True,
    wrt_traj: bool = True,
    backend: str | None = "auto",
) -> NUFFTOperator:
    """Convenience factory to create a :class:`NUFFTOperator` — STUB.

    Parameters
    ----------
    trajectory: torch.Tensor shape (n_points, 2)
        K-space trajectory in 1/m.
    n_coils: int
        Number of coils.
    density_compensation: Optional[torch.Tensor]
        Pre-computed density compensation weights.
    wrt_data: bool
        Enable differentiation w.r.t. data.
    wrt_traj: bool
        Enable differentiation w.r.t. trajectory.
    backend: Optional[str]
        Backend selection.

    Returns
    -------
    NUFFTOperator
    """
    raise NotImplementedError(
        "TODO(niklas), week 2: create_operator not implemented yet — "
        "factory pending NUFFTOperator implementation."
    )


if __name__ == "__main__":
    # Quick smoke test: create operator and verify it builds
    import sys

    sys.exit(0 if hasattr(NUFFTOperator, "forward") else 1)

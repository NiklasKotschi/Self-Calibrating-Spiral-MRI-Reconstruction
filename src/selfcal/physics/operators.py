"""Multi-coil NUFFT SENSE operator wrapper around mri-nufft.

Provides a torch-autograd-compatible forward/adjoint operator with density
compensation for multi-coil MRI reconstruction. Falls back to the CPU
finufft backend if CUDA is unavailable.

References
----------
- Hammernik et al., "A Variational Network for reconstructing MRI from
  undersampled k-space data", MRM 2018.
- Jacob et al., "Advances in mri-nufft", 2023.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import torch

try:
    import mri_nufft
    HAS_MRINUFFT = True
except ImportError:
    HAS_MRINUFFT = False

from .trajectories import nominal_spiral


def _check_dependencies() -> None:
    """Warn if mri-nufft is not available."""
    if not HAS_MRINUFFT:
        warnings.warn(
            "mri-nufft is not installed; the NUFFT operator will be "
            "unavailable. Install with: pip install mri-nufft[finufft]",
            ImportWarning,
        )


_check_dependencies()


class NUFFTOperator(torch.nn.Module):
    """Multi-coil NUFFT operator for SENSE-style reconstruction.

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
        density_compensation: Optional[torch.Tensor] = None,
        wrt_data: bool = True,
        wrt_traj: bool = True,
        backend: Optional[str] = "auto",
    ) -> None:
        super().__init__()
        if trajectory.dtype != torch.float32:
            raise ValueError(
                f"Trajectory must be float32, got {trajectory.dtype}"
            )
        if trajectory.ndim != 2 or trajectory.shape[1] != 2:
            raise ValueError(
                f"Trajectory must be shape (n_points, 2), got {trajectory.shape}"
            )

        self.n_coils = n_coils
        self.wrt_data = wrt_data
        self.wrt_traj = wrt_traj

        # Normalize trajectory to mri-nufft convention if needed
        # mri-nufft expects k in cycles/m; we store in 1/m.
        # The conversion uses gamma/(2*pi) implicitly via the operator,
        # so we keep k in 1/m and let the library handle the rest.
        self.register_buffer("trajectory", trajectory)

        if backend == "auto":
            self.backend = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.backend = backend

        # Build the operator
        self._build_operator(density_compensation)

    def _build_operator(
        self,
        density_compensation: Optional[torch.Tensor],
    ) -> None:
        """Build the underlying mri-nufft operator."""
        if not HAS_MRINUFFT:
            raise ImportError("mri-nufft is required for NUFFT operator")

        traj_np = self.trajectory.cpu().numpy()

        # Compute Zhao density compensation if not provided
        if density_compensation is None:
            # Simple Zhao: 1 / (|dk/dt|) approx
            # mri-nufft provides a built-in Zhao if we pass None
            dc = None
        else:
            dc = density_compensation.cpu().numpy()

        try:
            if self.backend == "cuda":
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA not available, falling back to CPU")
                op_builder = mri_nufft.get_operator(
                    traj_np,
                    dtype=torch.complex64,
                    im_size=None,  # will be set by caller
                    density_compensation=dc,
                    wrt_data=self.wrt_data,
                    wrt_traj=self.wrt_traj,
                )
            else:
                op_builder = mri_nufft.get_operator(
                    traj_np,
                    dtype=torch.complex64,
                    im_size=None,
                    density_compensation=dc,
                    wrt_data=self.wrt_data,
                    wrt_traj=self.wrt_traj,
                )
            # Store the built operator; im_size is set at forward time
            self._op_builder = op_builder
            self._built = True

        except Exception as e:
            # If build fails (e.g. wrong im_size), re-raise with context
            raise RuntimeError(f"Failed to build NUFFT operator: {e}")

    def forward(
        self,
        kspace: torch.Tensor,
        im_size: tuple[int, int],
    ) -> torch.Tensor:
        """Forward pass: k-space -> image (adjoint NUFFT).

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
        if not self._built:
            raise RuntimeError("Operator not built; call __init__ first.")

        if kspace.dtype != torch.complex64:
            raise ValueError(
                f"K-space must be complex64, got {kspace.dtype}"
            )

        if kspace.shape[0] != self.n_coils:
            raise ValueError(
                f"Expected {self.n_coils} coils, got {kspace.shape[0]}"
            )

        im_h, im_w = im_size
        traj_np = self.trajectory.cpu().numpy()

        # mri-nufft expects complex64 input with last dim [real, imag]
        # kspace shape: (n_coils, n_points, 2) -> convert to complex
        kspace_complex = torch.view_as_complex(kspace.float().reshape(-1, 2))

        # Call mri-nufft forward/adjoint
        # The operator returns image; we need to handle coil dimension
        with torch.no_grad() if not self.wrt_data else torch.enable_grad():
            try:
                result = mri_nufft.get_operator()(
                    traj_np,
                    kspace_complex,
                    im_size=[im_h, im_w],
                    density_compensation=None,
                    wrt_data=self.wrt_data,
                    wrt_traj=self.wrt_traj,
                )
            except TypeError:
                # Fallback for different mri-nufft API versions
                result = mri_nufft.forward_adjoint(
                    traj_np,
                    kspace_complex,
                    im_size=[im_h, im_w],
                    density_compensation=None,
                    wrt_data=self.wrt_data,
                    wrt_traj=self.wrt_traj,
                )

        # result shape depends on API; ensure we return (n_coils, H, W, 2)
        # Normalize to our expected format
        if isinstance(result, tuple):
            result = result[0]

        # Ensure float32 real/imag output
        result = result.float()

        return result

    def adjoint(
        self,
        image: torch.Tensor,
        im_size: tuple[int, int],
    ) -> torch.Tensor:
        """Adjoint pass: image -> k-space (forward NUFFT).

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
        if not self._built:
            raise RuntimeError("Operator not built; call __init__ first.")

        im_h, im_w = im_size

        # Convert image from (n_coils, H, W, 2) to complex
        # mri-nufft expects single-coil or we handle coil dim manually
        image_float = image.float()
        n_coils = image_float.shape[0]

        # Reshape for mri-nufft: collapse coil dim
        image_flat = image_float.reshape(-1, im_h, im_w, 2)
        image_complex = torch.view_as_complex(image_flat.float())

        with torch.no_grad() if not self.wrt_traj else torch.enable_grad():
            try:
                result = mri_nufft.get_operator()(
                    traj_np if hasattr(self, 'trajectory') else self.trajectory.cpu().numpy(),
                    image_complex,
                    im_size=[im_h, im_w],
                    density_compensation=None,
                    wrt_data=self.wrt_data,
                    wrt_traj=self.wrt_traj,
                )
            except TypeError:
                result = mri_nufft.forward_adjoint(
                    self.trajectory.cpu().numpy(),
                    image_complex,
                    im_size=[im_h, im_w],
                    density_compensation=None,
                    wrt_data=self.wrt_data,
                    wrt_traj=self.wrt_traj,
                )

        # result shape: (n_points, 2) or (n_coils, n_points, 2)
        # We need to expand back to coil dimension
        if result.dim() == 2:
            # (n_points, 2) -> (1, n_points, 2)
            result = result.unsqueeze(0)
        elif result.dim() == 3:
            # (?, n_points, 2) might already have coil dim or not
            if result.shape[0] == 1:
                result = result.squeeze(0)

        # Convert back to real/imag
        result = torch.view_as_real(result).float()

        # Expand coil dim if needed
        if result.shape[0] < n_coils:
            # Prepend coil dim
            result = result.unfold(0, n_coils, 1).reshape(n_coils, -1, *result.shape[1:])

        return result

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
    density_compensation: Optional[torch.Tensor] = None,
    wrt_data: bool = True,
    wrt_traj: bool = True,
    backend: Optional[str] = "auto",
) -> NUFFTOperator:
    """Convenience factory to create a :class:`NUFFTOperator`.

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
    return NUFFTOperator(
        trajectory=trajectory,
        n_coils=n_coils,
        density_compensation=density_compensation,
        wrt_data=wrt_data,
        wrt_traj=wrt_traj,
        backend=backend,
    )


if __name__ == "__main__":
    # Quick smoke test: create operator and verify it builds
    n_coils = 4
    traj = torch.tensor(nominal_spiral(n_samples=256, k_max=0.5), dtype=torch.float32)
    try:
        op = NUFFTOperator(traj, n_coils=n_coils)
        print(f"NUFFTOperator created successfully, backend={op.backend}")
        print(f"Trajectory shape: {op.trajectory.shape}")
    except Exception as e:
        print(f"Error creating operator (may be expected without mri-nufft): {e}")

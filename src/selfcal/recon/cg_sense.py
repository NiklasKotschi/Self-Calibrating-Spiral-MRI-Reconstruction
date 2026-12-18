"""Conjugate gradient SENSE solver — STUB.

Placeholder for a conjugate gradient solver that operates in image space
for parallel MRI SESENSE reconstruction. The actual implementation would
solve::

    minimize_x ||A*x - y||_2^2 + lambda * R(x)

where A is the NUFFT-based encoding operator, y is the undersampled
k-space data, and R is a regularizer.

Type-annotated signature, NumPy-style docstring (math in LaTeX, shapes,
units), and ``raise NotImplementedError`` with a hint of the approach.
Matching test marked ``@pytest.mark.xfail``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch


def cg_sense(
    op: torch.nn.Module,
    y: torch.Tensor,
    n_iter: int = 20,
    lam: float = 0.1,
    *,
    im_size: Optional[tuple[int, int]] = None,
) -> torch.Tensor:
    """ conjugate gradient SESENSE solver.

    Reconstructs an image from undersampled multi-coil k-space data using
    conjugate gradient descent on the SESENSE objective.

    Parameters
    ----------
    op: torch.nn.Module
        A :class:`~selfcal.physics.operators.NUFFTOperator` or compatible
        forward/adjoint operator. The solver will call ``op.forward`` and
        ``op.adjoint`` internally.
    y: torch.Tensor shape (n_coils, n_points, 2)
        Undersampled k-space data in real/imag format, dtype float32.
    n_iter: int, default 20
        Number of conjugate gradient iterations.
    lam: float, default 0.1
        Regularization parameter (Tikhonov/TV). Units depend on regularizer.
        In SI, this is dimensionless when used with proper normalization.
    im_size: tuple[int, int], optional
        Image matrix size (height, width). Required if *op* does not
        embed the image dimensions.

    Returns
    -------
    x: torch.Tensor shape (n_coils, im_height, im_width, 2) or (im_height, im_width, 2)
        Reconstructed image in real/imag format.

    Raises
    ------
    NotImplementedError
        This is a stub; the full conjugate gradient loop is not implemented.

    Notes
    -----
    The mathematical formulation is::

        min_x  1/2 ||A*x - y||_2^2 + (lam/2) ||x||_2^2

    where A is the multi-coil NUFFT operator (forward), A^H is the adjoint,
    and y is the measured (undersampled) k-space. The CG iteration alternates
    between gradient steps (using A and A^H) and line searches.

    Examples
    --------
    >>> import torch
    >>> from selfcal.recon.cg_sense import cg_sense
    >>> # operator would be created from a trajectory and n_coils
    >>> # y would be measured k-space data
    >>> raise NotImplementedError(
    ...     "TODO(niklas): cg_sense not implemented yet — "
    "conjugate gradient loop pending."
    ... )
    """
    raise NotImplementedError(
        "TODO(niklas): cg_sense not implemented yet — "
        "conjugate gradient loop pending."
    )


if __name__ == "__main__":
    # Quick verification that the module loads and the function raises
    import sys
    sys.exit(
        0 if hasattr(cg_sense, "__name__") else 1
    )  # just confirm module loads

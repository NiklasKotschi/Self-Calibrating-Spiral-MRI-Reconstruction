"""Spiral trajectory generation for k-space acquisition — STUB.

Placeholder for functions to generate nominal spiral trajectories with
slew-rate and amplitude constraints, and to export them in the convention
expected by mri-nufft.
"""

from __future__ import annotations

import numpy as np

# Physical constants (SI)
GYROGAMMA_H = 42.57747852e6  # Hz/T (hydrogen gyromagnetic ratio)


def archimedean_spiral(
    n_samples: int,
    k_max: float,
    n_arms: int = 3,
    /,
    *,
    slew_limit: float | None = None,
    amp_limit: float | None = None,
) -> np.ndarray:
    """Generate an Archimedean spiral k-space trajectory — STUB.

    Parameters
    ----------
    n_samples: int
        Number of spiral arms (samples) to generate.
    k_max: float
        Maximum k-space radius in 1/m.
    n_arms: int, default 3
        Number of spiral arms (used to space samples around the circle).
    slew_limit: float, optional
        Maximum slew rate in T/m/s. If provided, the gradient amplitudes
        are scaled to respect this limit.
    amp_limit: float, optional
        Maximum gradient amplitude in T/m. If provided, amplitudes are
        clipped to respect this limit.

    Returns
    -------
    traj: np.ndarray shape (n_samples, 2)
        K-space trajectory in units of 1/m, with columns ``[k_x, k_y]``.
        Normalized to the mri-nufft convention.

    Notes
    -----
    The basic Archimedean spiral is ``k(t) = k_max * (t / T_total)^2`` in
    polar coordinates, mapped to Cartesian ``[k_x, k_y]``. When
    *slew_limit* or *amp_limit* are given, the resulting trajectory may be
    clipped or amplitude-constrained, but the nominal (unconstrained) shape
    is always returned for consistency with the no-limits case.

    Raises
    ------
    NotImplementedError
        This is a stub; the full trajectory generation is not implemented.
    """
    raise NotImplementedError(
        "TODO(niklas), week 2: archimedean_spiral not implemented yet — "
        "slew/amp-limited trajectory generation pending."
    )


def nominal_spiral(
    n_samples: int,
    k_max: float = 0.5,
    /,
    *,
    slew_limit: float | None = None,
    amp_limit: float | None = None,
) -> np.ndarray:
    """Generate a nominal spiral k-space trajectory (convenience wrapper) — STUB.

    Parameters
    ----------
    n_samples: int
        Number of samples.
    k_max: float, default 0.5
        Maximum k-radius in 1/m.
    slew_limit: float, optional
        Maximum slew rate in T/m/s.
    amp_limit: float, optional
        Maximum gradient amplitude in T/m.

    Returns
    -------
    traj: np.ndarray shape (n_samples, 2)
        K-space trajectory in 1/m, mri-nufft convention.
    """
    raise NotImplementedError(
        "TODO(niklas), week 2: nominal_spiral not implemented yet — "
        "convenience wrapper pending core implementation."
    )


def compute_zhao_weights(
    trajectory: np.ndarray,
) -> np.ndarray:
    """Compute Zhao density compensation weights — STUB.

    Parameters
    ----------
    trajectory: np.ndarray shape (n_points, 2)
        K-space trajectory in 1/m.

    Returns
    -------
    weights: np.ndarray shape (n_points,)
        Density compensation weights for the trajectory.
    """
    raise NotImplementedError(
        "TODO(niklas), week 3: compute_zhao_weights not implemented yet — "
        "Zhao weighting for density compensation pending."
    )


if __name__ == "__main__":
    # Quick smoke test
    import sys

    sys.exit(0 if hasattr(archimedean_spiral, "__name__") else 1)

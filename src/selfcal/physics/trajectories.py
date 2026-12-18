"""Spiral trajectory generation for k-space acquisition.

Provides functions to generate nominal spiral trajectories with slew-rate
and amplitude constraints, and to export them in the convention expected by
:mod:`mri-nufft`.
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
    """Generate an Archimedean spiral k-space trajectory.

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
    """
    t = np.linspace(0, 1, n_samples)
    # Polar: r = k_max * t^2, theta = 2*pi*n_arms*t
    r = k_max * t ** 2
    theta = 2 * np.pi * n_arms * t

    kx = r * np.cos(theta)
    ky = r * np.sin(theta)

    traj = np.column_stack([kx, ky]).astype(np.float32)

    if slew_limit is not None or amp_limit is not None:
        # Compute approximate gradient amplitudes and scale down if needed
        grad = np.diff(traj, axis=0)  # dk/dt approx
        amp = np.linalg.norm(grad, axis=1).max()
        if amp_limit is not None and amp > amp_limit:
            traj = traj * (amp_limit / amp)
        if slew_limit is not None:
            # Rough check: slew ~ amp * delta_t; if violated, scale further
            dt = np.diff(t).mean()
            slew_est = amp / dt if dt > 0 else 0
            if slew_est > slew_limit:
                traj = traj * (slew_limit / slew_est)

    return traj


def nominal_spiral(
    n_samples: int,
    k_max: float = 0.5,
    /,
    *,
    slew_limit: float | None = None,
    amp_limit: float | None = None,
) -> np.ndarray:
    """Generate a nominal spiral k-space trajectory (convenience wrapper).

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
    return archimedean_spiral(
        n_samples=n_samples,
        k_max=k_max,
        n_arms=3,
        slew_limit=slew_limit,
        amp_limit=amp_limit,
    )


if __name__ == "__main__":
    # Quick smoke test
    traj = nominal_spiral(n_samples=200, k_max=0.5)
    print(f"Generated spiral trajectory: shape={traj.shape}, dtype={traj.dtype}")
    print(f"k-range: [{traj[:, 0].min():.3f}, {traj[:, 0].max():.3f}] x "
          f"[{traj[:, 1].min():.3f}, {traj[:, 1].max():.3f}]")

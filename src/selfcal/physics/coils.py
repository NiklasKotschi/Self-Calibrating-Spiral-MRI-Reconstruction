"""Simulated multi-coil coil maps for MRI — STUB.

Placeholder for functions to generate birdcage-like coil sensitivity profiles
with smooth random phase variations, suitable for use in multi-coil
NUFFT/SENSE simulations.

References
----------
- Sodermannski et al., "Coil sensitivity estimation for parallel MRI", 2020.
- Liu & Ying, "Autocalibrated parallel imaging using proton density
  weighting", 2015.
"""

from __future__ import annotations

import numpy as np


def birdcage_coil_map(
    img_size: int,
    n_coils: int,
    /,
    *,
    spatial_freq: float = 0.1,
    phase_noise: float = 0.0,
    seed: int | None = None,
) -> np.ndarray:
    """Generate a simulated birdcage-like coil sensitivity map — STUB.

    Produces a complex-valued coil map ``c(x, y)`` of size ``(img_size, img_size)``
    for each of ``n_coils`` coils. The magnitude follows a smooth,
    birdcage-like profile (peaked at centre, falling off at edges), while
    the phase contains smooth random variations.

    Parameters
    ----------
    img_size: int
        Image dimensions (pixels); the map is ``(img_size, img_size)``.
    n_coils: int
        Number of receiver coils.
    spatial_freq: float, default 0.1
        Spatial frequency of the central peaking (higher = more rapid
        fall-off at edges).
    phase_noise: float, default 0.0
        Standard deviation of additive phase noise (radians). Set > 0 to
        simulate coil imperfections.
    seed: int, optional
        Random seed for reproducibility.

    Returns
    -------
    coil_maps: np.ndarray shape (n_coils, img_size, img_size, 2)
        Complex-valued coil maps as real/imag pairs, dtype float32.
        ``coil_maps[c, y, x, 0]`` = real, ``coil_maps[c, y, x, 1]`` = imag.

    Notes
    -----
    The magnitude profile is ``A * J0(2*pi*k_r * r)`` where ``J0`` is the
    zeroth-order Bessel function, ``r`` is the radial distance from centre
    (normalized to [0, 1]), and ``k_r`` controls the spatial frequency.
    The phase is generated as a smooth random field via repeated
    averaging (low-pass filtered noise).

    Raises
    ------
    NotImplementedError
        This is a stub; the full birdcage coil map generation is not implemented.
    """
    raise NotImplementedError(
        "TODO(niklas), week 2: birdcage_coil_map not implemented yet — "
        "Bessel-J0 magnitude profile and smooth random phase pending."
    )


def random_coil_phase(
    img_size: int,
    n_coils: int,
    /,
    *,
    seed: int | None = None,
) -> np.ndarray:
    """Generate random coil phase profiles (unit magnitude) — STUB.

    Useful as a baseline when only phase variations are desired.

    Parameters
    ----------
    img_size: int
        Image dimensions.
    n_coils: int
        Number of coils.
    seed: int, optional
        Random seed.

    Returns
    -------
    phases: np.ndarray shape (n_coils, img_size, img_size, 2)
        Unit-magnitude complex phases as real/imag.
    """
    raise NotImplementedError(
        "TODO(niklas), week 2: random_coil_phase not implemented yet — "
        "random phase generation pending."
    )


def estimate_coil_maps_from_acs(
    acs_kspace: np.ndarray,
    trajectory: np.ndarray,
    *,
    n_coils: int,
    img_size: int,
) -> np.ndarray:
    """Estimate coil sensitivity maps from ACS (auto-calibration signal) data — STUB.

    Parameters
    ----------
    acs_kspace: np.ndarray shape (n_coils, n_acs_points, 2)
        ACS k-space data in real/imag format.
    trajectory: np.ndarray shape (n_acs_points, 2)
        ACS k-space trajectory in 1/m.
    n_coils: int
        Number of coils.
    img_size: int
        Target image size.

    Returns
    -------
    coil_maps: np.ndarray shape (n_coils, img_size, img_size, 2)
        Estimated coil sensitivity maps.
    """
    raise NotImplementedError(
        "TODO(niklas), week 4: estimate_coil_maps_from_acs not implemented yet — "
        "ESPIRiT/PILOT-based coil estimation from ACS pending."
    )


if __name__ == "__main__":
    # Quick smoke test
    import sys

    sys.exit(0 if hasattr(birdcage_coil_map, "__name__") else 1)

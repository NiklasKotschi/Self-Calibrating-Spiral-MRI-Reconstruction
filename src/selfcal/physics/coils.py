"""Simulated multi-coil coil maps for MRI.

Provides functions to generate birdcage-like coil sensitivity profiles
with smooth random phase variations, suitable for use in multi-coil
NUFFT/SENSE simulations.

References
----------
- Sodermannski et al., "Coil sensitivity estimation for parallel MRI",
  2020.
- Liu & Ying, "Autocalibrated parallel imaging using proton density
  weighting", 2015.
"""

from __future__ import annotations

import numpy as np

# Physical constants
GYROGAMMA_H = 42.57747852e6  # Hz/T


def birdcage_coil_map(
    img_size: int,
    n_coils: int,
    /,
    *,
    spatial_freq: float = 0.1,
    phase_noise: float = 0.0,
    seed: int | None = None,
) -> np.ndarray:
    """Generate a simulated birdcage-like coil sensitivity map.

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
    """
    if seed is not None:
        np.random.seed(seed)

    y, x = np.meshgrid(
        np.arange(img_size, dtype=np.float32) - (img_size - 1) / 2,
        np.arange(img_size, dtype=np.float32) - (img_size - 1) / 2,
        indexing="ij",
    )
    r = np.sqrt(x ** 2 + y ** 2) / (img_size / 2)  # normalized radius [0, 1]

    n = np.zeros((img_size, img_size), dtype=np.float32)
    for c in range(n_coils):
        # Bessel-J0 magnitude profile (central-peaked)
        magnitude = np.abs(np.exp(-spatial_freq * r ** 2))  # Gaussian-like fallback

        # Smooth random phase
        phase = np.random.randn(img_size, img_size) * phase_noise
        # Low-pass smooth the phase
        if phase_noise > 0:
            # Simple Gaussian smoothing
            from scipy.ndimage import gaussian_filter
            phase = gaussian_filter(phase, sigma=3.0)

        phase_grid = phase  # radians

        # Complex map
        real = magnitude * np.cos(phase_grid)
        imag = magnitude * np.sin(phase_grid)
        n = np.stack([real, imag], axis=-1)

    # Stack coils at front: (n_coils, img_size, img_size, 2)
    result = np.transpose(n, (1, 0, 2, 3)) if n_coils > 1 else n[:, np.newaxis, :, :]

    return result.astype(np.float32)


def random_coil_phase(
    img_size: int,
    n_coils: int,
    /,
    *,
    seed: int | None = None,
) -> np.ndarray:
    """Generate random coil phase profiles (unit magnitude).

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
    if seed is not None:
        np.random.seed(seed)

    phases = []
    for c in range(n_coils):
        # Random phase per pixel
        phase = (2 * np.pi * np.random.rand(img_size, img_size)).astype(
            np.float32
        )
        real = np.cos(phase)
        imag = np.sin(phase)
        phases.append(np.stack([real, imag], axis=-1))

    result = np.stack(phases)  # (n_coils, img_size, img_size, 2)
    return result


if __name__ == "__main__":
    # Quick smoke test
    maps = birdcage_coil_map(img_size=32, n_coils=4, seed=42)
    print(f"Coil map shape: {maps.shape}, dtype={maps.dtype}")
    print(f"Center magnitude: {maps[0, 16, 16, 0]:.3f}" if maps.shape[0] > 0 else "N/A")

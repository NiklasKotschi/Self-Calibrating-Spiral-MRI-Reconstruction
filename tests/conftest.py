"""Fixtures for spiral-selfcal tests.

Provides reusable fixtures: small spiral (64x64), random image, seeded RNG,
and device detection (CPU / CUDA-available).
"""

import numpy as np
import pytest

# A small 64x64 spiral trajectory for quick tests
SPARSE_SPIRAL_64 = np.array(
    [[np.cos(t) * (t / 6) ** 2, np.sin(t) * (t / 6) ** 2] for t in np.linspace(0, 10, 256)],
    dtype=np.float32,
)

# A small random image (64x64) for use as phantom
RANDOM_IMAGE_64 = (np.random.RandomState(42).rand(64, 64) > 0.7).astype(np.float32)

# Seeded RNG for reproducibility across tests
RNG = np.random.RandomState(12345)


def get_device() -> str:
    """Return the preferred torch device string."""
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture
def spiral_64_traj() -> np.ndarray:
    """64-sample spiral trajectory (n_points=64, 2D)."""
    return SPARSE_SPIRAL_64[:64].copy()


@pytest.fixture
def random_image_64() -> np.ndarray:
    """64x64 random binary phantom image."""
    return RANDOM_IMAGE_64.copy()


@pytest.fixture
def rng() -> np.random.RandomState:
    """Reproducible numpy RandomState."""
    return RNG.copy()


@pytest.fixture
def device() -> str:
    """Torch device string (cuda if available, else cpu)."""
    return get_device()


@pytest.fixture
def four_coil_maps(img_size: int = 64) -> np.ndarray:
    """4 birdcage-like coil maps of size img_size x img_size."""
    from src.selfcal.physics.coils import birdcage_coil_map
    return birdcage_coil_map(img_size=img_size, n_coils=4, seed=42)


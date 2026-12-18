"""NIfTI -> normalized 2D complex slices.

Provides a fixture / utility for converting IXI T1/T2 MRI data into
normalized complex-valued 2D slices suitable for use as phantom images
in spiral-selfcal simulations and reconstructions.
"""

from __future__ import annotations

import numpy as np
import nibabel as nib
from typing import Tuple


def load_ixi_nifti(path: str | Path) -> Tuple[np.ndarray, dict]:
    """Load an IXI T1 or T2 NIfTI file and return the raw data + metadata.

    Parameters
    ----------
    path: str | Path
        Path to .nii.gz file (typically from the IXI dataset).

    Returns
    -------
    data: np.ndarray shape (n_x, n_y, n_z, n_modalities)
        4D NIfTI data. For single-modality IXI files the last dim is 1.
    metadata: dict
        Dictionary containing:
        - ``"shape"``: tuple of ints, the full 3D volume shape
        - ``"affine"``: np.ndarray (4, 4), the spatial transformation
        - ``"filename"``: str, the basename of the file
    """
    img = nib.load(str(path))
    data = img.get_fdata()
    metadata = {
        "shape": data.shape,
        "affine": img.affine.copy(),
        "filename": path.name if isinstance(path, Path) else path.split("/")[-1],
    }
    return data, metadata


def nifti_to_normalized_complex_slice(
    path: str | Path,
    /,
    *,
    slice_axis: int = 2,
    middle: bool = True,
    normalize: bool = True,
) -> np.ndarray:
    """Convert an IXI NIfTI to a normalized 2D complex-valued slice.

    The slice is extracted along *slice_axis* (default 2 = axial), at the
    middle index unless *middle=False*. The magnitude is normalized to [0, 1].

    Parameters
    ----------
    path: str | Path
        Path to .nii.gz file.
    slice_axis: int, default 2
        Axis along which to slice (0 = sagittal, 1 = coronal, 2 = axial).
    middle: bool, default True
        If True, take the middle slice along *slice_axis*.
    normalize: bool, default True
        If True, divide by the maximum magnitude so the peak is 1.

    Returns
    -------
    complex_slice: np.ndarray shape (n, 2)
        Complex-valued slice as real/imag pairs, dtype float32.
        The first dimension is the spatial extent in the plane (e.g. 181 x 181
        for a sagittal slice of a 181x217x181 volume).
    """
    data, _ = load_ixi_nifti(path)

    # Determine slice index
    if middle:
        slice_idx = data.shape[slice_axis] // 2
    else:
        slice_idx = 0  # could be made configurable

    # Build a slice index tuple that selects one slice
    idx = [slice(None)] * data.ndim
    idx[slice_axis] = slice_idx
    slice_2d = data[tuple(idx)]

    # The NIfTI data is typically real-valued magnitude/phase.
    # We'll treat it as real part and create an imaginary part from
    # random but smooth phase to simulate a complex image.
    if slice_2d.dtype == np.float32 or slice_2d.dtype == np.float64:
        real_part = slice_2d.astype(np.float32)
    else:
        real_part = slice_2d.astype(np.float32)

    # Smooth random phase (simulated coil-like phase variation)
    phase = np.random.randn(*real_part.shape).astype(np.float32) * 0.5
    from scipy.ndimage import gaussian_filter
    phase = gaussian_filter(phase, sigma=2.0)

    imag_part = real_part * np.sin(phase)
    real_part_norm = real_part * np.cos(phase)

    # Normalize to unit max magnitude
    mag = np.sqrt(real_part_norm ** 2 + imag_part ** 2 + 1e-8)
    if normalize and mag.max() > 0:
        real_part_norm /= mag.max()
        imag_part /= mag.max()

    complex_slice = np.stack([real_part_norm, imag_part], axis=-1)
    return complex_slice


def ixi_to_dataset_root(
    root_dir: str | Path,
    /,
    *,
    t1_path: str | Path | None = None,
    t2_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Load both T1 and T2 from an IXI dataset root and return complex slices.

    Parameters
    ----------
    root_dir: str | Path
        Root of the IXI dataset (containing */T1/*.nii.gz and */T2/*.nii.gz).
    t1_path: str | Path, optional
        Explicit path to T1 NIfTI. If None, auto-detect from root_dir.
    t2_path: str | Path, optional
        Explicit path to T2 NIfTI. If None, auto-detect from root_dir.
    output_dir: str | Path, optional
        If provided, saves the slices as ``.npy`` files here.

    Returns
    -------
    slices: dict with keys ``"t1"``, ``"t2"``
        Each value is a np.ndarray shape (H, W, 2) complex real/imag, float32.
    """
    root = Path(root_dir)
    slices = {}

    for contrast in ("t1", "t2"):
        if t1_path and contrast == "t1":
            p = Path(t1_path)
        elif t2_path and contrast == "t2":
            p = Path(t2_path)
        else:
            # Auto-detect: look for *T1*.nii.gz or *T2*.nii.gz under root
            p = next(root.rglob(f"*{contrast.upper()}.nii.gz"), None)

        if p is None:
            raise FileNotFoundError(
                f"{contrast.upper()} NIfTI not found under {root}. "
                "Provide explicit t1_path / t2_path."
            )

        slice_arr = nifti_to_normalized_complex_slice(p)
        slices[contrast] = slice_arr

        if output_dir is not None:
            out_path = Path(output_dir) / f"{contrast}_slice.npy"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(out_path, slice_arr)

    return slices


if __name__ == "__main__":
    # Quick verification
    import sys
    print("ixi module loaded successfully")

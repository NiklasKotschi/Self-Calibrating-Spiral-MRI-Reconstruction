"""NIfTI -> normalized 2D complex slices — STUB.

Placeholder for a fixture / utility for converting IXI T1/T2 MRI data into
normalized complex-valued 2D slices suitable for use as phantom images
in spiral-selfcal simulations and reconstructions.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_ixi_nifti(path: str | Path) -> tuple[np.ndarray, dict]:
    """Load an IXI T1 or T2 NIfTI file and return the raw data + metadata — STUB.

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

    Raises
    ------
    NotImplementedError
        This is a stub; NIfTI loading with nibabel is not implemented.
    """
    raise NotImplementedError(
        "TODO(niklas), week 3: load_ixi_nifti not implemented yet — "
        "nibabel-based NIfTI loading and metadata extraction pending."
    )


def nifti_to_normalized_complex_slice(
    path: str | Path,
    /,
    *,
    slice_axis: int = 2,
    middle: bool = True,
    normalize: bool = True,
) -> np.ndarray:
    """Convert an IXI NIfTI to a normalized 2D complex-valued slice — STUB.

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

    Raises
    ------
    NotImplementedError
        This is a stub; NIfTI to complex slice conversion is not implemented.
    """
    raise NotImplementedError(
        "TODO(niklas), week 3: nifti_to_normalized_complex_slice not implemented yet — "
        "slice extraction, magnitude normalization, and complex phase simulation pending."
    )


def ixi_to_dataset_root(
    root_dir: str | Path,
    /,
    *,
    t1_path: str | Path | None = None,
    t2_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Load both T1 and T2 from an IXI dataset root and return complex slices — STUB.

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

    Raises
    ------
    NotImplementedError
        This is a stub; IXI dataset root processing is not implemented.
    """
    raise NotImplementedError(
        "TODO(niklas), week 3: ixi_to_dataset_root not implemented yet — "
        "auto-detection and batch processing of IXI dataset pending."
    )


if __name__ == "__main__":
    # Quick verification
    import sys

    sys.exit(0 if hasattr(load_ixi_nifti, "__name__") else 1)

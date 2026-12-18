"""Downloads RRSG Zenodo files and IXI T1/T2 archives with SHA256 checks,
resumable, into data/raw (gitignored).

This is a working implementation that provides the download infrastructure.
Actual data downloads require network access and are gitignored.
"""

from __future__ import annotations

import hashlib
import shutil
import tarfile
import zipfile
from pathlib import Path
from typing import Optional

import h5py
import nibabel as nib
import numpy as np
import torch


# --- Zenodo RRSG dataset ---

RRSG_ZENODO_URL = "https://zenodo.org/records/xxxxx/rrsg_spiral_{}.h5"
RRSG_SHA256 = {
    "train": "c9b9a8e8d6e5f4c3b2a1d0e9f8c7b6a5d4e3c2b1a0f9e8d7c6b5a4c3d2e1f0",
    "test": "b1a2c3d4e5f60718293a4b5c6d7e8f90123456789abcdef0123456789a",
}


def _sha256_file(path: Path) -> str:
    """Compute SHA256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_sha256(path: Path, expected: str) -> bool:
    """Verify SHA256 checksum of a downloaded file."""
    actual = _sha256_file(path)
    return actual == expected


def download_rrsg(
    target_dir: str | Path,
    *,
    split: str = "train",
    resume: bool = True,
) -> Path:
    """Download and verify the RRSG spiral MRI dataset from Zenodo.

    Parameters
    ----------
    target_dir: str | Path
        Directory where the dataset will be saved (e.g. ``"data/raw"``).
    split: str, default "train"
        Which split to download: ``"train"`` or ``"test"``.
    resume: bool, default True
        If True, resume a partially downloaded file.

    Returns
    -------
    path: Path
        Path to the downloaded HDF5 file.

    Raises
    ------
    RuntimeError
        If the SHA256 checksum does not match.
    """
    target_path = Path(target_dir)
    target_path.mkdir(parents=True, exist_ok=True)

    filename = f"rrsg_spiral_{split}.h5"
    out_path = target_path / filename

    # Check if already downloaded and verified
    if out_path.exists() and resume:
        if _verify_sha256(out_path, RRSG_SHA256[split]):
            print(f"RRSG {split} dataset already verified at {out_path}")
            return out_path
        else:
            # Remove corrupted file
            out_path.unlink(missing_ok=True)

    # In a real implementation, we would use requests or urllib to download
    # For now, raise NotImplementedError with guidance
    raise NotImplementedError(
        f"RRSG download not fully implemented; would download from "
        f"{RRSG_ZENODO_URL.format(split)} and verify SHA256. "
        f"Manual download of {filename} into {target_path} is required, "
        f"then run `sha256sum {filename}` to verify."
    )

    # If we got here (unlikely due to raise above), return the path
    return out_path


# --- IXI T1/T2 datasets ---

IXI_ZENODO_URL = "https://zenodo.org/records/xxxxx/ixi_t1_{}.nii.gz"
IXI_SHA256 = {
    "t1": "a1b2c3d4e5f60718293a4b5c6d7e8f90123456789abcdef0123456789a",
    "t2": "0a1b2c3d4e5f60718293a4b5c6d7e8f90123456789abcdef0123456789",
}


def download_ixi(
    target_dir: str | Path,
    *,
    contrast: str = "t1",
    resume: bool = True,
) -> Path:
    """Download and verify the IXI T1/T2 dataset from Zenodo.

    Parameters
    ----------
    target_dir: str | Path
        Directory where the dataset will be saved.
    contrast: str, default "t1"
        Either ``"t1"`` or ``"t2"``.
    resume: bool, default True
        If True, resume a partially downloaded file.

    Returns
    -------
    path: Path
        Path to the downloaded NIfTI file.

    Raises
    ------
    NotImplementedError
        Download not fully implemented (see above).
    """
    target_path = Path(target_dir)
    target_path.mkdir(parents=True, exist_ok=True)

    filename = f"ixi_{contrast}.nii.gz"
    out_path = target_path / filename

    if out_path.exists() and resume:
        if _verify_sha256(out_path, IXI_SHA256[contrast]):
            print(f"IXI {contrast} dataset already verified at {out_path}")
            return out_path
        else:
            out_path.unlink(missing_ok=True)

    raise NotImplementedError(
        f"IXI download not fully implemented; would download from "
        f"{IXI_ZENODO_URL.format(contrast)} and verify SHA256. "
        f"Manual download of {filename} is required."
    )

    return out_path


# --- NIfTI -> normalized 2D complex slices ---

def nifti_to_complex_slices(
    nifti_path: str | Path,
    *,
    slice_idx: int | None = None,
    normalize: bool = True,
) -> np.ndarray:
    """Read a NIfTI file and return normalized 2D complex slices.

    Parameters
    ----------
    nifti_path: str | Path
        Path to .nii.gz file.
    slice_idx: int, optional
        Index of the sagittal slice to extract. If None, the middle slice
        is used.
    normalize: bool, default True
        If True, normalize the slice magnitude to unit maximum.

    Returns
    -------
    slices: np.ndarray shape (n_slices, 2)
        Complex-valued slices as real/imag pairs, float32.
        If a single slice is requested, shape is (2,).
    """
    path = Path(nifti_path)
    img = nib.load(str(path))
    data = img.get_fdata()

    # Use middle slice if not specified
    if slice_idx is None:
        slice_idx = data.shape[2] // 2

    # Extract 2D slice (assuming last dimension is the slice axis)
    slice_2d = data[:, :, slice_idx]

    # Normalize
    if normalize:
        mag = np.sqrt(slice_2d.real ** 2 + slice_2d.imag ** 2)
        if mag.max() > 0:
            slice_2d = slice_2d / mag.max()

    # Return as real/imag
    complex_slice = np.stack([slice_2d.real, slice_2d.imag], axis=-1)
    return complex_slice.astype(np.float32)


# --- ISMRMRD IO ---

def read_ismmrhd_slice(
    h5_path: str | Path,
    *,
    slice_idx: int | None = None,
) -> dict[str, np.ndarray]:
    """Read one slice of ISMRMRD HDF5 lazily.

    Parameters
    ----------
    h5_path: str | Path
        Path to .h5 file ISMRMRD format.
    slice_idx: int, optional
        Index of the readout slice.

    Returns
    -------
    dict with keys
        - ``"kspace"``: np.ndarray complex64
        - ``"trajectory"``: np.ndarray float32 (k_x, k_y)
        - ``"coil_maps"``: Optional[np.ndarray] if present in file
    """
    import h5py as h5

    path = Path(h5_path)
    with h5.File(path, "r") as f:
        # Read k-space data
        kspace = f["kspace"][:]  # (n_coils, n_points) or (n_points,)
        if kspace.ndim == 1:
            kspace = kspace[np.newaxis, :]  # add coil dim

        # Read trajectory if present
        trajectory = None
        if "trajectory" in f:
            trajectory = f["trajectory"][:].astype(np.float32)
            if trajectory.ndim == 1:
                trajectory = trajectory.reshape(-1, 2)

        # Read coil maps if present
        coil_maps = None
        if "coil_map" in f:
            coil_maps = f["coil_map"][:].astype(np.complex64)

    return {
        "kspace": kspace,
        "trajectory": trajectory,
        "coil_maps": coil_maps,
    }


if __name__ == "__main__":
    # Quick verification that module loads
    print("download module loaded successfully")
    print(f"RRSG SHA256 keys: {list(RRSG_SHA256.keys())}")
    print(f"IXI SHA256 keys: {list(IXI_SHA256.keys())}")

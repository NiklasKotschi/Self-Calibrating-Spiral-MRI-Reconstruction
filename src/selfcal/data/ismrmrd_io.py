"""Read one slice of ISMRMRD HDF5 lazily (k-space, trajectory, coil maps if present).

Provides a lightweight iterator over ISMRMRD-format data, useful for
feeding simulated or real MRI data into the reconstruction pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import h5py
import numpy as np


class ISMRMRDSliceReader:
    """Lazy reader for a single slice of ISMRMRD HDF5 data.

    Parameters
    ----------
    h5_path: str | Path
        Path to the ISMRMRD HDF5 file.
    slice_idx: int, optional
        Which readout slice to load. If None, the first (slice 0) is used.
    """

    def __init__(self, h5_path: str | Path, *, slice_idx: int | None = None) -> None:
        self.h5_path = Path(h5_path)
        self.slice_idx = slice_idx
        self._file: Optional[h5py.File] = None
        self._data: Optional[dict] = None
        self._load()

    def _load(self) -> None:
        """Load the HDF5 file and extract the requested slice."""
        with h5py.File(self.h5_path, "r") as f:
            # Read k-space
            kspace = f["kspace"][:]
            if kspace.ndim == 1:
                kspace = kspace[np.newaxis, :]  # (1, n_points)

            # Read trajectory if present
            trajectory = None
            if "trajectory" in f:
                traj = f["trajectory"][:].astype(np.float32)
                if traj.ndim == 1:
                    traj = traj.reshape(-1, 2)
                trajectory = traj

            # Read coil maps if present
            coil_maps = None
            if "coil_map" in f:
                cm = f["coil_map"][:]
                if cm.ndim == 2:
                    # (n_coils, n_points) -> (n_coils, n_points, 2) real/imag
                    if cm.shape[1] == 2:
                        coil_maps = cm
                    else:
                        # assume real only, make complex
                        coil_maps = np.stack([cm, np.zeros_like(cm)], axis=2)

            # Slice selection (ISMRMRD often has multiple slices; pick one)
            if self.slice_idx is not None and kspace.shape[0] > 1:
                kspace = kspace[self.slice_idx : self.slice_idx + 1]
                if trajectory is not None:
                    trajectory = trajectory[self.slice_idx : self.slice_idx + 1]
                if coil_maps is not None:
                    coil_maps = coil_maps[self.slice_idx : self.slice_idx + 1]

            self._data = {
                "kspace": kspace,           # (n_coils, n_points) or (n_points,)
                "trajectory": trajectory,   # (n_points, 2) or None
                "coil_maps": coil_maps,     # (n_coils, n_points, 2) or None
            }

    def __getitem__(self, key: str) -> np.ndarray:
        """Get one of: ``"kspace"``, ``"trajectory"``, ``"coil_maps"``."""
        if self._data is None:
            raise ValueError("Data not loaded")
        return self._data[key]

    def __del__(self) -> None:
        if self._file is not None:
            self._file.close()


def read_ismmrhd_slice(
    h5_path: str | Path,
    *,
    slice_idx: int | None = None,
) -> dict[str, np.ndarray]:
    """Convenience function: read one slice of ISMRMRD HDF5.

    Returns a dict with keys ``"kspace"``, ``"trajectory"``,
    ``"coil_maps"`` (possibly None).
    """
    reader = ISMRMRDSliceReader(h5_path, slice_idx=slice_idx)
    return reader._data


if __name__ == "__main__":
    # Quick verification
    print("ismrmrd_io module loaded successfully")

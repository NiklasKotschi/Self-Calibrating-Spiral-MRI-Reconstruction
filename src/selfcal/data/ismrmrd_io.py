"""Read one slice of ISMRMRD HDF5 lazily (k-space, trajectory, coil maps if present) — STUB.

Placeholder for a lightweight iterator over ISMRMRD-format data, useful for
feeding simulated or real MRI data into the reconstruction pipeline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class ISMRMRDSliceReader:
    """Lazy reader for a single slice of ISMRMRD HDF5 data — STUB.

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
        raise NotImplementedError(
            "TODO(niklas), week 9: ISMRMRDSliceReader not implemented yet — "
            "HDF5 lazy loading, k-space/trajectory/coil_map extraction pending."
        )

    def __getitem__(self, key: str) -> np.ndarray:
        """Get one of: ``"kspace"``, ``"trajectory"``, ``"coil_maps"`` — STUB."""
        raise NotImplementedError(
            "TODO(niklas), week 9: ISMRMRDSliceReader.__getitem__ not implemented yet."
        )


def read_ismmrhd_slice(
    h5_path: str | Path,
    *,
    slice_idx: int | None = None,
) -> dict[str, np.ndarray]:
    """Convenience function: read one slice of ISMRMRD HDF5 — STUB.

    Returns a dict with keys ``"kspace"``, ``"trajectory"``,
    ``"coil_maps"`` (possibly None).
    """
    raise NotImplementedError(
        "TODO(niklas), week 9: read_ismmrhd_slice not implemented yet — "
        "convenience wrapper pending ISMRMRDSliceReader implementation."
    )


if __name__ == "__main__":
    # Quick verification
    import sys

    sys.exit(0 if hasattr(ISMRMRDSliceReader, "__init__") else 1)

"""Self-calibration MRD server — STUB.

Placeholder for a python-ismrmrd-server implementation that exposes the
spiral-selfcal reconstruction as an MRD (ISMRM Raw Data) streaming
reconstruction service. Runs as a background process receiving k-space
streaming data and returning reconstructed images.

References
----------
- ISMRM Raw Data (MRD) format specification
- python-ismrmrd-server documentation
"""

from __future__ import annotations

import numpy as np


class SelfCalMRDServer:
    """MRD server for self-calibrating spiral reconstruction — STUB.

    Wraps the SelfCalUnrolled reconstruction network and exposes it as
    an ISMRMRD streaming endpoint. Handles connection lifecycle,
    acquisition grouping, and image streaming back to the scanner.

    Parameters
    ----------
    host: str, default "0.0.0.0"
        Bind address.
    port: int, default 8080
        Port for MRD connections.
    model_config: dict, optional
        Configuration for the reconstruction model.
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8080,
        model_config: dict | None = None,
    ) -> None:
        self.host = host
        self.port = port
        self.model_config = model_config or {}
        raise NotImplementedError(
            "TODO(niklas), week 11: SelfCalMRDServer not implemented yet — "
            "python-ismrmrd-server integration, acquisition handling, and streaming pending."
        )

    def run(self) -> None:
        """Start the MRD server and listen for connections — STUB."""
        raise NotImplementedError(
            "TODO(niklas), week 11: SelfCalMRDServer.run not implemented yet — "
            "server loop and connection handling pending."
        )

    def process_acquisition(self, acq: np.ndarray) -> np.ndarray:
        """Process a single MRD acquisition and return an image — STUB.

        Parameters
        ----------
        acq: np.ndarray
            ISMRMRD acquisition data.

        Returns
        -------
        image: np.ndarray
            Reconstructed image.
        """
        raise NotImplementedError(
            "TODO(niklas), week 11: SelfCalMRDServer.process_acquisition not implemented yet — "
            "acquisition grouping, reconstruction, and image formatting pending."
        )


def create_mrd_server(
    host: str = "0.0.0.0",
    port: int = 8080,
    model_config: dict | None = None,
) -> SelfCalMRDServer:
    """Factory function to create a configured MRD server — STUB.

    Parameters
    ----------
    host: str
        Bind address.
    port: int
        Port.
    model_config: dict, optional
        Model configuration.

    Returns
    -------
    SelfCalMRDServer
    """
    raise NotImplementedError(
        "TODO(niklas), week 11: create_mrd_server not implemented yet — "
        "factory pending SelfCalMRDServer implementation."
    )


if __name__ == "__main__":
    # Quick verification
    import sys

    sys.exit(0 if hasattr(SelfCalMRDServer, "__init__") else 1)

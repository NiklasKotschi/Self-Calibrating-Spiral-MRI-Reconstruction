"""Gradient transfer system model — STUB.

Placeholder for a low-dimensional, differentiable model of the gradient
system response. Maps nominal gradient waveforms to actual, physical
waveforms by accounting for:
- Propagation delay (tau)
- Eddy-current exponentials (A_i, tau_i)
- Low-pass system bandwidth (cutoff_f)

Type-annotated signature, NumPy-style docstring (math in LaTeX, shapes,
units), and ``raise NotImplementedError`` with a hint of the approach.
Matching test marked ``@pytest.mark.xfail``.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class GradientTransferModel(nn.Module):
    """Differentiable gradient system transfer function.

    Models the physical response of the MRI gradient system as a linear
    time-invariant (LTI) system with parameters for delay, eddy currents,
    and bandwidth.

    The model can be applied to a nominal gradient waveform ``g_nom(t)``
    to predict the actual waveform ``g_real(t)`` that encodes k-space::

        G_real(f) = G_nom(f) * H(f)

    where ``H(f)`` is the transfer function.

    Parameters
    ----------
    dt: float, default 4e-6
        Sampling interval of the gradient waveform in seconds (typical: 4us).
    gamma: float, default 42.577e6
        Gyromagnetic ratio in Hz/T.
    """

    def __init__(self, dt: float = 4e-6, gamma: float = 42.577e6) -> None:
        super().__init__()
        self.dt = dt
        self.gamma = gamma

    def forward(self, *args, **kwargs):
        """Not implemented; use .apply() instead."""
        raise NotImplementedError("Use .apply() for gradient model mapping")

    def apply(
        self,
        g_nom: torch.Tensor,
        delay: float | torch.Tensor,
        eddy_factor: float | torch.Tensor,
        lowpass_cutoff: float | torch.Tensor,
    ) -> torch.Tensor:
        """Apply the gradient model to a nominal waveform.

        Parameters
        ----------
        g_nom: torch.Tensor shape (n_samples,) or (n_samples, 2)
            Nominal gradient waveform in T/m.
        delay: float | torch.Tensor
            System delay in seconds (tau).
        eddy_factor: float | torch.Tensor
            Dimensionless eddy-current scaling factor.
        lowpass_cutoff: float | torch.Tensor
            Low-pass filter cutoff frequency in 1/m (bandwidth).

        Returns
        -------
        g_real: torch.Tensor shape matches g_nom
            Predicted physical gradient waveform in T/m.

        Raises
        ------
        NotImplementedError
            This is a stub; the full LTI filtering loop is not implemented.

        Notes
        -----
        The transfer function ``H(f)`` is modeled as::

            H(f) = exp(-j * 2*pi * f * delay)
                 * (1 - eddy_factor * (j*2*pi*f) / (j*2*pi*f + 1/tau_e))
                 * LP(f)

        where ``LP(f)`` is a low-pass filter with bandwidth *lowpass_cutoff*.

        Examples
        --------
        >>> import torch
        >>> from selfcal.physics.gradient_model import GradientTransferModel
        >>> # model = GradientTransferModel(dt=4e-6)
        >>> # g_real = model.apply(g_nom, delay=1e-6, eddy_factor=0.01, lowpass_cutoff=1e5)
        >>> raise NotImplementedError(
        ...     "TODO(niklas): GradientTransferModel not implemented yet — "
        "transfer function filtering pending."
        ... )
        """
        raise NotImplementedError(
            "TODO(niklas): GradientTransferModel not implemented yet — "
            "transfer function filtering pending."
        )

    def to_kspace(
        self,
        g_real: torch.Tensor,
        dt: float | None = None,
        gamma: float | None = None,
    ) -> torch.Tensor:
        """Integrate a gradient waveform to obtain a k-space trajectory.

        Parameters
        ----------
        g_real: torch.Tensor shape (n_samples, 2)
            Physical gradient waveform in T/m.
        dt: float, optional
            Sampling interval in s. Defaults to ``self.dt``.
        gamma: float, optional
            Gyromagnetic ratio in Hz/T. Defaults to ``self.gamma``.

        Returns
        -------
        k: torch.Tensor shape (n_samples, 2)
            K-space trajectory in 1/m.
        """
        _dt = dt if dt is not None else self.dt
        _gamma = gamma if gamma is not None else self.gamma

        # k(t) = gamma * integral_0^t g(tau) dtau
        # Simple cumulative trapezoidal integration
        k = _gamma * torch.cumsum(g_real, dim=0) * _dt
        return k


if __name__ == "__main__":
    # Smoke test: module loads and signature exists
    import sys

    sys.exit(0 if hasattr(GradientTransferModel, "apply") else 1)

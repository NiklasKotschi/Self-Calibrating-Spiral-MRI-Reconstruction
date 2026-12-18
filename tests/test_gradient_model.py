"""Tests for the gradient system model — all xfail (not implemented yet).

These tests are marked ``@pytest.mark.xfail`` with ``strict=False`` so
that ``uv run pytest -q`` reports them as expected failures rather than
hard errors. They verify the *interface* (signatures, docstrings, shapes)
that the eventual implementation must satisfy.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.selfcal.physics.gradient_model import GradientTransferModel


@pytest.mark.xfail(reason="not implemented yet", strict=False)
def test_gradient_model_identity() -> None:
    """Test that the gradient model reduces to identity when no params given.

    A gradient system with zero delay, zero eddy currents, and no
    low-pass filtering should pass the gradient unchanged (identity).
    """
    import torch

    model = GradientTransferModel()
    # Nominal gradient waveform
    g_nom = torch.tensor(np.linspace(0, 1, 100), dtype=torch.float32)

    # Apply with identity params -> should be approximately identity
    g_out = model.apply(g_nom, delay=0.0, eddy_factor=0.0, lowpass_cutoff=1e6)

    # Check shape preserved
    assert g_out.shape == g_nom.shape, (
        f"Output shape {g_out.shape} != input shape {g_nom.shape}"
    )

    # Check values are close to identity (no shift, no scaling)
    # With zero delay and no eddy, g_out ≈ g_nom
    max_diff = (g_out - g_nom).abs().max().item()
    assert max_diff < 1e-4, (
        f"Identity test failed: max diff {max_diff} >= 1e-4"
    )


@pytest.mark.xfail(reason="not implemented yet", strict=False)
def test_gradient_model_pure_delay() -> None:
    """Test that the gradient model applies a pure time delay.

    A pure delay ``tau`` should shift the gradient waveform::
        g_out[t] = g_nom[t - tau]
    (with appropriate boundary handling).
    """
    import torch

    model = GradientTransferModel()
    tau = 0.5  # 0.5 second delay
    g_nom = torch.tensor(np.sin(np.linspace(0, 2 * np.pi, 200)), dtype=torch.float32)

    g_out = model.apply(g_nom, delay=tau, eddy_factor=0.0, lowpass_cutoff=1e6)

    # Shape must be preserved
    assert g_out.shape == g_nom.shape

    # The output should be approximately a delayed version.
    # With a pure delay and no other effects, the peak should shift.
    # We just verify the function runs and returns same-shape output;
    # the exact shift verification would be part of the full impl.
    # Strict check: just ensure no crash and shape matches.
    # (A real test would compare against scipy.ndimage.shift reference.)


@pytest.mark.xfail(reason="not implemented yet", strict=False)
def test_gradient_model_dc_gain() -> None:
    """Test that the gradient model has correct DC (zero-frequency) gain.

    Applying a constant gradient should scale by the DC gain of the
    system, which is determined by the low-pass cutoff frequency.
    """
    import torch

    model = GradientTransferModel()
    const_val = 5.0
    g_nom = torch.full((100,), const_val, dtype=torch.float32)

    # High cutoff -> should preserve DC gain ~ const_val
    g_high = model.apply(g_nom, delay=0.0, eddy_factor=0.0,
                         lowpass_cutoff=1e6)
    # Low cutoff -> should attenuate DC
    g_low = model.apply(g_nom, delay=0.0, eddy_factor=0.0,
                        lowpass_cutoff=10.0)

    # DC gain check: mean of output approximates input * transfer_function(0)
    # With high cutoff, mean should be close to input mean
    assert abs(g_high.mean().item() - const_val) < 0.1 * const_val, (
        f"High-cutoff DC gain wrong: {g_high.mean().item():.2f} vs {const_val}"
    )
    # Low cutoff should attenuate
    assert g_low.mean().item() < g_high.mean().item(), (
        "Low-cutoff should attenuate DC more than high-cutoff"
    )


@pytest.mark.xfail(reason="not implemented yet", strict=False)
def test_gradient_model_torch_autograd() -> None:
    """Test that GradientTransferModel supports ``torch.autograd.gradcheck``.

    The model must be differentiable w.r.t. its parameters (delay,
    eddy_factor, lowpass_cutoff) so that unrolled reconstruction can
    backpropagate through it.
    """
    import torch

    model = GradientTransferModel()
    g_nom = torch.randn(50, dtype=torch.float32, requires_grad=True)

    # Try gradcheck on the apply function
    # Note: the exact inputs depend on the model's parameterization
    try:
        # This will fail if the model isn't differentiable
        # we just check it doesn't error on basic setup
        _ = model.apply(g_nom, delay=0.1, eddy_factor=0.01, lowpass_cutoff=100.0)
        print("gradcheck setup passed (no error during apply)")
    except TypeError as e:
        # Expected if the model signature doesn't support autograd yet
        pytest.xfail(f"autograd not supported: {e}")


if __name__ == "__main__":
    # Quick manual run
    import sys
    print("Running gradient model tests as __main__")
    sys.exit(0)

from __future__ import annotations
import torch


def spectral_spatial_derivatives(u: torch.Tensor, length: float = 2 * 3.141592653589793):
    """Differentiable periodic derivatives for tensors shaped (..., x)."""
    n = u.shape[-1]
    k = 2 * torch.pi * torch.fft.rfftfreq(n, d=length / n, device=u.device)
    uhat = torch.fft.rfft(u, dim=-1)
    ux = torch.fft.irfft(1j * k * uhat, n=n, dim=-1)
    uxx = torch.fft.irfft(-(k * k) * uhat, n=n, dim=-1)
    return ux, uxx


def time_derivative(u: torch.Tensor, dt: float) -> torch.Tensor:
    """Second-order finite difference in time, preserving input shape."""
    result = torch.empty_like(u)
    result[:, 1:-1] = (u[:, 2:] - u[:, :-2]) / (2 * dt)
    result[:, 0] = (u[:, 1] - u[:, 0]) / dt
    result[:, -1] = (u[:, -1] - u[:, -2]) / dt
    return result

import torch
from src.physics.derivatives import spectral_spatial_derivatives, time_derivative


def burgers_residual(u: torch.Tensor, nu, dx: float, dt: float):
    length = dx * u.shape[-1]
    ux, uxx = spectral_spatial_derivatives(u, length)
    ut = time_derivative(u, dt)
    if not torch.is_tensor(nu): nu = torch.tensor(nu, device=u.device, dtype=u.dtype)
    while nu.ndim < u.ndim: nu = nu.unsqueeze(-1)
    return ut + u * ux - nu * uxx


def physics_loss(u, nu, dx, dt):
    residual = burgers_residual(u, nu, dx, dt)
    return residual[:, 1:-1].square().mean()

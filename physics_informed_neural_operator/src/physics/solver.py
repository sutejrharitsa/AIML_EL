from __future__ import annotations
import numpy as np


def _rhs(u: np.ndarray, nu: float, dx: float) -> np.ndarray:
    """Periodic Rusanov flux plus centered diffusion (method of lines)."""
    right = np.roll(u, -1)
    flux = 0.25 * (u * u + right * right) - 0.5 * np.maximum(np.abs(u), np.abs(right)) * (right - u)
    convection = -(flux - np.roll(flux, 1)) / dx
    diffusion = nu * (right - 2.0 * u + np.roll(u, 1)) / dx**2
    return convection + diffusion


def solve_burgers(initial_condition: np.ndarray, nu: float, x: np.ndarray,
                  t: np.ndarray, max_magnitude: float = 20.0) -> np.ndarray:
    """Solve periodic viscous Burgers using adaptive SSP-RK2 finite volumes.

    Internal steps satisfy convective and diffusive stability limits and land
    exactly on each requested output time.
    """
    u = np.asarray(initial_condition, dtype=np.float64).copy()
    x, t = np.asarray(x), np.asarray(t)
    if u.shape != x.shape or len(x) < 4 or np.any(np.diff(t) <= 0) or nu < 0:
        raise ValueError("invalid grid, times, viscosity, or initial-condition shape")
    dx = float((x[-1] - x[0]) + (x[1] - x[0])) / len(x)
    out = np.empty((len(t), len(x)), dtype=np.float32)
    out[0] = u
    now = float(t[0])
    for j in range(1, len(t)):
        target = float(t[j])
        while now < target - 1e-14:
            speed = max(float(np.max(np.abs(u))), 1e-8)
            dt_adv = 0.35 * dx / speed
            dt_diff = np.inf if nu == 0 else 0.40 * dx**2 / nu
            dt = min(dt_adv, dt_diff, target - now)
            first = u + dt * _rhs(u, nu, dx)
            u = 0.5 * u + 0.5 * (first + dt * _rhs(first, nu, dx))
            now += dt
            if not np.all(np.isfinite(u)) or np.max(np.abs(u)) > max_magnitude:
                raise RuntimeError("Burgers solve became unstable; reduce amplitude or resolution")
        out[j] = u
    return out

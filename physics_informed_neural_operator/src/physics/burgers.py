import numpy as np


def random_initial_condition(x: np.ndarray, modes: int = 8, amplitude: float = 0.6,
                             rng: np.random.Generator | None = None) -> np.ndarray:
    """Smooth bounded periodic field with decaying random Fourier coefficients."""
    rng = rng or np.random.default_rng()
    u = np.zeros_like(x, dtype=np.float64)
    for k in range(1, modes + 1):
        scale = amplitude / (k ** 1.5)
        u += rng.normal(0, scale) * np.sin(k * x)
        u += rng.normal(0, scale) * np.cos(k * x)
    max_abs = np.max(np.abs(u))
    if max_abs > 1.5:
        u *= 1.5 / max_abs
    return u.astype(np.float32)

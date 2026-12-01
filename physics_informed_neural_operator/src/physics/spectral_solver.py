"""Optional spectral reference solver using SciPy's adaptive integrator."""
import numpy as np
from scipy.integrate import solve_ivp


def solve_burgers_spectral(initial_condition, nu, x, t):
    n = len(x)
    length = 2 * np.pi
    k = 2 * np.pi * np.fft.fftfreq(n, d=length / n)
    def rhs(_, u):
        uh = np.fft.fft(u)
        ux = np.fft.ifft(1j * k * uh).real
        uxx = np.fft.ifft(-(k**2) * uh).real
        return -u * ux + nu * uxx
    result = solve_ivp(rhs, (float(t[0]), float(t[-1])), initial_condition,
                       t_eval=t, method="RK45", rtol=1e-6, atol=1e-8)
    if not result.success:
        raise RuntimeError(result.message)
    return result.y.T.astype(np.float32)

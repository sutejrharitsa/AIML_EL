import numpy as np
from src.physics.solver import solve_burgers


def test_solver_shape_finite_periodic_and_deterministic():
    x=np.linspace(0,2*np.pi,64,endpoint=False); t=np.linspace(0,.2,6); u0=np.sin(x)
    first=solve_burgers(u0,.01,x,t); second=solve_burgers(u0,.01,x,t)
    assert first.shape==(6,64) and np.isfinite(first).all()
    np.testing.assert_array_equal(first,second)
    assert abs(first[-1,0]-first[-1,-1]) < .2


def test_constant_is_exact_solution():
    x=np.linspace(0,2*np.pi,32,endpoint=False); t=np.linspace(0,1,5); u0=np.full(32,.25)
    np.testing.assert_allclose(solve_burgers(u0,.01,x,t),np.repeat(u0[None],len(t),axis=0),atol=1e-6)

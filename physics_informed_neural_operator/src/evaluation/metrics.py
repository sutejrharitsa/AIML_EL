from __future__ import annotations
import time
import numpy as np
import torch
from src.losses.physics_loss import burgers_residual
from src.utils.device import synchronize


def sample_metrics(pred, true, initial, nu, dx, dt):
    axes = tuple(range(1, pred.ndim))
    error = pred - true
    residual = burgers_residual(pred, nu, dx, dt)[:, 1:-1]
    return {
        "mse": error.square().mean(dim=axes),
        "mae": error.abs().mean(dim=axes),
        "relative_l2": torch.linalg.vector_norm(error.flatten(1), dim=1) / torch.linalg.vector_norm(true.flatten(1), dim=1).clamp_min(1e-12),
        "max_absolute_error": error.abs().flatten(1).max(dim=1).values,
        "pde_residual": residual.square().flatten(1).mean(dim=1),
        "ic_error": (pred[:, 0]-initial).square().mean(dim=1),
    }


def summarize(values):
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "median": float(np.median(a)), "std": float(a.std())}


def benchmark_model(model, prepared_args, device, warmup=3, repeats=10):
    model.eval()
    with torch.no_grad():
        for _ in range(warmup): model(*prepared_args)
        synchronize(device); timings=[]
        for _ in range(repeats):
            synchronize(device); start=time.perf_counter(); model(*prepared_args); synchronize(device)
            timings.append(time.perf_counter()-start)
    return timing_stats(timings)


def benchmark_solver(callable_solver, warmup=1, repeats=10):
    for _ in range(warmup): callable_solver()
    timings=[]
    for _ in range(repeats):
        start=time.perf_counter(); callable_solver(); timings.append(time.perf_counter()-start)
    return timing_stats(timings)


def timing_stats(values):
    a=np.asarray(values)
    return {"mean_time":float(a.mean()), "std_time":float(a.std()),
            "median_time":float(np.median(a)), "minimum_time":float(a.min())}

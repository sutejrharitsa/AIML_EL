from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import h5py
import numpy as np
from tqdm import tqdm

from src.physics.burgers import random_initial_condition
from src.physics.solver import solve_burgers
from src.physics.spectral_solver import solve_burgers_spectral


def generate_dataset(cfg: dict, force: bool = False) -> Path:
    path = Path(cfg["paths"]["dataset"])
    path.parent.mkdir(parents=True, exist_ok=True)
    d = cfg["data"]
    expected = (d["num_samples"], d["time_steps"], d["spatial_points"])
    if path.exists() and not force:
        with h5py.File(path, "r") as h5:
            if h5["solutions"].shape == expected and int(h5.attrs["seed"]) == cfg["project"]["seed"]:
                return path
        print("Existing dataset does not match this mode; regenerating it.")
    rng = np.random.default_rng(cfg["project"]["seed"])
    x = np.linspace(d["x_min"], d["x_max"], d["spatial_points"], endpoint=False, dtype=np.float64)
    t = np.linspace(d["t_min"], d["t_max"], d["time_steps"], dtype=np.float64)
    initial = np.empty((d["num_samples"], d["spatial_points"]), np.float32)
    solutions = np.empty(expected, np.float32)
    solver = solve_burgers_spectral if d.get("solver") == "spectral" else solve_burgers
    for i in tqdm(range(d["num_samples"]), desc="Generating trajectories"):
        initial[i] = random_initial_condition(x, d["initial_modes"], d["amplitude"], rng)
        solutions[i] = solver(initial[i], d["viscosity"], x, t)
    indices = rng.permutation(d["num_samples"])
    n_train = int(d["split"][0] * len(indices))
    n_val = int(d["split"][1] * len(indices))
    split = indices[:n_train], indices[n_train:n_train+n_val], indices[n_train+n_val:]
    with h5py.File(path, "w") as h5:
        h5.create_dataset("x", data=x)
        h5.create_dataset("t", data=t)
        h5.create_dataset("nu", data=np.float32(d["viscosity"]))
        h5.create_dataset("initial_conditions", data=initial, compression="gzip")
        h5.create_dataset("solutions", data=solutions, compression="gzip")
        for name, values in zip(("train_indices", "val_indices", "test_indices"), split):
            h5.create_dataset(name, data=values)
        h5.attrs.update({"equation": "u_t + u*u_x = nu*u_xx", "domain": "periodic [0, 2*pi)",
                         "viscosity": d["viscosity"], "spatial_resolution": d["spatial_points"],
                         "temporal_resolution": d["time_steps"], "seed": cfg["project"]["seed"],
                         "number_of_samples": d["num_samples"],
                         "creation_timestamp": datetime.now(timezone.utc).isoformat()})
    return path

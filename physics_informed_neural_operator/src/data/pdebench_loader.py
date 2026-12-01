"""Optional, conservative loader for a user-supplied PDEBench HDF5 file."""
from pathlib import Path
import h5py


def inspect_pdebench(path="data/external/1D_Burgers_Sols_Nu0.01.hdf5"):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Optional PDEBench file not found: {path}")
    with h5py.File(path, "r") as h5:
        return {name: obj.shape for name, obj in h5.items() if isinstance(obj, h5py.Dataset)}


def load_pdebench_subset(path, dataset_key: str, count: int = 32):
    with h5py.File(path, "r") as h5:
        data = h5[dataset_key]
        if data.ndim < 3:
            raise ValueError("Expected a trajectory dataset with at least 3 dimensions")
        return data[:min(count, len(data))]

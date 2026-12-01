from __future__ import annotations
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from .preprocessing import GaussianNormalizer


class BurgersDataset(Dataset):
    def __init__(self, path, split: str, input_normalizer=None, target_normalizer=None):
        with h5py.File(path, "r") as h5:
            ids = h5[f"{split}_indices"][:]
            # h5py requires increasing fancy indices. The generated datasets are
            # intentionally compact, so read once and then preserve split order.
            self.initial = h5["initial_conditions"][:][ids]
            self.solution = h5["solutions"][:][ids]
            self.x = h5["x"][:].astype(np.float32)
            self.t = h5["t"][:].astype(np.float32)
            self.nu = float(h5["nu"][()])
        self.input_normalizer = input_normalizer
        self.target_normalizer = target_normalizer

    def __len__(self): return len(self.initial)

    def __getitem__(self, index):
        u0 = torch.from_numpy(self.initial[index])
        target = torch.from_numpy(self.solution[index])
        normalized_u0 = self.input_normalizer.normalize(u0) if self.input_normalizer else u0
        normalized_target = self.target_normalizer.normalize(target) if self.target_normalizer else target
        return {"initial_condition": u0, "input": normalized_u0,
                "solution": target, "target": normalized_target,
                "x": torch.from_numpy(self.x), "t": torch.from_numpy(self.t),
                "nu": torch.tensor(self.nu, dtype=torch.float32)}


def create_loaders(path, batch_size=16, num_workers=0):
    raw_train = BurgersDataset(path, "train")
    input_norm = GaussianNormalizer.fit(raw_train.initial)
    target_norm = GaussianNormalizer.fit(raw_train.solution)
    datasets = {s: BurgersDataset(path, s, input_norm, target_norm) for s in ("train", "val", "test")}
    loaders = {s: DataLoader(ds, batch_size=batch_size, shuffle=s == "train",
                             num_workers=num_workers, pin_memory=False) for s, ds in datasets.items()}
    return loaders, input_norm, target_norm

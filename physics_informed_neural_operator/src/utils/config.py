from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(mode: str = "quick", path: str | Path | None = None) -> dict:
    """Load YAML and materialize the selected QUICK/FULL overrides."""
    path = Path(path) if path else ROOT / "config.yaml"
    with path.open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if mode not in ("quick", "full"):
        raise ValueError("mode must be 'quick' or 'full'")
    cfg = deepcopy(cfg)
    override = cfg[mode]
    cfg["project"]["mode"] = mode
    for key in ("num_samples", "spatial_points", "time_steps"):
        cfg["data"][key] = override[key]
    cfg["training"]["epochs"] = override["epochs"]
    cfg["model"].update(override["model"])
    cfg["paths"] = {
        "root": str(ROOT),
        "dataset": str(ROOT / "data/generated/burgers_dataset.h5"),
        "outputs": str(ROOT / "outputs"),
    }
    return cfg


def ensure_directories(cfg: dict) -> None:
    root = Path(cfg["paths"]["root"])
    for item in ("data/generated", "data/external", "outputs/checkpoints",
                 "outputs/metrics", "outputs/figures", "outputs/animations"):
        (root / item).mkdir(parents=True, exist_ok=True)

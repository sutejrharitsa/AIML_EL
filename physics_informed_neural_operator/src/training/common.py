from __future__ import annotations
from pathlib import Path
import copy
import json
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.models import CNNBaseline, FNO1d, PhysicsInformedFNO
from src.losses.physics_loss import physics_loss


def build_model(name: str, cfg: dict, normalizer=None):
    m, nt = cfg["model"], cfg["data"]["time_steps"]
    if name == "cnn":
        return CNNBaseline(nt, m["cnn_channels"], m["fno_layers"])
    fno = FNO1d(nt, m["fno_modes"], m["fno_width"], m["fno_layers"])
    return PhysicsInformedFNO(fno, normalizer) if name == "pino" else fno


def _move(batch, device):
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


@torch.no_grad()
def validation_losses(model, loader, device, normalizer):
    model.eval(); data_sum = physics_sum = 0.0; count = 0
    for batch in loader:
        batch = _move(batch, device)
        pred = model(batch["input"], batch["x"], batch["nu"])
        data_sum += F.mse_loss(pred, batch["target"]).item() * len(pred)
        physical = normalizer.denormalize(pred).float()
        dx = float(batch["x"][0, 1] - batch["x"][0, 0]); dt = float(batch["t"][0, 1] - batch["t"][0, 0])
        physics_sum += physics_loss(physical, batch["nu"].float(), dx, dt).item() * len(pred)
        count += len(pred)
    return data_sum / count, physics_sum / count


def train_model(name, model, loaders, cfg, device, input_normalizer, target_normalizer, resume=False):
    epochs = cfg["training"]["epochs"][name]
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["learning_rate"],
                                  weight_decay=cfg["training"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(1, epochs))
    amp = bool(cfg["training"].get("use_amp") and device.type == "cuda" and name != "pino")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    p = cfg["physics"]
    lambda_physics = float(p["lambda_physics"])
    history = {key: [] for key in ("train_data_loss", "train_physics_loss", "train_ic_loss", "train_total_loss",
                                    "val_data_loss", "val_physics_loss", "lambda_physics")}
    best, best_state, stale, start_epoch = float("inf"), None, 0, 0
    checkpoint_path = Path(cfg["paths"]["outputs"]) / f"checkpoints/{name}_best.pt"
    if resume and checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        best = float(checkpoint["best_validation_loss"])
        best_state = copy.deepcopy(model.state_dict())
        start_epoch = int(checkpoint["epoch"])
        print(f"Resuming {name.upper()} from epoch {start_epoch} (best validation {best:.4e})")
    for epoch in range(start_epoch, start_epoch + epochs):
        model.train(); sums = {"data": 0.0, "physics": 0.0, "ic": 0.0, "total": 0.0}; seen = 0
        progress = tqdm(loaders["train"], desc=f"{name.upper()} {epoch+1}/{start_epoch+epochs}", leave=False)
        for batch in progress:
            batch = _move(batch, device); optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                pred = model(batch["input"], batch["x"], batch["nu"])
                if name == "pino":
                    dx = float(batch["x"][0, 1]-batch["x"][0, 0]); dt = float(batch["t"][0, 1]-batch["t"][0, 0])
                    weights = {"data": p["lambda_data"], "physics": lambda_physics, "ic": p["lambda_ic"]}
                    loss, terms = model.total_loss(pred, batch["target"], batch["initial_condition"], batch["nu"], dx, dt, weights)
                else:
                    loss = F.mse_loss(pred, batch["target"]); zero = loss.detach() * 0
                    terms = {"data": loss, "physics": zero, "ic": zero, "total": loss}
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            for key in sums: sums[key] += float(terms[key].detach()) * len(pred)
            seen += len(pred); progress.set_postfix(loss=f"{float(loss.detach()):.3g}")
        scheduler.step()
        if name == "pino" and p.get("adaptive_physics_weight"):
            ratio = sums["data"] / max(sums["physics"], 1e-12)
            target = float(max(p["min_lambda"], min(p["max_lambda"], p["lambda_physics"] * ratio)))
            rate = p["adaptation_rate"]
            lambda_physics = (1-rate)*lambda_physics + rate*target
        val_data, val_physics = validation_losses(model, loaders["val"], device, target_normalizer)
        for key in sums: history[f"train_{key}_loss"].append(sums[key]/seen)
        history["val_data_loss"].append(val_data); history["val_physics_loss"].append(val_physics)
        history["lambda_physics"].append(lambda_physics)
        print(f"{name.upper()} epoch {epoch+1}: train={sums['total']/seen:.4e} val={val_data:.4e} pde={val_physics:.4e}")
        if val_data < best:
            best, stale = val_data, 0
            best_state = copy.deepcopy(model.state_dict())
            checkpoint = {"model_state_dict": best_state, "optimizer_state_dict": optimizer.state_dict(),
                          "scheduler_state_dict": scheduler.state_dict(), "epoch": epoch + 1,
                          "best_validation_loss": best, "config": cfg,
                          "normalization": {"input": input_normalizer.state_dict(), "target": target_normalizer.state_dict()},
                          "model_name": name}
            torch.save(checkpoint, checkpoint_path)
        else:
            stale += 1
            if stale >= cfg["training"]["patience"]: break
    if best_state is None:
        raise RuntimeError(f"{name} training did not produce a finite validation checkpoint")
    model.load_state_dict(best_state)
    path = Path(cfg["paths"]["outputs"]) / f"metrics/{name}_history.json"
    path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return model, history

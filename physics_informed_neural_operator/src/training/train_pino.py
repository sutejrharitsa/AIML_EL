from .common import build_model, train_model


def run(loaders, cfg, device, input_norm, target_norm, resume=False):
    model = build_model("pino", cfg, target_norm).to(device)
    return train_model("pino", model, loaders, cfg, device, input_norm, target_norm, resume)

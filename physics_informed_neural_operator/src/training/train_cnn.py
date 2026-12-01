from .common import build_model, train_model


def run(loaders, cfg, device, input_norm, target_norm, resume=False):
    model = build_model("cnn", cfg, target_norm).to(device)
    return train_model("cnn", model, loaders, cfg, device, input_norm, target_norm, resume)

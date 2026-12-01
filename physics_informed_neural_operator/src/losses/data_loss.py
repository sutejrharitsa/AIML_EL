import torch


def relative_l2_loss(prediction, target, eps=1e-8):
    error = torch.linalg.vector_norm((prediction-target).flatten(1), dim=1)
    scale = torch.linalg.vector_norm(target.flatten(1), dim=1).clamp_min(eps)
    return (error / scale).mean()

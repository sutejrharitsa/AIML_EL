import torch.nn.functional as F
from .physics_loss import physics_loss


def combined_pino_loss(prediction_normalized, target_normalized, prediction_physical,
                       initial_condition, nu, dx, dt, lambda_data=1.0,
                       lambda_physics=0.1, lambda_ic=1.0):
    data = F.mse_loss(prediction_normalized, target_normalized)
    physics = physics_loss(prediction_physical.float(), nu.float(), dx, dt)
    initial = F.mse_loss(prediction_physical[:, 0], initial_condition)
    total = lambda_data * data + lambda_physics * physics + lambda_ic * initial
    return total, {"data": data, "physics": physics, "ic": initial, "total": total}

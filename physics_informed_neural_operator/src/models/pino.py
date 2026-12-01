from torch import nn
import torch.nn.functional as F
from src.losses.physics_loss import physics_loss


class PhysicsInformedFNO(nn.Module):
    def __init__(self, fno, target_normalizer=None):
        super().__init__()
        self.fno = fno
        self.target_normalizer = target_normalizer
    def forward(self, *args, **kwargs): return self.fno(*args, **kwargs)
    def physical(self, prediction):
        return self.target_normalizer.denormalize(prediction) if self.target_normalizer else prediction
    def data_loss(self, prediction, target): return F.mse_loss(prediction, target)
    def physics_loss(self, prediction, nu, dx, dt): return physics_loss(self.physical(prediction), nu, dx, dt)
    def initial_condition_loss(self, prediction, initial): return F.mse_loss(self.physical(prediction)[:, 0], initial)
    def total_loss(self, prediction, target, initial, nu, dx, dt, weights):
        terms = {"data": self.data_loss(prediction, target),
                 "physics": self.physics_loss(prediction.float(), nu.float(), dx, dt),
                 "ic": self.initial_condition_loss(prediction, initial)}
        terms["total"] = weights["data"]*terms["data"] + weights["physics"]*terms["physics"] + weights["ic"]*terms["ic"]
        return terms["total"], terms

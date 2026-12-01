import torch
from torch import nn


class PeriodicBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(channels, channels, 5, padding=2, padding_mode="circular"),
                                 nn.GELU(), nn.Conv1d(channels, channels, 5, padding=2, padding_mode="circular"))
        self.norm = nn.GroupNorm(1, channels)
    def forward(self, x): return torch.nn.functional.gelu(self.norm(x + self.net(x)))


class CNNBaseline(nn.Module):
    def __init__(self, time_steps: int, channels: int = 48, layers: int = 4):
        super().__init__()
        self.time_steps = time_steps
        self.lift = nn.Conv1d(3, channels, 1)
        self.blocks = nn.Sequential(*[PeriodicBlock(channels) for _ in range(layers)])
        self.out = nn.Conv1d(channels, time_steps, 1)

    def forward(self, u0, x=None, nu=None):
        batch, n = u0.shape
        if x is None: x = torch.linspace(0, 1, n + 1, device=u0.device)[:-1].expand(batch, -1)
        elif x.ndim == 1: x = x.expand(batch, -1)
        x = (x - x[:, :1]) / (x[:, -1:] - x[:, :1]).clamp_min(1e-6)
        if nu is None: nu = torch.zeros(batch, device=u0.device)
        features = torch.stack((u0, x, nu[:, None].expand(-1, n)), dim=1)
        return self.out(self.blocks(self.lift(features)))

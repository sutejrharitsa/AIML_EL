import torch
from torch import nn
import torch.nn.functional as F
from .spectral_conv import SpectralConv1d


class FNO1d(nn.Module):
    """Map u(x,0) directly to all requested times; output is (batch,time,x)."""
    def __init__(self, time_steps: int, modes: int = 12, width: int = 32, layers: int = 4):
        super().__init__()
        self.time_steps = time_steps
        self.lift = nn.Linear(3, width)
        self.spectral = nn.ModuleList([SpectralConv1d(width, width, modes) for _ in range(layers)])
        self.local = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.GroupNorm(1, width) for _ in range(layers)])
        self.project = nn.Sequential(nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, time_steps))

    def forward(self, u0, x=None, nu=None):
        batch, n = u0.shape
        if x is None:
            x = torch.linspace(0, 1, n + 1, device=u0.device)[:-1].expand(batch, -1)
        elif x.ndim == 1:
            x = x.expand(batch, -1)
        xscaled = (x - x[:, :1]) / ((x[:, -1:] - x[:, :1]).clamp_min(1e-6))
        if nu is None: nu = torch.zeros(batch, device=u0.device)
        nu_feature = nu.reshape(batch, 1).expand(-1, n)
        z = self.lift(torch.stack((u0, xscaled, nu_feature), dim=-1)).permute(0, 2, 1)
        for spectral, local, norm in zip(self.spectral, self.local, self.norms):
            z = F.gelu(norm(spectral(z) + local(z)))
        return self.project(z.permute(0, 2, 1)).permute(0, 2, 1)

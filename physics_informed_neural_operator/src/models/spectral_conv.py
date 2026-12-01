import torch
from torch import nn


class SpectralConv1d(nn.Module):
    """Learned multiplication of retained real-FFT modes."""
    def __init__(self, in_channels: int, out_channels: int, modes: int):
        super().__init__()
        self.in_channels, self.out_channels, self.modes = in_channels, out_channels, modes
        scale = 1 / (in_channels * out_channels) ** 0.5
        self.weight = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes, dtype=torch.cfloat))

    def forward(self, x):
        n = x.shape[-1]
        transformed = torch.fft.rfft(x, dim=-1)
        count = min(self.modes, transformed.shape[-1])
        out = torch.zeros(x.shape[0], self.out_channels, transformed.shape[-1],
                          dtype=transformed.dtype, device=x.device)
        out[..., :count] = torch.einsum("bim,iom->bom", transformed[..., :count], self.weight[..., :count])
        return torch.fft.irfft(out, n=n, dim=-1)

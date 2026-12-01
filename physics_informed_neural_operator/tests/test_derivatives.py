import torch
from src.physics.derivatives import spectral_spatial_derivatives


def test_spectral_derivatives_of_sine():
    n=64; x=torch.arange(n)*2*torch.pi/n; u=torch.sin(x)[None,None]
    ux,uxx=spectral_spatial_derivatives(u)
    assert torch.max(torch.abs(ux[0,0]-torch.cos(x))) < 2e-5
    assert torch.max(torch.abs(uxx[0,0]+torch.sin(x))) < 3e-4

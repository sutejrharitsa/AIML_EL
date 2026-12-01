import torch
from src.models.fno import FNO1d


def test_fno_forward_and_backward():
    model=FNO1d(time_steps=5,modes=4,width=8,layers=2); u=torch.randn(3,16,requires_grad=True)
    out=model(u,nu=torch.full((3,),.01)); assert out.shape==(3,5,16)
    out.square().mean().backward(); assert u.grad is not None

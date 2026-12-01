import torch
from src.losses.physics_loss import burgers_residual,physics_loss


def test_constant_field_has_zero_residual():
    u=torch.full((2,7,32),.4,requires_grad=True); loss=physics_loss(u,torch.tensor([.01,.02]),2*torch.pi/32,.1)
    assert loss.item()<1e-10; loss.backward(); assert u.grad is not None


def test_residual_shape_and_finiteness():
    u=torch.randn(2,7,32); r=burgers_residual(u,.01,2*torch.pi/32,.1)
    assert r.shape==u.shape and torch.isfinite(r).all()

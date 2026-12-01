import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset
from src.models.fno import FNO1d
from src.losses.physics_loss import physics_loss


def test_tiny_training_step_and_evaluation():
    torch.manual_seed(0); n=16; nt=5; x=torch.arange(n)*2*torch.pi/n
    u0=torch.stack([torch.sin(x),torch.cos(x)]); target=u0[:,None].expand(-1,nt,-1).clone()
    model=FNO1d(nt,4,8,2); opt=torch.optim.Adam(model.parameters(),1e-3)
    pred=model(u0,x,torch.full((2,),.01)); loss=torch.nn.functional.mse_loss(pred,target); loss.backward(); opt.step()
    with torch.no_grad(): new=model(u0,x,torch.full((2,),.01))
    assert new.shape==target.shape and torch.isfinite(new).all()
    assert torch.isfinite(physics_loss(new,torch.full((2,),.01),float(2*torch.pi/n),.25))

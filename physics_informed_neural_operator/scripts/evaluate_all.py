from pathlib import Path
import argparse,sys
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.utils.config import load_config,ensure_directories
from src.utils.device import get_device
from src.data.dataset import create_loaders
from src.evaluation.evaluate import load_trained_model,evaluate_models

def resolution_experiment(cfg,device):
    from src.physics.burgers import random_initial_condition
    from src.physics.solver import solve_burgers
    from src.evaluation.metrics import sample_metrics
    import numpy as np,torch,json
    results={}
    for n in (64,128):
        x=np.linspace(0,2*np.pi,n,endpoint=False,dtype=np.float32); t=np.linspace(0,1,cfg["data"]["time_steps"],dtype=np.float32)
        rng=np.random.default_rng(cfg["project"]["seed"]+99); values=[]
        for _ in range(10):
            u0=random_initial_condition(x,cfg["data"]["initial_modes"],cfg["data"]["amplitude"],rng); true=solve_burgers(u0,cfg["data"]["viscosity"],x,t)
            for name in ("fno","pino"):
                model,inp,out=load_trained_model(name,cfg,device); a=torch.tensor(inp.normalize(u0))[None].to(device); xx=torch.tensor(x)[None].to(device); nu=torch.tensor([cfg["data"]["viscosity"]],device=device)
                with torch.no_grad(): pred=out.denormalize(model(a,xx,nu)).cpu()
                rel=torch.linalg.vector_norm(pred-torch.tensor(true)[None])/torch.linalg.vector_norm(torch.tensor(true)); values.append((name,float(rel)))
        results[str(n)]={name:float(np.mean([v for k,v in values if k==name])) for name in ("fno","pino")}
    (ROOT/"outputs/metrics/resolution_generalization.json").write_text(json.dumps(results,indent=2)); print(results)

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--mode",choices=["quick","full"],default="quick"); p.add_argument("--experiment",choices=["standard","resolution"],default="standard"); a=p.parse_args()
    cfg=load_config(a.mode); ensure_directories(cfg); device=get_device();
    if a.experiment=="resolution": resolution_experiment(cfg,device)
    else:
        loaders,_,target=create_loaders(cfg["paths"]["dataset"],cfg["training"]["batch_size"],0)
        models={n:load_trained_model(n,cfg,device)[0] for n in ("cnn","fno","pino")}; _,rows=evaluate_models(models,loaders["test"],cfg,device,target,{},True)
        import pandas as pd; print(pd.DataFrame(rows).to_string(index=False))

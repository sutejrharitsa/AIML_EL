from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import torch

from src.training.common import build_model
from src.data.preprocessing import GaussianNormalizer
from src.evaluation.metrics import sample_metrics, summarize, benchmark_model, benchmark_solver
from src.physics.solver import solve_burgers
from src.visualization.plots import generate_all_plots
from src.visualization.animations import make_comparison_animation


def load_trained_model(name, cfg, device):
    path = Path(cfg["paths"]["outputs"]) / f"checkpoints/{name}_best.pt"
    if not path.exists(): raise FileNotFoundError(f"Missing {path}; run python scripts/train_all.py --mode quick")
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    target_norm = GaussianNormalizer.from_state_dict(checkpoint["normalization"]["target"])
    input_norm = GaussianNormalizer.from_state_dict(checkpoint["normalization"]["input"])
    model = build_model(name, checkpoint["config"], target_norm).to(device)
    model.load_state_dict(checkpoint["model_state_dict"]); model.eval()
    return model, input_norm, target_norm


@torch.no_grad()
def _predict(model, batch, device, normalizer):
    args = (batch["input"].to(device), batch["x"].to(device), batch["nu"].to(device))
    return normalizer.denormalize(model(*args)).float(), args


def evaluate_models(models, loader, cfg, device, target_normalizer, histories=None, make_outputs=True):
    names = list(models); collected = {n: {k: [] for k in ("mse","mae","relative_l2","max_absolute_error","pde_residual","ic_error")} for n in names}
    predictions={n:[] for n in names}; truths=[]; initials=[]
    first_batch=None
    for batch in loader:
        if first_batch is None: first_batch=batch
        true=batch["solution"].to(device); initial=batch["initial_condition"].to(device)
        dx=float(batch["x"][0,1]-batch["x"][0,0]); dt=float(batch["t"][0,1]-batch["t"][0,0])
        truths.append(true.cpu()); initials.append(initial.cpu())
        for name,model in models.items():
            pred,_=_predict(model,batch,device,target_normalizer); predictions[name].append(pred.cpu())
            metrics=sample_metrics(pred,true,initial,batch["nu"].to(device),dx,dt)
            for key,value in metrics.items(): collected[name][key].extend(value.cpu().tolist())
    truth=torch.cat(truths).numpy(); initial=np.concatenate([v.numpy() for v in initials]); preds={n:torch.cat(v).numpy() for n,v in predictions.items()}
    warmup=cfg["evaluation"]["warmup_runs"]; repeats=cfg["evaluation"]["benchmark_runs"]
    result={}
    for name,model in models.items():
        _,args=_predict(model,first_batch,device,target_normalizer)
        single=tuple(a[:1] for a in args); timing=benchmark_model(model,single,device,warmup,repeats)
        result[name]={key:summarize(value) for key,value in collected[name].items()}
        result[name]["inference_time"] = timing
        result[name]["parameters"] = sum(p.numel() for p in model.parameters())
    ds=loader.dataset; x=ds.x; t=ds.t; nu=ds.nu
    solver_timing=benchmark_solver(lambda: solve_burgers(initial[0],nu,x,t),1,repeats)
    timing_rows=[]
    for name in names:
        speed=solver_timing["mean_time"]/result[name]["inference_time"]["mean_time"]
        result[name]["inference_time"]["speedup_vs_numerical"]=speed
    timing_rows.append({"timestamp":datetime.now(timezone.utc).isoformat(),"device":"cpu","model":"numerical_solver","resolution":len(x),"viscosity":nu,"warmup_runs":1,"benchmark_runs":repeats,**solver_timing,"speedup_vs_numerical":1.0})
    for name in names:
        timing_rows.append({"timestamp":datetime.now(timezone.utc).isoformat(),"device":str(device),"model":name,"resolution":len(x),"viscosity":nu,"warmup_runs":warmup,"benchmark_runs":repeats,**result[name]["inference_time"]})
    output=Path(cfg["paths"]["outputs"]); metrics_dir=output/"metrics"; metrics_dir.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name in names:
        rows.append({"Model":name.upper(),"Parameters":result[name]["parameters"],"Test MSE":result[name]["mse"]["mean"],"Test MAE":result[name]["mae"]["mean"],"Relative L2":result[name]["relative_l2"]["mean"],"PDE Residual":result[name]["pde_residual"]["mean"],"IC Error":result[name]["ic_error"]["mean"],"Inference Time":result[name]["inference_time"]["mean_time"]})
    pd.DataFrame(rows).to_csv(metrics_dir/"final_comparison.csv",index=False)
    (metrics_dir/"final_comparison.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    pd.DataFrame(timing_rows).to_csv(metrics_dir/"timing_comparison.csv",index=False)
    (metrics_dir/"timing_comparison.json").write_text(json.dumps(timing_rows,indent=2),encoding="utf-8")
    summary_lines=["## Numerical Solver vs Neural Operator","",f"Hardware/device: {device}",f"Spatial resolution: {len(x)}",f"Viscosity: {nu}",f"Prediction interval: [{t[0]}, {t[-1]}]","","| Method | Mean Time | Std | Relative L2 | PDE Residual | Speedup |","|---|---:|---:|---:|---:|---:|",f"| Numerical Solver | {solver_timing['mean_time']:.6f}s | {solver_timing['std_time']:.6f}s | Reference | Reference | 1.00x |"]
    for name in names:
        tm=result[name]["inference_time"]; summary_lines.append(f"| {name.upper()} | {tm['mean_time']:.6f}s | {tm['std_time']:.6f}s | {result[name]['relative_l2']['mean']:.6g} | {result[name]['pde_residual']['mean']:.6g} | {tm['speedup_vs_numerical']:.2f}x |")
    summary_lines += ["","The neural operator requires an offline training phase. The reported inference benchmark measures prediction time after the model has already been trained.","Once trained, the neural operator can act as a surrogate for repeated PDE solves. Results are hardware-, resolution-, implementation-, and problem-dependent."]
    (metrics_dir/"benchmark_summary.md").write_text("\n".join(summary_lines),encoding="utf-8")
    if make_outputs:
        generate_all_plots(truth,preds,initial,x,t,collected,result,histories or {},output)
        if cfg["evaluation"].get("make_animation"):
            make_comparison_animation(truth[0],preds.get("fno",truth)[0],preds.get("pino",truth)[0],x,t,output/"animations/burgers_comparison.gif")
    return result, rows

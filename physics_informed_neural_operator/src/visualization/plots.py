from __future__ import annotations
from pathlib import Path
import os
import json
import numpy as np
_mpl_cache = Path(__file__).resolve().parents[2] / "outputs" / ".matplotlib"
_mpl_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_cache))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _save(fig, path):
    fig.tight_layout(); fig.savefig(path,dpi=170,bbox_inches="tight"); plt.close(fig)


def _heat(ax,data,x,t,title,cmap="viridis"):
    im=ax.imshow(data,origin="lower",aspect="auto",extent=[x[0],x[-1],t[0],t[-1]],cmap=cmap)
    ax.set(title=title,xlabel="x",ylabel="time t"); plt.colorbar(im,ax=ax,label="u(x,t)" if cmap!="magma" else "absolute error")


def generate_all_plots(truth,preds,initial,x,t,collected,results,histories,output):
    out=Path(output)/"figures"; out.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(7,3)); ax.plot(x,initial[0]); ax.set(xlabel="x",ylabel="u(x,0)",title="Initial condition"); ax.grid(alpha=.3); _save(fig,out/"initial_condition.png")
    for name,data in [("ground_truth",truth),*preds.items()]:
        fig,ax=plt.subplots(figsize=(7,4)); _heat(ax,data[0],x,t,name.replace("_"," ").title()); _save(fig,out/f"{name}_solution.png")
    focus="pino" if "pino" in preds else list(preds)[-1]
    errors=np.asarray(collected[focus]["relative_l2"]); order=np.argsort(errors)
    cases={"best_case":int(order[0]),"median_case":int(order[len(order)//2]),"worst_case":int(order[-1])}
    for filename,index in cases.items():
        names=["Ground truth"]+list(preds); fig,axes=plt.subplots(2,len(names),figsize=(4*len(names),7),squeeze=False)
        _heat(axes[0,0],truth[index],x,t,f"{names[0]} ({filename.replace('_',' ')})")
        axes[1,0].axis("off")
        for j,name in enumerate(preds,1):
            _heat(axes[0,j],preds[name][index],x,t,name.upper())
            _heat(axes[1,j],np.abs(preds[name][index]-truth[index]),x,t,f"{name.upper()} absolute error","magma")
        _save(fig,out/f"{filename}.png")
    idx=cases["median_case"]; selected=sorted(set([0,len(t)//2,len(t)-1])); fig,axes=plt.subplots(len(selected),1,figsize=(8,3*len(selected)),squeeze=False)
    for ax,k in zip(axes[:,0],selected):
        ax.plot(x,truth[idx,k],"k",label="Ground truth",linewidth=2)
        for name in preds: ax.plot(x,preds[name][idx,k],label=name.upper(),alpha=.85)
        ax.set(xlabel="x",ylabel="u(x,t)",title=f"Solution at t={t[k]:.2f}"); ax.legend(ncol=4); ax.grid(alpha=.2)
    _save(fig,out/"selected_times.png")
    fig,axes=plt.subplots(1,2,figsize=(12,4));
    labels=list(results); rel=[results[n]["relative_l2"]["mean"] for n in labels]; pde=[results[n]["pde_residual"]["mean"] for n in labels]
    axes[0].bar(labels,rel); axes[0].set(title="Prediction error",ylabel="mean relative L2")
    axes[1].bar(labels,pde); axes[1].set(title="Physics consistency",ylabel="mean squared PDE residual"); _save(fig,out/"model_comparison.png")
    fig,ax=plt.subplots(figsize=(7,4)); ax.boxplot([collected[n]["relative_l2"] for n in labels],tick_labels=[n.upper() for n in labels],showfliers=True); ax.set(ylabel="relative L2",title="Test error distribution"); ax.grid(axis="y",alpha=.2); _save(fig,out/"error_distribution.png")
    compare=[n for n in ("fno","pino") if n in labels]; fig,ax=plt.subplots(figsize=(7,4)); ax.boxplot([collected[n]["pde_residual"] for n in compare],tick_labels=[n.upper() for n in compare]); ax.set(ylabel="mean squared Burgers residual",title="PDE residual comparison"); ax.ticklabel_format(axis="y",style="sci",scilimits=(0,0)); _save(fig,out/"pde_residual_comparison.png")
    fig,ax=plt.subplots(figsize=(7,4)); ax.bar([n.upper() for n in labels],[results[n]["inference_time"]["mean_time"] for n in labels],yerr=[results[n]["inference_time"]["std_time"] for n in labels],capsize=4); ax.set(ylabel="seconds per single prediction",title="Measured neural inference time"); _save(fig,out/"inference_time_comparison.png")
    if histories:
        fig,ax=plt.subplots(figsize=(8,5))
        for name,h in histories.items():
            ax.plot(h["train_data_loss"],label=f"{name.upper()} train"); ax.plot(h["val_data_loss"],"--",label=f"{name.upper()} validation")
        ax.set(xlabel="epoch",ylabel="normalized MSE",title="Training curves",yscale="log"); ax.legend(ncol=2); ax.grid(alpha=.2); _save(fig,out/"training_curves.png")
        if "pino" in histories:
            h=histories["pino"]; fig,axes=plt.subplots(1,2,figsize=(12,4))
            for key in ("train_data_loss","train_physics_loss","train_ic_loss","train_total_loss"): axes[0].plot(h[key],label=key.replace("train_","").replace("_"," "))
            axes[0].set(xlabel="epoch",ylabel="loss",yscale="log",title="PINO loss components"); axes[0].legend(); axes[1].plot(h["lambda_physics"]); axes[1].set(xlabel="epoch",ylabel="lambda physics",title="Adaptive physics weight")
            _save(fig,out/"pino_loss_components.png")
            fig,ax=plt.subplots(figsize=(7,4)); ax.plot(h["train_physics_loss"],label="train"); ax.plot(h["val_physics_loss"],label="validation"); ax.set(xlabel="epoch",ylabel="PDE residual MSE",yscale="log",title="Physics loss"); ax.legend(); _save(fig,out/"physics_loss.png")

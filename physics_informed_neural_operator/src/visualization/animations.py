from pathlib import Path
import os
_mpl_cache = Path(__file__).resolve().parents[2] / "outputs" / ".matplotlib"
_mpl_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_cache))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np


def make_comparison_animation(truth,fno,pino,x,t,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(2,3,figsize=(12,6)); names=["Numerical ground truth","FNO","PINO"]
    fields=[truth,fno,pino]; lines=[]; error_lines=[]
    ymin=min(v.min() for v in fields); ymax=max(v.max() for v in fields)
    emax=max(np.abs(fno-truth).max(),np.abs(pino-truth).max(),1e-6)
    for j,(name,field) in enumerate(zip(names,fields)):
        line,=axes[0,j].plot(x,field[0]); lines.append(line); axes[0,j].set(title=name,xlabel="x",ylabel="u(x,t)",ylim=(ymin,ymax)); axes[0,j].grid(alpha=.2)
        err,=axes[1,j].plot(x,np.abs(field[0]-truth[0])); error_lines.append(err); axes[1,j].set(title="Absolute error",xlabel="x",ylabel="error",ylim=(0,emax)); axes[1,j].grid(alpha=.2)
    def update(i):
        for j,field in enumerate(fields): lines[j].set_ydata(field[i]); error_lines[j].set_ydata(np.abs(field[i]-truth[i]))
        fig.suptitle(f"Burgers evolution: t = {t[i]:.2f}"); return lines+error_lines
    animation=FuncAnimation(fig,update,frames=len(t),interval=120,blit=False)
    animation.save(path,writer=PillowWriter(fps=8)); plt.close(fig)

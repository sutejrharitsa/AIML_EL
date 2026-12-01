# Physics-Informed Fourier Neural Operator for Nonlinear PDE Dynamics (PINO-FNO)

An end-to-end final-year AIML research project that learns the solution operator
of the periodic one-dimensional viscous Burgers equation. It compares a local
CNN, a data-driven Fourier Neural Operator (FNO), and a Physics-Informed Neural
Operator (PINO) against a numerical reference solver.

> **No external dataset is required to run the project.** The project generates
> its own Burgers trajectories, splits whole trajectories before training, and
> computes normalization statistics from the training split only.

## Scientific problem

The governing equation is

$$u_t + u u_x = \nu u_{xx}, \qquad x\in[0,2\pi),\quad t\in[0,1],$$

with a periodic spatial boundary. The learned mapping is a map between
functions, $u(x,0)\mapsto u(x,t)$, rather than feature-to-class prediction.
PDEs compactly describe conservation and transport; repeated conventional
simulation is reliable but can be expensive in parameter studies, optimization,
and uncertainty quantification.

The numerical reference uses a conservative Rusanov flux, centered diffusion,
adaptive CFL/diffusion-limited internal time steps, and SSP-RK2 integration. The
FNO transforms latent fields with an FFT, learns complex multipliers on retained
low-frequency modes, combines them with local $1\times1$ projections, and maps
the initial condition to the complete saved trajectory. The CNN uses only local
periodic convolutions.

The ordinary FNO minimizes $L_\text{data}$. PINO minimizes

$$L = \lambda_d L_\text{data} + \lambda_p\,\mathbb E[(u_t+uu_x-\nu u_{xx})^2]
+ \lambda_{IC} L_{IC}.$$

All derivative operations used in the physics loss are differentiable. Time
uses finite differences and space uses periodic spectral differentiation. PINO
does not “discover physics”: it learns an approximate solution operator while
using a known equation as a training constraint.

## Architecture and data flow

```text
Fourier-series initial conditions -> numerical solver -> HDF5 trajectories
                                                   |-> CNN
                                                   |-> data-driven FNO
                                                   `-> PINO + PDE/IC losses
                                                            |
                    held-out metrics, plots, animation, and measured benchmark
```

Initial conditions are bounded, smooth truncated Fourier series. HDF5 stores
`x`, `t`, `nu`, initial conditions, trajectories, trajectory-level split
indices, and provenance metadata. QUICK creates 200 trajectories at $64\times21$;
FULL creates 1000 at $128\times41$. Existing incompatible generated data is
regenerated automatically.

## Installation

Python 3.10+ is required. On Windows, replace `python` with `py` if needed.

```bash
cd physics_informed_neural_operator
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Device priority is CUDA, Apple MPS, then CPU. CUDA AMP is enabled only for the
data-only models; PINO physics derivatives remain full precision. Fixed seeds
are applied, though some accelerator operations may not be bit-for-bit
deterministic across hardware and library releases.

## QUICK start

```bash
python scripts/train_all.py --mode quick
streamlit run app.py
```

The first command generates data if needed, trains all models, selects the best
validation checkpoints, evaluates one held-out test split, saves real metrics,
produces plots and a GIF, reload-checks checkpoints, and prints a summary.

### Interactive demonstration

The Streamlit frontend is organized into two presentation-ready tabs:

1. **Project Explained** introduces the problem, equation, operator-learning
   pipeline, application areas, and technical vocabulary in accessible language.
2. **Interactive Simulation Lab** exposes the initial-field family, random seed,
   Fourier complexity, amplitude, viscosity, spatial resolution, 3-D model
   spotlight, and camera orbit. The controls drive the actual numerical solve.

The laboratory includes an interactive auto-rotating 3-D space-time surface.
It can also be manually rotated, zoomed, and hovered to inspect exact
coordinates and field values. Changing viscosity, resolution, or the
initial-condition family beyond the principal training setup is explicitly
identified as a neural-model extrapolation experiment.

Individual commands:

```bash
python scripts/generate_data.py --mode quick
python scripts/train_all.py --mode full
python scripts/train_all.py --mode quick --resume
python scripts/evaluate_all.py
python scripts/evaluate_all.py --experiment resolution
python scripts/make_demo.py
python -m pytest
```

FULL is intended for final experiments and is configurable in `config.yaml`.
`--resume` restores the model, optimizer, and scheduler state and continues for
the configured number of epochs; the default deliberately begins a clean run.

## Evaluation and interpretation

Every model is evaluated on identical held-out trajectories. Reports include
MSE, MAE, relative $L_2$, maximum absolute error, mean-squared Burgers residual,
initial-condition error, parameter count, and separately timed inference. Mean,
median, and standard deviation are retained in JSON. Best, median, and worst
cases prevent averages from hiding failure modes. Generated results live in:

- `outputs/metrics/final_comparison.{csv,json}`
- `outputs/metrics/timing_comparison.{csv,json}` and `benchmark_summary.md`
- `outputs/figures/` and `outputs/animations/burgers_comparison.gif`
- `outputs/checkpoints/{cnn,fno,pino}_best.pt`

No metric is hard-coded. QUICK is a pipeline demonstration, not evidence of
convergence or superiority. Examine both prediction error and PDE residual:
physics regularization may improve consistency while worsening fit if its weight
is poorly balanced. Adaptive weighting is bounded and gradually updated.

The Streamlit **Traditional Solver vs AI Surrogate** benchmark solves the exact
same configured problem. It excludes loading, plotting, and UI time; warms up
neural models; synchronizes CUDA; repeats measurements; and supports a single
query or batch of 32. **The neural operator requires an offline training phase.
The reported inference benchmark measures prediction time after the model has
already been trained.** Once trained, the operator can be a surrogate for
repeated solves. Speedups are hardware-, resolution-, implementation-, and
problem-dependent and do not compare training time with one simulation.

## Optional resolution and PDEBench validation

`python scripts/evaluate_all.py --experiment resolution` applies weights learned
at 64 points directly at 64 and 128 points. Coordinates are regenerated and no
learned Fourier weights are interpolated; targets are newly solved at each grid.
This experiment reports rather than assumes resolution generalization.

For optional external validation, place only the official PDEBench file
`1D_Burgers_Sols_Nu0.01.hdf5` at
`data/external/1D_Burgers_Sols_Nu0.01.hdf5`. Inspect its keys with
`src.data.pdebench_loader.inspect_pdebench` before selecting a small subset. The
complete Burgers collection is very large and unnecessary. Nothing downloads it
automatically. Official source: PDEBench / DaRUS, DOI
[10.18419/DARUS-2986](https://doi.org/10.18419/darus-2986).

## Project structure

```text
config.yaml, app.py, scripts/          configuration, UI, entry points
src/physics/                           equation, solver, derivatives
src/data/                              generation, HDF5 datasets, normalization
src/models/                            CNN, spectral convolution, FNO, PINO
src/losses/, src/training/             objectives and reproducible training
src/evaluation/, src/visualization/    metrics, timing, plots, animation
tests/                                 CPU unit and tiny integration tests
data/                                  generated and optional external inputs
outputs/                               checkpoints and measured artifacts
```

## Limitations and future work

The finite-resolution reference has numerical error; spectral residuals can
penalize shocks differently from the dissipative finite-volume solver. The model
is trained near one viscosity and one initial-condition distribution. QUICK is
small, and surrogate performance outside that family is not guaranteed.
Realistic extensions include 2-D Darcy flow, Navier–Stokes, reaction–diffusion,
multi-parameter families, adaptive resolution, calibrated uncertainty, transfer
between PDE families, and multi-GPU training.

## References

1. Z. Li et al., “Fourier Neural Operator for Parametric Partial Differential
   Equations,” ICLR 2021, [arXiv:2010.08895](https://arxiv.org/abs/2010.08895).
2. Z. Li et al., “Physics-Informed Neural Operator for Learning Partial
   Differential Equations,” [arXiv:2111.03794](https://arxiv.org/abs/2111.03794).
3. M. Takamoto et al., “PDEBench: An Extensive Benchmark for Scientific Machine
   Learning,” NeurIPS Datasets and Benchmarks 2022,
   [arXiv:2210.07182](https://arxiv.org/abs/2210.07182).
4. [PyTorch documentation](https://pytorch.org/docs/stable/).
5. The [`neuraloperator/physics_informed`](https://github.com/neuraloperator/physics_informed)
   repository is acknowledged as a reference implementation; this project uses
   its own compact architecture and training pipeline.

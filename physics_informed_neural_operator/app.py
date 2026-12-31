from datetime import datetime, timezone
from html import escape
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.evaluation.evaluate import load_trained_model
from src.evaluation.metrics import benchmark_model, benchmark_solver, sample_metrics
from src.physics.burgers import random_initial_condition
from src.physics.solver import solve_burgers
from src.utils.config import ensure_directories, load_config
from src.utils.device import get_device

st.set_page_config(
    page_title="PINO-FNO // PROPULSION & FLUID TELEMETRY",
    page_icon="⌖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Chakra+Petch:wght@500;600;700&family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600&display=swap');

:root {
  --void: #030508;
  --chamber: #070b12;
  --panel: #0a1019;
  --border: #182334;
  --border-hi: #283b57;
  --ink: #e8f0fa;
  --muted: #7c92ae;
  --cyan: #00e5ff;
  --amber: #ffb000;
  --emerald: #00ff9d;
  --crimson: #ff3355;
}

.stApp {
  background: var(--void);
  color: var(--ink);
}

.stApp:before {
  content: "";
  position: fixed;
  inset: 0;
  pointer-events: none;
  opacity: 0.25;
  background-image:
    linear-gradient(rgba(0, 229, 255, 0.08) 1px, transparent 1px),
    linear-gradient(90deg, rgba(0, 229, 255, 0.08) 1px, transparent 1px);
  background-size: 48px 48px;
}

.main .block-container {
  max-width: 1560px;
  padding-top: 0.9rem;
  padding-bottom: 3rem;
}

h1, h2, h3, h4 {
  font-family: 'Chakra Petch', sans-serif !important;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: #f4f8ff;
}

p, li, label, .stMarkdown {
  font-family: 'Inter', sans-serif;
}

[data-testid="stSidebar"] {
  background: #05080f;
  border-right: 1px solid var(--border);
}

[data-testid="stMetric"] {
  background: var(--panel);
  border: 1px solid var(--border);
  border-top: 2px solid var(--border-hi);
  border-radius: 2px;
  padding: 13px 15px;
  box-shadow: inset 0 0 24px rgba(0, 229, 255, 0.02);
}

[data-testid="stMetricLabel"] {
  font-family: 'IBM Plex Mono', monospace !important;
  font-size: 10.5px !important;
  text-transform: uppercase;
  letter-spacing: 0.12em;
  color: var(--muted) !important;
}

[data-testid="stMetricValue"] {
  font-family: 'IBM Plex Mono', monospace !important;
  font-size: 1.55rem !important;
  color: #f4f8ff !important;
}

[data-baseweb="tab-list"] {
  gap: 6px;
  background: var(--chamber);
  border: 1px solid var(--border);
  padding: 4px;
  border-radius: 2px;
}

[data-baseweb="tab"] {
  height: 40px;
  border-radius: 2px;
  padding: 0 18px;
  font-family: 'IBM Plex Mono', monospace;
  font-weight: 600;
  font-size: 11.5px;
  letter-spacing: 0.08em;
  color: var(--muted);
}

[aria-selected="true"] {
  background: rgba(0, 229, 255, 0.1) !important;
  border: 1px solid rgba(0, 229, 255, 0.55) !important;
  color: var(--cyan) !important;
}

/* MISSION CONTROL HEADER WITH HUD CORNER BRACKETS */
.hud-header {
  position: relative;
  padding: 20px 26px 18px;
  background:
    linear-gradient(90deg, rgba(0, 229, 255, 0.05) 0%, transparent 45%),
    var(--chamber);
  border: 1px solid var(--border);
  border-radius: 2px;
  margin-bottom: 14px;
}

.hud-header:before, .hud-header:after {
  content: "";
  position: absolute;
  width: 14px;
  height: 14px;
  border-color: var(--cyan);
  border-style: solid;
}

.hud-header:before {
  top: -1px;
  left: -1px;
  border-width: 2px 0 0 2px;
}

.hud-header:after {
  bottom: -1px;
  right: -1px;
  border-width: 0 2px 2px 0;
}

.hud-top-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
  border-bottom: 1px solid var(--border);
  padding-bottom: 10px;
  margin-bottom: 12px;
  font: 500 11px 'IBM Plex Mono', monospace;
  letter-spacing: 0.12em;
  color: var(--muted);
}

.hud-sys-id {
  color: var(--cyan);
  font-weight: 600;
}

.hud-title {
  font-family: 'Chakra Petch', sans-serif;
  font-size: clamp(1.65rem, 2.8vw, 2.55rem);
  font-weight: 700;
  letter-spacing: 0.05em;
  line-height: 1.05;
  color: #f4f8ff;
  margin: 0 0 8px 0;
  text-transform: uppercase;
}

.hud-sub {
  color: #9bb0ca;
  font-size: 0.94rem;
  max-width: 960px;
  line-height: 1.55;
  margin: 0 0 12px 0;
}

.spec-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  padding-top: 10px;
  border-top: 1px dashed var(--border);
  font: 500 11px 'IBM Plex Mono', monospace;
}

.spec-cell {
  padding: 4px 10px;
  background: var(--void);
  border: 1px solid var(--border);
  color: #c2d4eb;
}

.spec-cell span {
  color: var(--muted);
  margin-right: 6px;
}

.spec-nominal {
  border-color: rgba(0, 255, 157, 0.4);
  color: var(--emerald);
}

.section-tag {
  font: 600 11px 'IBM Plex Mono', monospace;
  letter-spacing: 0.16em;
  color: var(--amber);
  text-transform: uppercase;
  margin: 14px 0 6px 0;
}

.lab-card {
  height: 100%;
  padding: 18px 20px;
  background: var(--panel);
  border: 1px solid var(--border);
  border-left: 2px solid var(--cyan);
  border-radius: 2px;
}

.lab-card h3 {
  font-size: 1rem;
  margin: 6px 0 8px 0;
  color: #f4f8ff;
}

.lab-card p {
  color: var(--muted);
  font-size: 0.9rem;
  line-height: 1.56;
  margin: 0;
}

.lab-note {
  padding: 11px 15px;
  background: #060b14;
  border: 1px solid var(--border);
  border-left: 3px solid var(--amber);
  border-radius: 2px;
  color: #bfd0e6;
  font-size: 0.88rem;
  line-height: 1.52;
  margin: 6px 0 12px 0;
}

.lab-note b {
  color: #f4f8ff;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.82rem;
  letter-spacing: 0.05em;
  text-transform: uppercase;
}

.formula-box {
  padding: 14px 18px;
  background: var(--void);
  border: 1px solid var(--border-hi);
  border-left: 3px solid var(--cyan);
  border-radius: 2px;
  font: 500 12.5px/1.75 'IBM Plex Mono', monospace;
  color: #ccf6ff;
}

.sidebar-hud {
  padding: 12px 13px;
  background: var(--void);
  border: 1px solid var(--border-hi);
  border-left: 2px solid var(--emerald);
  border-radius: 2px;
  font: 11.5px/1.7 'IBM Plex Mono', monospace;
  color: #c5d6ec;
}

.pulse-dot {
  display: inline-block;
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--emerald);
  box-shadow: 0 0 8px var(--emerald);
  margin-right: 7px;
}

.footer {
  margin-top: 2.2rem;
  padding-top: 0.9rem;
  border-top: 1px solid var(--border);
  font: 10.5px 'IBM Plex Mono', monospace;
  letter-spacing: 0.14em;
  color: #556a85;
}

div.stButton > button {
  border-radius: 2px;
  font-family: 'IBM Plex Mono', monospace;
  font-weight: 600;
  font-size: 12px;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  border: 1px solid var(--border-hi);
  background: var(--panel);
  color: var(--ink);
  padding: 0.6rem 1rem;
}

div.stButton > button[kind="primary"] {
  background: linear-gradient(90deg, rgba(0, 229, 255, 0.16), rgba(0, 255, 157, 0.12));
  border: 1px solid var(--cyan);
  color: #f4f8ff;
  box-shadow: 0 0 18px rgba(0, 229, 255, 0.16);
}

div.stButton > button[kind="primary"]:hover {
  background: rgba(0, 229, 255, 0.24);
  border-color: #7ef2ff;
  box-shadow: 0 0 26px rgba(0, 229, 255, 0.3);
}
</style>
""",
    unsafe_allow_html=True,
)

cfg = load_config("quick")
ensure_directories(cfg)
device = get_device()
t = np.linspace(0.0, 1.0, cfg["data"]["time_steps"], dtype=np.float32)


@st.cache_resource
def load_models():
    return {name: load_trained_model(name, cfg, device) for name in ("cnn", "fno", "pino")}


checkpoint_ready = all(
    (ROOT / f"outputs/checkpoints/{name}_best.pt").exists() for name in ("cnn", "fno", "pino")
)
models = load_models() if checkpoint_ready else None


def make_initial_condition(kind, grid, modes, amplitude, seed):
    if kind == "Random Fourier mixture":
        return random_initial_condition(grid, modes, amplitude, np.random.default_rng(seed))
    if kind == "Single harmonic wave":
        return (amplitude * np.sin(modes * grid)).astype(np.float32)
    if kind == "Localized wave packet":
        envelope = np.exp(-0.5 * ((grid - np.pi) / 0.75) ** 2)
        return (amplitude * envelope * np.cos(modes * (grid - np.pi))).astype(np.float32)
    return (amplitude * (0.7 * np.sin(modes * grid) + 0.3 * np.cos((modes + 1) * grid))).astype(
        np.float32
    )


def telemetry_bus(lines, height=195):
    rows = "".join(
        f'<div class="line" style="animation-delay:{i * 0.18:.2f}s"><span>[{i + 1:02d}]</span> {escape(line)}</div>'
        for i, line in enumerate(lines)
    )
    st.html(
        f"""
        <style>
        .bus {{
          min-height: {height - 25}px;
          border: 1px solid #182334;
          border-left: 2px solid #00e5ff;
          border-radius: 2px;
          background: #04070d;
          color: #b7cae0;
          padding: 11px 16px;
          font: 12px/1.68 'IBM Plex Mono', Consolas, monospace;
          overflow: hidden;
        }}
        .bus-hdr {{
          color: #6b819e;
          border-bottom: 1px solid #152031;
          padding-bottom: 6px;
          margin-bottom: 7px;
          font-size: 10.5px;
          letter-spacing: 0.14em;
        }}
        .bus-hdr b {{ color: #00e5ff; }}
        .bus .line {{ opacity: 0; white-space: nowrap; animation: reveal 0.2s forwards; }}
        .bus .line span {{ color: #ffb000; margin-right: 6px; }}
        .bus .line:last-child {{ color: #00ff9d; }}
        @keyframes reveal {{ to {{ opacity: 1; }} }}
        </style>
        <div class="bus">
          <div class="bus-hdr"><b>SYS//BUS</b> · REAL-TIME SOLVER & SPECTRAL OPERATOR TELEMETRY</div>
          {rows}
        </div>
        """
    )


def _camera_eye(preset):
    if preset == "Shockwave profile":
        return {"x": 0.05, "y": -2.25, "z": 0.42}
    if preset == "Spectral top-down":
        return {"x": 0.0, "y": -0.01, "z": 2.45}
    return {"x": 1.62, "y": -1.68, "z": 0.94}


def _chamber_scene(x_title, y_title, z_title, eye):
    return dict(
        xaxis=dict(
            title=x_title,
            backgroundcolor="#04070d",
            gridcolor="#132033",
            showbackground=True,
            zerolinecolor="#243a59",
            color="#88a0bd",
            tickfont=dict(family="IBM Plex Mono", size=10),
        ),
        yaxis=dict(
            title=y_title,
            backgroundcolor="#04070d",
            gridcolor="#132033",
            showbackground=True,
            zerolinecolor="#243a59",
            color="#88a0bd",
            tickfont=dict(family="IBM Plex Mono", size=10),
        ),
        zaxis=dict(
            title=z_title,
            backgroundcolor="#060a13",
            gridcolor="#132033",
            showbackground=True,
            zerolinecolor="#243a59",
            color="#88a0bd",
            tickfont=dict(family="IBM Plex Mono", size=10),
        ),
        camera={"eye": eye},
        aspectratio={"x": 1.38, "y": 1.0, "z": 0.64},
    )


# Schlieren / Infrared CFD Colormap (Aerospace Wind-Tunnel Palette)
SCHLIEREN_SCALE = [
    [0.00, "#02050c"],
    [0.20, "#062b52"],
    [0.42, "#00c8e6"],
    [0.54, "#eaf8ff"],
    [0.76, "#ff9e00"],
    [1.00, "#ff1e42"],
]

THERMAL_ERROR_SCALE = [
    [0.00, "#030508"],
    [0.22, "#151238"],
    [0.50, "#b81d4e"],
    [0.78, "#ffb000"],
    [1.00, "#fff5cc"],
]

SHOCK_GRAD_SCALE = [
    [0.00, "#030508"],
    [0.25, "#063b47"],
    [0.55, "#00e5ff"],
    [0.82, "#ffb000"],
    [1.00, "#ff3355"],
]


def plot_3d_manifold(
    field,
    grid,
    title,
    camera_preset="Isometric orbit",
    rotate=True,
    colorscale=None,
    z_title="u(x, t)",
    height=540,
):
    scale = colorscale or SCHLIEREN_SCALE
    surface = go.Surface(
        x=grid,
        y=t,
        z=field,
        colorscale=scale,
        colorbar={
            "title": z_title,
            "thickness": 11,
            "tickfont": {"color": "#88a0bd", "family": "IBM Plex Mono", "size": 10},
        },
        contours={
            "z": {"show": True, "usecolormap": True, "project_z": True, "highlightcolor": "#00e5ff"},
            "x": {"show": True, "color": "rgba(0, 229, 255, 0.14)", "width": 1},
            "y": {"show": True, "color": "rgba(0, 229, 255, 0.14)", "width": 1},
        },
        lighting={"ambient": 0.52, "diffuse": 0.85, "specular": 0.42, "roughness": 0.35},
        hovertemplate="x=%{x:.3f} rad<br>t=%{y:.3f} s<br>val=%{z:.5f}<extra></extra>",
    )
    fig = go.Figure(surface)
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(family="Chakra Petch, sans-serif", size=14, color="#e8f0fa"),
        ),
        height=height,
        margin=dict(l=0, r=0, t=46, b=0),
        paper_bgcolor="#050911",
        font=dict(color="#b7cae0", family="IBM Plex Mono"),
        scene=_chamber_scene("SPACE x [rad]", "TIME t [s]", z_title, _camera_eye(camera_preset)),
    )
    if rotate:
        angles = np.linspace(0, 2 * np.pi, 37)
        fig.frames = [
            go.Frame(
                name=str(i),
                layout=go.Layout(
                    scene_camera={"eye": {"x": 1.92 * np.cos(a), "y": 1.92 * np.sin(a), "z": 0.88}}
                ),
            )
            for i, a in enumerate(angles)
        ]
        fig.update_layout(
            updatemenus=[
                {
                    "type": "buttons",
                    "showactive": False,
                    "x": 0.01,
                    "y": 1.07,
                    "bgcolor": "#070c16",
                    "bordercolor": "#00e5ff",
                    "font": {"color": "#00e5ff", "size": 10, "family": "IBM Plex Mono"},
                    "buttons": [
                        {
                            "label": "▶ ORBIT",
                            "method": "animate",
                            "args": [
                                None,
                                {
                                    "frame": {"duration": 70, "redraw": False},
                                    "transition": {"duration": 50},
                                    "fromcurrent": True,
                                    "mode": "immediate",
                                },
                            ],
                        },
                        {
                            "label": "❚❚ HOLD",
                            "method": "animate",
                            "args": [
                                [None],
                                {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"},
                            ],
                        },
                    ],
                }
            ]
        )
    return fig


def plot_3d_waterfall(field, grid, title, height=540):
    fig = go.Figure()
    indices = np.linspace(0, len(t) - 1, min(10, len(t)), dtype=int)
    palette = [
        "#00e5ff",
        "#00f0d4",
        "#00ff9d",
        "#78ff6b",
        "#d4ff33",
        "#ffd000",
        "#ff9e00",
        "#ff6a00",
        "#ff3355",
        "#ff1e42",
    ]
    for c_idx, idx in enumerate(indices):
        ti = np.full_like(grid, t[idx])
        fig.add_trace(
            go.Scatter3d(
                x=grid,
                y=ti,
                z=field[idx],
                mode="lines",
                name=f"t={t[idx]:.2f}s",
                line=dict(color=palette[c_idx % len(palette)], width=4.5),
                hovertemplate="x=%{x:.3f}<br>t=%{y:.2f}s<br>u=%{z:.4f}<extra></extra>",
            )
        )
    fig.update_layout(
        title=dict(text=title, font=dict(family="Chakra Petch, sans-serif", size=14, color="#e8f0fa")),
        height=height,
        margin=dict(l=0, r=0, t=46, b=0),
        paper_bgcolor="#050911",
        font=dict(color="#b7cae0", family="IBM Plex Mono"),
        showlegend=False,
        scene=_chamber_scene("SPACE x [rad]", "TIME t [s]", "u(x, t)", {"x": 1.75, "y": -1.55, "z": 0.74}),
    )
    return fig


def plot_3d_spectral_cascade(field, grid, title, height=500):
    spectrum = np.abs(np.fft.rfft(field, axis=-1)) / len(grid)
    log_spec = np.log10(spectrum + 1e-6)
    k_modes = np.arange(spectrum.shape[1])
    max_k = min(len(k_modes), 24)
    fig = go.Figure(
        go.Surface(
            x=k_modes[:max_k],
            y=t,
            z=log_spec[:, :max_k],
            colorscale=SHOCK_GRAD_SCALE,
            colorbar={
                "title": "log10|Û|",
                "thickness": 11,
                "tickfont": {"color": "#88a0bd", "family": "IBM Plex Mono", "size": 10},
            },
            contours={"z": {"show": True, "usecolormap": True, "project_z": True}},
            hovertemplate="mode k=%{x}<br>t=%{y:.2f}s<br>log10(amp)=%{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(family="Chakra Petch, sans-serif", size=14, color="#e8f0fa")),
        height=height,
        margin=dict(l=0, r=0, t=46, b=0),
        paper_bgcolor="#050911",
        font=dict(color="#b7cae0", family="IBM Plex Mono"),
        scene=_chamber_scene("WAVENUMBER k", "TIME t [s]", "log10 |Û(k,t)|", {"x": 1.65, "y": -1.65, "z": 0.88}),
    )
    return fig


def plot_energy_conservation(truth, preds, grid):
    dx = float(grid[1] - grid[0])
    fig = go.Figure()
    series = [("NUMERICAL TRUTH", truth, "#00ff9d", 3.5)] + [
        (name.upper(), preds[name], col, 2.2)
        for name, col in (("cnn", "#ffb000"), ("fno", "#00e5ff"), ("pino", "#ff3355"))
    ]
    for label, arr, color, width in series:
        energy = 0.5 * np.sum(arr ** 2, axis=-1) * dx
        fig.add_trace(
            go.Scatter(
                x=t,
                y=energy,
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=width),
                marker=dict(size=4),
                hovertemplate=f"{label}<br>t=%{{x:.2f}}s<br>E(t)=%{{y:.5f}}<extra></extra>",
            )
        )
    fig.update_layout(
        title=dict(
            text="KINETIC ENERGY DISSIPATION // E(t) = ½ ∫ u(x,t)² dx",
            font=dict(family="Chakra Petch, sans-serif", size=14, color="#e8f0fa"),
        ),
        xaxis_title="TIME t [s]",
        yaxis_title="ENERGY E(t)",
        height=420,
        paper_bgcolor="#050911",
        plot_bgcolor="#04070d",
        font=dict(color="#b7cae0", family="IBM Plex Mono", size=11),
        xaxis=dict(gridcolor="#132033"),
        yaxis=dict(gridcolor="#132033"),
        hovermode="x unified",
    )
    return fig


def field_heatmap(field, grid, title, colorscale=None, midpoint=0):
    fig = go.Figure(
        go.Heatmap(
            x=grid,
            y=t,
            z=field,
            colorscale=colorscale or SCHLIEREN_SCALE,
            zmid=midpoint,
            colorbar_title="u",
            hovertemplate="x=%{x:.3f}<br>t=%{y:.3f}<br>val=%{z:.5f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(family="Chakra Petch, sans-serif", size=14, color="#e8f0fa")),
        xaxis_title="SPACE x [rad]",
        yaxis_title="TIME t [s]",
        height=440,
        paper_bgcolor="#050911",
        plot_bgcolor="#04070d",
        font=dict(color="#b7cae0", family="IBM Plex Mono", size=11),
    )
    return fig


def predict_all(u0, grid, viscosity):
    outputs = {}
    for name, (model, input_norm, target_norm) in models.items():
        initial = torch.tensor(input_norm.normalize(u0), dtype=torch.float32, device=device)[None]
        coordinates = torch.tensor(grid, dtype=torch.float32, device=device)[None]
        nu_tensor = torch.tensor([viscosity], dtype=torch.float32, device=device)
        with torch.no_grad():
            outputs[name] = target_norm.denormalize(model(initial, coordinates, nu_tensor)).cpu().numpy()[0]
    return outputs


# ---------------------------------------------------------------------------
# SIDEBAR: FLIGHT DECK & BOUNDARY PARAMETERS
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⌖ CONTROL PARAMETERS")
    st.caption("LIVE PDE SOLVER & NEURAL SURROGATE INPUTS")

    st.markdown("`[01] INITIAL WAVEFORM`")
    seed = st.number_input("Seed ID", 0, 100000, 7, help="Reproducible Fourier coefficients.")
    ic_kind = st.selectbox(
        "Initial field family",
        ["Random Fourier mixture", "Single harmonic wave", "Localized wave packet", "Dual-frequency wave"],
    )
    modes = st.slider("Fourier modes K", 1, 8, 5, help="Spectral complexity of starting wave.")
    amplitude = st.slider("Peak amplitude A", 0.10, 1.20, 0.60, 0.05, help="Initial velocity magnitude.")

    st.markdown("`[02] FLUID & DISCRETIZATION`")
    viscosity = st.slider("Viscosity ν", 0.005, 0.050, 0.010, 0.001, help="Kinematic viscosity (damping).")
    resolution = st.select_slider("Spatial grid Nₓ", options=[32, 64, 96, 128], value=64)

    st.markdown("`[03] 3D CHAMBER VIEWPORT`")
    spotlight = st.selectbox("Primary 3D channel", ["Numerical reference", "CNN", "FNO", "PINO"])
    camera_preset = st.selectbox("Camera preset", ["Isometric orbit", "Shockwave profile", "Spectral top-down"])
    auto_rotate = st.toggle("3D orbital sweep", value=True)

    dx_side = 2 * np.pi / resolution
    re_side = max(amplitude, 1e-6) * (2 * np.pi) / viscosity
    tau_diff = ((2 * np.pi) ** 2) / viscosity
    st.markdown("---")
    st.markdown(
        f"""
        <div class="sidebar-hud">
          <div><span class="pulse-dot"></span><b>NODE: NOMINAL</b></div>
          <div>COMPUTE : {str(device).upper()} · FP32</div>
          <div>DOMAIN  : [0, 2π) · Δx={dx_side:.4f}</div>
          <div>REYNOLDS: Re* = {re_side:.1f}</div>
          <div>DIFF τ  : {tau_diff:.0f} s</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# COMPUTE INITIAL CONDITION
# ---------------------------------------------------------------------------
x = np.linspace(0, 2 * np.pi, resolution, endpoint=False, dtype=np.float32)
signature = (int(seed), ic_kind, int(modes), float(amplitude), int(resolution))
if st.session_state.get("input_signature") != signature:
    st.session_state.u0 = make_initial_condition(ic_kind, x, modes, amplitude, seed)
    st.session_state.input_signature = signature
    for key in ("predictions", "truth", "prediction_signature", "quality_rows"):
        st.session_state.pop(key, None)
u0 = st.session_state.u0

# ---------------------------------------------------------------------------
# AEROSPACE HUD HEADER
# ---------------------------------------------------------------------------
st.markdown(
    f"""
<div class="hud-header">
  <div class="hud-top-row">
    <div class="hud-sys-id">SYS // PINO-FNO-01 · NONLINEAR FLUID DYNAMICS &amp; SPECTRAL OPERATOR LAB</div>
    <div>BOUNDARY: PERIODIC [0, 2π) &nbsp;|&nbsp; INTEGRATOR: SSP-RK2 &nbsp;|&nbsp; DEVICE: {str(device).upper()}</div>
  </div>
  <div class="hud-title">1D VISCOUS BURGERS // NEURAL OPERATOR TELEMETRY</div>
  <div class="hud-sub">
    Coupled computational fluid dynamics workbench comparing a classical shock-capturing PDE solver against
    <b>Fourier Neural Operators (FNO)</b> and <b>Physics-Informed Neural Operators (PINO)</b> in real time.
  </div>
  <div class="spec-bar">
    <div class="spec-cell spec-nominal">● SOLVER ONLINE</div>
    <div class="spec-cell"><span>PDE</span>∂u/∂t + u·∂u/∂x = ν·∂²u/∂x²</div>
    <div class="spec-cell"><span>FLUX</span>RUSANOV + CENTERED DIFFUSION</div>
    <div class="spec-cell"><span>OPERATOR</span>rFFT → COMPLEX WEIGHTS → irFFT</div>
    <div class="spec-cell"><span>CONSTRAINT</span>DIFFERENTIABLE PDE RESIDUAL</div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

lab_tab, learn_tab = st.tabs(
    ["[01] 3D TELEMETRY & SIMULATION CHAMBER", "[02] PHYSICS SPECIFICATION & ARCHITECTURE"]
)

# ===========================================================================
# TAB 1: 3D TELEMETRY & SIMULATION CHAMBER
# ===========================================================================
with lab_tab:
    preview = solve_burgers(u0, viscosity, x, t)
    speed = max(float(np.max(np.abs(u0))), 1e-8)
    dx = 2 * np.pi / resolution
    re_proxy = speed * (2 * np.pi) / viscosity
    regime_label = (
        "SHOCK-DOMINATED" if re_proxy > 350 else ("TRANSITIONAL" if re_proxy > 150 else "DIFFUSION-DAMPED")
    )
    peak_grad = float(np.max(np.abs(np.gradient(preview, dx, axis=-1))))

    st.markdown('<div class="section-tag">▸ LIVE FLUID REGIME TELEMETRY</div>', unsafe_allow_html=True)
    stat_cols = st.columns(5)
    stat_cols[0].metric("GRID MATRIX", f"{resolution} × {len(t)}", f"Δx = {dx:.4f} rad", delta_color="off")
    stat_cols[1].metric("VISCOSITY ν", f"{viscosity:.3f}", "kinematic damping", delta_color="off")
    stat_cols[2].metric("REYNOLDS Re*", f"{re_proxy:.1f}", regime_label, delta_color="off")
    stat_cols[3].metric("MAX SHOCK |uₓ|", f"{peak_grad:.2f}", "steepest gradient", delta_color="off")
    stat_cols[4].metric("SPECTRAL MODES", f"K = {modes}", f"peak |u₀| = {speed:.2f}", delta_color="off")

    if viscosity != 0.01 or resolution != 64 or ic_kind != "Random Fourier mixture":
        st.info(
            "EXTRAPOLATION REGIME ACTIVE: Parameters differ from the primary training envelope "
            "(ν=0.010, Nₓ=64, Random Fourier mixture). Numerical solver remains exact; neural models are evaluated out-of-distribution."
        )

    selected_field, selected_title = preview, "CH-01 // 3D SPACE-TIME MANIFOLD [NUMERICAL REFERENCE]"
    if "predictions" in st.session_state and spotlight != "Numerical reference":
        selected_field = st.session_state.predictions[spotlight.lower()]
        selected_title = f"CH-01 // 3D SPACE-TIME MANIFOLD [{spotlight.upper()} SURROGATE]"

    col_3d, col_water = st.columns([1.45, 1.0])
    with col_3d:
        st.plotly_chart(
            plot_3d_manifold(selected_field, x, selected_title, camera_preset, auto_rotate),
            width="stretch",
            config={"displaylogo": False, "scrollZoom": True},
        )
        st.markdown(
            '<div class="lab-note"><b>// LAB NOTE — 3D MANIFOLD:</b> Space <i>x</i> runs left-to-right, time <i>t</i> '
            "advances into the chamber, and height/color is fluid velocity <i>u(x,t)</i>. Faster wave crests overtake "
            "slower troughs to form sharp <b>shock ridges</b> (amber/crimson) before viscosity damps them.</div>",
            unsafe_allow_html=True,
        )
    with col_water:
        st.plotly_chart(
            plot_3d_waterfall(selected_field, x, "CH-02 // 3D SHOCKWAVE WATERFALL [10 TIME SLICES]"),
            width="stretch",
            config={"displaylogo": False, "scrollZoom": True},
        )
        st.markdown(
            '<div class="lab-note"><b>// LAB NOTE — TIME SLICES:</b> Ten discrete snapshots from <i>t = 0.00 s</i> '
            "(cyan) to <i>t = 1.00 s</i> (crimson), isolating wave steepening and viscous energy decay.</div>",
            unsafe_allow_html=True,
        )

    telemetry_bus(
        [
            f"DISCRETIZATION  Nₓ={resolution} // Δx={dx:.6f} rad // periodic BC u(0,t)=u(2π,t)",
            f"INITIAL STATE   family={ic_kind} // K={modes} // amplitude A={amplitude:.2f}",
            f"FLOW REGIME     ν={viscosity:.3f} // Re*={re_proxy:.2f} ({regime_label}) // max|∂u/∂x|={peak_grad:.3f}",
            "SOLVER KERNEL   Rusanov shock-capturing flux + centered diffusion + SSP-RK2",
            "NEURAL KERNEL   rFFT → spectral complex weights → irFFT + Burgers PDE residual audit",
            "BUS STATUS      READY FOR SYNCHRONIZED NUMERICAL + NEURAL EXECUTION",
        ]
    )

    if not checkpoint_ready:
        st.warning("Checkpoints missing. Run `py -3.13 scripts/train_all.py --mode quick` to train.")
    else:
        run = st.button("▸ EXECUTE COUPLED SOLVER + NEURAL OPERATOR PIPELINE", type="primary", width="stretch")
        pred_signature = signature + (float(viscosity),)
        if run:
            with st.status("EXECUTING COUPLED SOLVER + NEURAL OPERATOR PIPELINE…", expanded=True) as status:
                st.write("STEP 1/4 · Integrating 1D Viscous Burgers PDE via SSP-RK2 numerical solver…")
                st.session_state.truth = solve_burgers(u0, viscosity, x, t)
                st.write("STEP 2/4 · Evaluating CNN local-stencil baseline…")
                st.write("STEP 3/4 · Executing FNO & PINO Fourier spectral forward passes…")
                st.session_state.predictions = predict_all(u0, x, viscosity)
                st.write("STEP 4/4 · Computing finite-difference derivatives for PDE residual audit…")
                st.session_state.prediction_signature = pred_signature
                status.update(label="PIPELINE EXECUTION COMPLETE — TELEMETRY UPDATED", state="complete", expanded=False)

        if "predictions" in st.session_state and st.session_state.get("prediction_signature") == pred_signature:
            truth = st.session_state.truth
            preds = st.session_state.predictions
            true_t = torch.tensor(truth)[None]
            init_t = torch.tensor(u0)[None]
            dt = float(t[1] - t[0])
            rows = []
            for name, data in preds.items():
                values = sample_metrics(torch.tensor(data)[None], true_t, init_t, torch.tensor([viscosity]), dx, dt)
                rows.append(
                    {
                        "Model": name.upper(),
                        "Relative L2": float(values["relative_l2"][0]),
                        "PDE residual": float(values["pde_residual"][0]),
                        "IC error": float(values["ic_error"][0]),
                    }
                )
            st.session_state.quality_rows = rows
            best_fit = min(rows, key=lambda r: r["Relative L2"])
            best_physics = min(rows, key=lambda r: r["PDE residual"])
            fno_r = next(r["PDE residual"] for r in rows if r["Model"] == "FNO")
            pino_r = next(r["PDE residual"] for r in rows if r["Model"] == "PINO")
            change = 100 * (fno_r - pino_r) / max(fno_r, 1e-12)

            st.markdown('<div class="section-tag">▸ VERIFICATION &amp; PHYSICS RESIDUAL AUDIT</div>', unsafe_allow_html=True)
            res_cols = st.columns(3)
            res_cols[0].metric("BEST TRAJECTORY FIT", best_fit["Model"], f"Rel L2 = {best_fit['Relative L2']:.4f}", delta_color="off")
            res_cols[1].metric("LOWEST PDE RESIDUAL", best_physics["Model"], f"R = {best_physics['PDE residual']:.3e}", delta_color="off")
            res_cols[2].metric(
                "PINO vs FNO RESIDUAL",
                f"{abs(change):.1f}%",
                "lower PDE violation" if change >= 0 else "higher residual",
                delta_color="normal" if change >= 0 else "inverse",
            )

            # Live Cross-Section & Virtual Probe
            st.markdown('<div class="section-tag">▸ LIVE CROSS-SECTION &amp; VIRTUAL SENSOR PROBE</div>', unsafe_allow_html=True)
            sc_left, sc_right = st.columns([1.3, 1])
            with sc_left:
                time_value = st.slider("Timestamp t", 0.0, 1.0, 0.50, 0.05, format="t = %.2f s", key="trajectory_time")
            with sc_right:
                probe_value = st.slider("Sensor coordinate x", 0.0, float(2 * np.pi), float(np.pi), float(dx), format="x = %.3f rad", key="sensor_position")

            frame = int(np.argmin(np.abs(t - time_value)))
            probe = int(np.argmin(np.abs(x - probe_value)))

            line = go.Figure()
            line.add_trace(
                go.Scatter(
                    x=x,
                    y=truth[frame],
                    name="NUMERICAL TRUTH",
                    line={"color": "#00ff9d", "width": 3.5},
                    hovertemplate="x=%{x:.3f}<br>truth=%{y:.6f}<extra></extra>",
                )
            )
            colors = {"cnn": "#ffb000", "fno": "#00e5ff", "pino": "#ff3355"}
            for name, data in preds.items():
                line.add_trace(
                    go.Scatter(
                        x=x,
                        y=data[frame],
                        name=name.upper(),
                        line={"color": colors[name], "width": 2.2},
                        hovertemplate=f"x=%{{x:.3f}}<br>{name.upper()}=%{{y:.6f}}<extra></extra>",
                    )
                )
            line.add_vline(x=float(x[probe]), line_dash="dot", line_color="#ff3355", annotation_text="PROBE")
            line.update_layout(
                title=dict(
                    text=f"CROSS-SECTION TELEMETRY // t = {t[frame]:.2f} s",
                    font=dict(family="Chakra Petch, sans-serif", size=14, color="#e8f0fa"),
                ),
                xaxis_title="SPACE x [rad]",
                yaxis_title="VELOCITY u(x, t)",
                height=410,
                hovermode="x unified",
                paper_bgcolor="#050911",
                plot_bgcolor="#04070d",
                font=dict(color="#b7cae0", family="IBM Plex Mono", size=11),
                xaxis=dict(gridcolor="#132033"),
                yaxis=dict(gridcolor="#132033"),
            )
            st.plotly_chart(line, width="stretch", config={"displaylogo": False})

            sensor_cols = st.columns(4)
            sensor_cols[0].metric("TRUTH PROBE", f"{truth[frame, probe]:+.5f}", f"x={x[probe]:.2f}, t={t[frame]:.2f}", delta_color="off")
            sensor_cols[1].metric("CNN PROBE", f"{preds['cnn'][frame, probe]:+.5f}", f"Δ = {abs(preds['cnn'][frame, probe] - truth[frame, probe]):.2e}", delta_color="off")
            sensor_cols[2].metric("FNO PROBE", f"{preds['fno'][frame, probe]:+.5f}", f"Δ = {abs(preds['fno'][frame, probe] - truth[frame, probe]):.2e}", delta_color="off")
            sensor_cols[3].metric("PINO PROBE", f"{preds['pino'][frame, probe]:+.5f}", f"Δ = {abs(preds['pino'][frame, probe] - truth[frame, probe]):.2e}", delta_color="off")

            # 3D Multi-Channel Diagnostics
            st.markdown('<div class="section-tag">▸ 3D INSTRUMENTATION &amp; SPECTRAL DIAGNOSTICS</div>', unsafe_allow_html=True)
            diag_tabs = st.tabs(
                [
                    "3D ERROR TOPOLOGY",
                    "3D SHOCK GRADIENT |∂u/∂x|",
                    "3D SPECTRAL CASCADE (rFFT)",
                    "ENERGY CONSERVATION",
                    "3D DUAL VIEWPORT",
                    "2D SCHLIEREN MAPS",
                ]
            )

            with diag_tabs[0]:
                err_model = st.radio("Error channel", ["CNN", "FNO", "PINO"], horizontal=True)
                err_field = np.abs(preds[err_model.lower()] - truth)
                st.plotly_chart(
                    plot_3d_manifold(
                        err_field,
                        x,
                        f"3D ERROR TOPOLOGY // |{err_model} − TRUTH|",
                        camera_preset,
                        False,
                        THERMAL_ERROR_SCALE,
                        "abs error |Δu|",
                        height=500,
                    ),
                    width="stretch",
                    config={"displaylogo": False, "scrollZoom": True},
                )
                st.markdown(
                    '<div class="lab-note"><b>// LAB NOTE — ERROR TOPOLOGY:</b> A flat black floor indicates zero error. '
                    "Glowing ridges appear where velocity changes rapidly along shock fronts. CNN exhibits the largest error spikes "
                    "due to its local receptive field, while FNO/PINO track global wave propagation.</div>",
                    unsafe_allow_html=True,
                )

            with diag_tabs[1]:
                grad_choice = st.radio("Gradient channel", ["Numerical Truth", "CNN", "FNO", "PINO"], horizontal=True)
                grad_src = truth if grad_choice == "Numerical Truth" else preds[grad_choice.lower()]
                grad_field = np.abs(np.gradient(grad_src, dx, axis=-1))
                st.plotly_chart(
                    plot_3d_manifold(
                        grad_field,
                        x,
                        f"3D SHOCK-GRADIENT TENSOR // |∂u/∂x| [{grad_choice.upper()}]",
                        camera_preset,
                        False,
                        SHOCK_GRAD_SCALE,
                        "|∂u/∂x|",
                        height=500,
                    ),
                    width="stretch",
                    config={"displaylogo": False, "scrollZoom": True},
                )
                st.markdown(
                    '<div class="lab-note"><b>// LAB NOTE — SHOCK DETECTION:</b> Measures spatial steepness <i>|∂u/∂x|</i> '
                    "across the entire space-time domain. Razor-sharp glowing peaks pinpoint the exact coordinates where "
                    "nonlinear advection compresses the wave into a shockwave.</div>",
                    unsafe_allow_html=True,
                )

            with diag_tabs[2]:
                spec_choice = st.radio("FFT channel", ["Numerical Truth", "CNN", "FNO", "PINO"], horizontal=True)
                spec_data = truth if spec_choice == "Numerical Truth" else preds[spec_choice.lower()]
                st.plotly_chart(
                    plot_3d_spectral_cascade(spec_data, x, f"3D SPECTRAL ENERGY CASCADE (rFFT) // {spec_choice.upper()}"),
                    width="stretch",
                    config={"displaylogo": False, "scrollZoom": True},
                )
                st.markdown(
                    '<div class="lab-note"><b>// LAB NOTE — FREQUENCY CASCADE:</b> Computed via Fast Fourier Transform (rFFT). '
                    "As a shockwave sharpens over time, kinetic energy transfers from low wavenumbers (<i>k=1..5</i>) into "
                    "high-frequency modes—demonstrating why Fourier-space neural operators excel on nonlinear PDEs.</div>",
                    unsafe_allow_html=True,
                )

            with diag_tabs[3]:
                st.plotly_chart(plot_energy_conservation(truth, preds, x), width="stretch", config={"displaylogo": False})
                st.markdown(
                    '<div class="lab-note"><b>// LAB NOTE — CONSERVATION LAW:</b> In an unforced viscous fluid, total '
                    "kinetic energy <i>E(t) = ½ ∫ u² dx</i> must decay monotonically due to viscosity ν. Deviations from the "
                    "emerald Truth curve reveal non-physical energy injection or over-damping.</div>",
                    unsafe_allow_html=True,
                )

            with diag_tabs[4]:
                dual_choice = st.selectbox("Compare Numerical Reference against:", ["PINO", "FNO", "CNN"])
                d1, d2 = st.columns(2)
                with d1:
                    st.plotly_chart(
                        plot_3d_manifold(truth, x, "NUMERICAL REFERENCE [GROUND TRUTH]", camera_preset, False, height=480),
                        width="stretch",
                        config={"displaylogo": False, "scrollZoom": True},
                    )
                with d2:
                    st.plotly_chart(
                        plot_3d_manifold(
                            preds[dual_choice.lower()],
                            x,
                            f"{dual_choice} NEURAL OPERATOR",
                            camera_preset,
                            False,
                            height=480,
                        ),
                        width="stretch",
                        config={"displaylogo": False, "scrollZoom": True},
                    )

            with diag_tabs[5]:
                hm_choice = st.radio("Schlieren channel", ["Numerical Reference", "CNN", "FNO", "PINO", "Absolute Error"], horizontal=True)
                if hm_choice == "Absolute Error":
                    hm_err_m = st.radio("Error model", ["CNN", "FNO", "PINO"], horizontal=True, key="hm_err")
                    hm_data = np.abs(preds[hm_err_m.lower()] - truth)
                    st.plotly_chart(field_heatmap(hm_data, x, f"{hm_err_m} ABSOLUTE ERROR MAP", THERMAL_ERROR_SCALE, None), width="stretch")
                else:
                    hm_data = truth if hm_choice == "Numerical Reference" else preds[hm_choice.lower()]
                    st.plotly_chart(field_heatmap(hm_data, x, f"{hm_choice.upper()} SPACE-TIME FIELD"), width="stretch")

            st.markdown('<div class="section-tag">▸ QUANTITATIVE ACCURACY &amp; RESIDUAL LOG</div>', unsafe_allow_html=True)
            st.dataframe(
                pd.DataFrame(rows).style.format(
                    {"Relative L2": "{:.5f}", "PDE residual": "{:.5e}", "IC error": "{:.5e}"}
                ),
                width="stretch",
                hide_index=True,
            )

            # Performance Benchmark
            st.markdown('<div class="section-tag">▸ SOLVER VS NEURAL OPERATOR SPEEDUP BENCHMARK</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="lab-note"><b>// LAB NOTE — COMPUTE SPEEDUP:</b> Classical numerical solvers must obey the '
                "CFL stability limit and step sequentially through time. Neural operators evaluate an entire batch of "
                "trajectories in a single parallel tensor pass.</div>",
                unsafe_allow_html=True,
            )
            workload = st.radio("Benchmark workload", ["Single case", "Batch of 32 cases"], horizontal=True)
            if st.button("RUN WALL-CLOCK SPEEDUP BENCHMARK", width="stretch"):
                count = 1 if workload == "Single case" else 32
                batch = np.stack(
                    [
                        u0 if i == 0 else make_initial_condition("Random Fourier mixture", x, modes, amplitude, int(seed) + i)
                        for i in range(count)
                    ]
                )
                numerical = benchmark_solver(
                    lambda: [solve_burgers(v, viscosity, x, t) for v in batch],
                    1,
                    cfg["evaluation"]["benchmark_runs"],
                )
                timing = {"numerical_solver": numerical}
                for name, (model, input_norm, _) in models.items():
                    inp = torch.tensor(input_norm.normalize(batch), dtype=torch.float32, device=device)
                    coords = torch.tensor(x, device=device)[None].expand(count, -1)
                    nus = torch.full((count,), viscosity, device=device)
                    timing[name] = benchmark_model(
                        model,
                        (inp, coords, nus),
                        device,
                        cfg["evaluation"]["warmup_runs"],
                        cfg["evaluation"]["benchmark_runs"],
                    )
                    timing[name]["speedup_vs_numerical"] = numerical["mean_time"] / timing[name]["mean_time"]
                st.session_state.timing = timing
                st.session_state.timing_count = count

            if "timing" in st.session_state:
                timing = st.session_state.timing
                labels = ["NUMERICAL SOLVER", "CNN", "FNO", "PINO"]
                keys = ["numerical_solver", "cnn", "fno", "pino"]
                values = [timing[k]["mean_time"] for k in keys]
                bar = go.Figure(
                    go.Bar(
                        x=labels,
                        y=values,
                        marker_color=["#475569", "#ffb000", "#00e5ff", "#00ff9d"],
                        text=[f"{v:.5f}s" for v in values],
                        textposition="outside",
                    )
                )
                bar.update_layout(
                    title=dict(
                        text="MEASURED WALL-CLOCK EXECUTION TIME (LOWER IS FASTER)",
                        font=dict(family="Chakra Petch, sans-serif", size=14, color="#e8f0fa"),
                    ),
                    yaxis_title="SECONDS",
                    height=390,
                    paper_bgcolor="#050911",
                    plot_bgcolor="#04070d",
                    font=dict(color="#b7cae0", family="IBM Plex Mono", size=11),
                    yaxis=dict(gridcolor="#132033"),
                )
                st.plotly_chart(bar, width="stretch")
                timing_rows = [
                    {
                        "Method": label,
                        "Mean time": timing[key]["mean_time"],
                        "Std": timing[key]["std_time"],
                        "Speedup": 1.0 if key == "numerical_solver" else timing[key]["speedup_vs_numerical"],
                    }
                    for key, label in zip(keys, labels)
                ]
                st.dataframe(
                    pd.DataFrame(timing_rows).style.format(
                        {"Mean time": "{:.6f} s", "Std": "{:.6f} s", "Speedup": "{:.2f}×"}
                    ),
                    width="stretch",
                    hide_index=True,
                )
                records = [
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "device": "cpu" if k == "numerical_solver" else str(device),
                        "model": k,
                        "resolution": resolution,
                        "viscosity": viscosity,
                        **timing[k],
                        "batch_size": st.session_state.timing_count,
                    }
                    for k in keys
                ]
                pd.DataFrame(records).to_csv(ROOT / "outputs/metrics/timing_comparison.csv", index=False)
                (ROOT / "outputs/metrics/timing_comparison.json").write_text(
                    json.dumps(records, indent=2), encoding="utf-8"
                )


# ===========================================================================
# TAB 2: PHYSICS SPECIFICATION & ARCHITECTURE
# ===========================================================================
with learn_tab:
    st.markdown('<div class="section-tag">▸ SYSTEM ARCHITECTURE &amp; METHODOLOGY</div>', unsafe_allow_html=True)
    st.markdown(
        "Classical CFD solvers integrate Partial Differential Equations step-by-step. This workbench trains "
        "**Fourier Neural Operators (FNO)** to map an initial velocity field directly to its full space-time solution, "
        "and augments training with a **differentiable PDE residual constraint (PINO)** so outputs obey fluid mechanics."
    )

    c1, c2, c3 = st.columns(3)
    cards = [
        (
            "STAGE 01 // NUMERICAL TRUTH",
            "Finite-Volume Integrator",
            "Solves the 1D Viscous Burgers PDE using Rusanov shock-capturing flux, centered viscous diffusion, and SSP-RK2 time-stepping to generate ground-truth trajectories.",
        ),
        (
            "STAGE 02 // SPECTRAL OPERATOR",
            "Fourier Neural Operator",
            "Projects spatial fields into Fourier space (rFFT), applies learned complex-valued weights to retained frequency modes, and reconstructs the entire trajectory via irFFT in one pass.",
        ),
        (
            "STAGE 03 // PHYSICS CONSTRAINT",
            "Physics-Informed (PINO)",
            "Differentiates the network's predicted 3D manifold (uₜ, uₓ, uₓₓ) and substitutes it back into the Burgers PDE—penalizing any violation of fluid physics during training.",
        ),
    ]
    for col, (tag, title, body) in zip((c1, c2, c3), cards):
        with col:
            st.markdown(
                f'<div class="lab-card"><div class="section-tag" style="margin:0">{tag}</div><h3>{title}</h3><p>{body}</p></div>',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="section-tag">▸ GOVERNING EQUATION — 1D VISCOUS BURGERS PDE</div>', unsafe_allow_html=True)
    eq_col, plain_col = st.columns([1.15, 1])
    with eq_col:
        st.latex(
            r"\underbrace{\frac{\partial u}{\partial t}}_{\text{Unsteady Rate}} + \underbrace{u \frac{\partial u}{\partial x}}_{\text{Nonlinear Advection (Shock)}} = \underbrace{\nu \frac{\partial^2 u}{\partial x^2}}_{\text{Viscous Diffusion}}"
        )
        st.markdown(
            '<div class="formula-box">'
            "PDE RESIDUAL :  R(x,t) = ∂u/∂t + u·∂u/∂x − ν·∂²u/∂x²<br>"
            "PHYSICS LOSS :  L_phys = mean( R(x,t)² )<br>"
            "OBJECTIVE    :  L_total = λ_data·L_data + λ_ic·L_ic + λ_phys·L_phys"
            "</div>",
            unsafe_allow_html=True,
        )
    with plain_col:
        st.markdown(
            '<div class="lab-note">'
            "<b>// AEROSPACE SIGNIFICANCE:</b><br>"
            "Burgers' equation is the 1D prototype of the <b>Navier–Stokes equations</b>. "
            "It captures the exact competition between <b>nonlinear steepening</b> (faster fluid overtaking slower fluid to form a shockwave) "
            "and <b>viscous dissipation</b> (friction smoothing the shock front).<br><br>"
            "<b>// VERIFICATION:</b> When <i>R(x,t) → 0</i>, the neural surrogate satisfies the physical conservation law."
            "</div>",
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-tag">▸ MODEL ARCHITECTURE COMPARISON</div>', unsafe_allow_html=True)
    arch_cols = st.columns(3)
    archs = [
        (
            "BASELINE // CNN",
            "Local Stencil Convolutions",
            "Operates strictly on local 3×3 neighborhoods. Struggles when high-speed shockwaves propagate across the full periodic domain.",
        ),
        (
            "SPECTRAL // FNO",
            "Global Frequency Mixing",
            "Performs convolution in Fourier space via rFFT, granting an instant global receptive field and natural resolution invariance.",
        ),
        (
            "HYBRID // PINO",
            "Spectral + PDE Residual",
            "Retains FNO's global spectral capacity while enforcing the Burgers PDE residual directly in the loss function.",
        ),
    ]
    for col, (tag, title, body) in zip(arch_cols, archs):
        with col:
            st.markdown(
                f'<div class="lab-card"><div class="section-tag" style="margin:0">{tag}</div><h3>{title}</h3><p>{body}</p></div>',
                unsafe_allow_html=True,
            )

    with st.expander("TECHNICAL GLOSSARY // QUICK REFERENCE", expanded=True):
        v1, v2 = st.columns(2)
        with v1:
            st.markdown(
                """
- **Partial Differential Equation (PDE):** Mathematical law governing how a physical field evolves in space and time.
- **Operator Learning:** Learning a map between *functions* (initial profile → full space-time manifold), not just scalar values.
- **Reynolds Proxy ($Re^* = UL/\\nu$):** Ratio of inertial forces to viscous friction. Higher $Re^*$ produces sharper shockwaves.
"""
            )
        with v2:
            st.markdown(
                """
- **Spectral Convolution (rFFT):** Transforming waves into spatial frequencies so the network learns global mode interactions.
- **PDE Residual ($R$):** Quantitative measure of how much an AI prediction violates the governing equation.
- **CFL Condition:** Numerical stability speed limit that forces classical solvers to take tiny time steps.
"""
            )

st.markdown(
    '<div class="footer">SYS//PINO-FNO-01 · NONLINEAR FLUID DYNAMICS &amp; SPECTRAL TELEMETRY CONSOLE · REAL PDE SOLVER + PYTORCH SURROGATES</div>',
    unsafe_allow_html=True,
)

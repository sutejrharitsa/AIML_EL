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
    page_title="PINO-FNO // Nonlinear Dynamics & Spectral Telemetry",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Space+Grotesk:wght@400;500;600;700&family=Inter:wght@400;500;600;700&display=swap');

:root {
  --bg: #060a12;
  --panel: #0c1322;
  --panel-2: #10192d;
  --border: #1d2b44;
  --border-hi: #2d436b;
  --ink: #e8eef8;
  --muted: #8fa3bf;
  --cyan: #22d3ee;
  --violet: #8b5cf6;
  --emerald: #10b981;
  --amber: #f59e0b;
  --rose: #f43f5e;
}

.stApp {
  background: radial-gradient(circle at 18% 0%, rgba(34, 211, 238, 0.08), transparent 36%),
              radial-gradient(circle at 86% 6%, rgba(139, 92, 246, 0.09), transparent 34%),
              var(--bg);
  color: var(--ink);
}

.stApp:before {
  content: "";
  position: fixed;
  inset: 0;
  pointer-events: none;
  opacity: 0.22;
  background-image:
    linear-gradient(rgba(56, 82, 125, 0.28) 1px, transparent 1px),
    linear-gradient(90deg, rgba(56, 82, 125, 0.28) 1px, transparent 1px);
  background-size: 42px 42px;
  mask-image: linear-gradient(to bottom, #000 15%, transparent 90%);
}

.main .block-container {
  max-width: 1520px;
  padding-top: 1.1rem;
  padding-bottom: 3.5rem;
}

h1, h2, h3, h4 {
  font-family: 'Space Grotesk', 'Inter', sans-serif;
  letter-spacing: -0.025em;
  color: var(--ink);
}

p, li, label, .stMarkdown {
  font-family: 'Inter', sans-serif;
}

[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #090f1d 0%, #070b14 100%);
  border-right: 1px solid var(--border);
}

[data-testid="stMetric"] {
  background: linear-gradient(160deg, rgba(16, 25, 45, 0.92), rgba(10, 16, 30, 0.95));
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 15px 16px;
  box-shadow: 0 10px 26px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.04);
}

[data-testid="stMetricLabel"] {
  font-family: 'IBM Plex Mono', monospace !important;
  font-size: 11px !important;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--muted) !important;
}

[data-testid="stMetricValue"] {
  font-family: 'Space Grotesk', sans-serif !important;
  color: var(--ink) !important;
}

[data-baseweb="tab-list"] {
  gap: 10px;
  background: var(--panel);
  border: 1px solid var(--border);
  padding: 6px;
  border-radius: 12px;
}

[data-baseweb="tab"] {
  height: 44px;
  border-radius: 8px;
  padding: 0 20px;
  font-family: 'IBM Plex Mono', monospace;
  font-weight: 600;
  font-size: 12px;
  letter-spacing: 0.04em;
  color: var(--muted);
}

[aria-selected="true"] {
  background: linear-gradient(135deg, rgba(34, 211, 238, 0.14), rgba(139, 92, 246, 0.14)) !important;
  border: 1px solid rgba(34, 211, 238, 0.35) !important;
  color: #ffffff !important;
}

.hero {
  position: relative;
  padding: 28px 34px;
  border: 1px solid var(--border-hi);
  border-radius: 18px;
  background:
    radial-gradient(circle at 88% 15%, rgba(34, 211, 238, 0.16), transparent 34%),
    radial-gradient(circle at 65% 100%, rgba(139, 92, 246, 0.15), transparent 32%),
    linear-gradient(145deg, rgba(14, 22, 40, 0.96), rgba(8, 13, 24, 0.98));
  box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.05);
  margin-bottom: 18px;
}

.hero h1 {
  font-size: clamp(1.85rem, 3.4vw, 3.1rem);
  line-height: 1.05;
  margin: 0.4rem 0 0.75rem;
  background: linear-gradient(90deg, #f8fafc 0%, #bae6fd 55%, #c4b5fd 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}

.hero p {
  max-width: 900px;
  color: #a9bbd4;
  font-size: 1.02rem;
  line-height: 1.62;
  margin-bottom: 0.4rem;
}

.eyebrow, .kicker {
  font: 600 11px 'IBM Plex Mono', monospace;
  letter-spacing: 0.16em;
  color: var(--cyan);
  text-transform: uppercase;
}

.kicker {
  color: #a78bfa;
  margin-top: 14px;
  margin-bottom: 4px;
}

.badge {
  display: inline-block;
  margin: 8px 7px 0 0;
  padding: 5px 11px;
  border: 1px solid var(--border-hi);
  border-radius: 999px;
  background: rgba(12, 19, 34, 0.85);
  font: 500 11px 'IBM Plex Mono', monospace;
  color: #cbd5e1;
}

.badge-live {
  border-color: rgba(16, 185, 129, 0.45);
  color: #6ee7b7;
}

.card {
  height: 100%;
  padding: 20px 22px;
  border: 1px solid var(--border);
  border-radius: 14px;
  background: linear-gradient(165deg, rgba(14, 22, 40, 0.92), rgba(9, 14, 26, 0.96));
  box-shadow: 0 10px 28px rgba(0, 0, 0, 0.28);
}

.card h3 {
  margin: 0.35rem 0 0.55rem;
  font-size: 1.08rem;
  color: #f1f5f9;
}

.card p {
  color: var(--muted);
  line-height: 1.58;
  font-size: 0.92rem;
  margin-bottom: 0;
}

.explain-box {
  padding: 13px 16px;
  border: 1px solid rgba(34, 211, 238, 0.25);
  border-left: 3px solid var(--cyan);
  border-radius: 8px 12px 12px 8px;
  background: rgba(12, 24, 42, 0.72);
  color: #cbd5e1;
  font-size: 0.91rem;
  line-height: 1.55;
  margin: 6px 0 12px;
}

.explain-box b {
  color: #f8fafc;
}

.formula {
  padding: 15px 18px;
  border-left: 3px solid var(--violet);
  border-radius: 8px 12px 12px 8px;
  background: rgba(20, 18, 44, 0.75);
  border-top: 1px solid rgba(139, 92, 246, 0.22);
  border-right: 1px solid rgba(139, 92, 246, 0.22);
  border-bottom: 1px solid rgba(139, 92, 246, 0.22);
  font: 500 13px/1.7 'IBM Plex Mono', monospace;
  color: #ddd6fe;
}

.notice {
  padding: 14px 18px;
  border: 1px solid rgba(16, 185, 129, 0.32);
  background: rgba(10, 32, 28, 0.55);
  border-radius: 12px;
  color: #a7f3d0;
  font-size: 0.92rem;
  line-height: 1.55;
}

.sidebar-telemetry {
  padding: 12px 14px;
  border: 1px solid var(--border-hi);
  border-radius: 11px;
  background: rgba(12, 19, 34, 0.9);
  font: 12px/1.65 'IBM Plex Mono', monospace;
  color: #cbd5e1;
}

.status-dot {
  display: inline-block;
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--emerald);
  box-shadow: 0 0 0 4px rgba(16, 185, 129, 0.2);
  margin-right: 8px;
}

.footer {
  margin-top: 2.5rem;
  padding-top: 1rem;
  border-top: 1px solid var(--border);
  font: 11px 'IBM Plex Mono', monospace;
  letter-spacing: 0.08em;
  color: #64748b;
}

div.stButton > button {
  border-radius: 10px;
  font-family: 'IBM Plex Mono', monospace;
  font-weight: 600;
  letter-spacing: 0.04em;
  border: 1px solid var(--border-hi);
  background: var(--panel-2);
  color: var(--ink);
}

div.stButton > button[kind="primary"] {
  background: linear-gradient(100deg, #0891b2, #6d28d9);
  border: 1px solid rgba(34, 211, 238, 0.45);
  color: #ffffff;
  box-shadow: 0 8px 24px rgba(34, 211, 238, 0.2);
}

div.stButton > button[kind="primary"]:hover {
  box-shadow: 0 10px 30px rgba(139, 92, 246, 0.35);
  border-color: var(--cyan);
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


def terminal(lines, height=205):
    rows = "".join(
        f'<div class="line" style="animation-delay:{i * 0.22:.2f}s"><span>›</span> {escape(line)}</div>'
        for i, line in enumerate(lines)
    )
    st.html(
        f"""
        <style>
        .shell {{
          min-height: {height - 25}px;
          border: 1px solid #1d2b44;
          border-radius: 13px;
          background: linear-gradient(155deg, #070c16, #0b1324);
          box-shadow: 0 14px 34px rgba(0, 0, 0, 0.45);
          color: #cbd5e1;
          padding: 12px 17px;
          font: 12.5px/1.68 'IBM Plex Mono', Consolas, monospace;
          overflow: hidden;
        }}
        .bar {{
          color: #64748b;
          border-bottom: 1px solid #1a2740;
          padding-bottom: 7px;
          margin-bottom: 8px;
          font-size: 11px;
          letter-spacing: 0.08em;
        }}
        .lights {{ color: #22d3ee; letter-spacing: 3px; }}
        .shell .line {{ opacity: 0; white-space: nowrap; animation: reveal 0.24s forwards; }}
        .shell .line span {{ color: #22d3ee; }}
        .shell .line:last-child {{ color: #6ee7b7; }}
        @keyframes reveal {{ to {{ opacity: 1; }} }}
        </style>
        <div class="shell">
          <div class="bar"><span class="lights">◆ ◆ ◆</span>&nbsp; PINO-FNO // SPECTRAL TELEMETRY BUS</div>
          {rows}
        </div>
        """
    )


def _camera_eye(preset):
    if preset == "Shockwave profile":
        return {"x": 0.05, "y": -2.25, "z": 0.45}
    if preset == "Spectral top-down":
        return {"x": 0.0, "y": -0.01, "z": 2.45}
    return {"x": 1.65, "y": -1.65, "z": 0.98}


def _dark_scene(x_title, y_title, z_title, eye):
    return dict(
        xaxis=dict(
            title=x_title,
            backgroundcolor="#080d18",
            gridcolor="#1b2942",
            showbackground=True,
            zerolinecolor="#2d436b",
            color="#94a3b8",
        ),
        yaxis=dict(
            title=y_title,
            backgroundcolor="#080d18",
            gridcolor="#1b2942",
            showbackground=True,
            zerolinecolor="#2d436b",
            color="#94a3b8",
        ),
        zaxis=dict(
            title=z_title,
            backgroundcolor="#0a101e",
            gridcolor="#1b2942",
            showbackground=True,
            zerolinecolor="#2d436b",
            color="#94a3b8",
        ),
        camera={"eye": eye},
        aspectratio={"x": 1.35, "y": 1.0, "z": 0.65},
    )


AERO_SCALE = [
    [0.00, "#050b18"],
    [0.22, "#0c3c68"],
    [0.45, "#06b6d4"],
    [0.55, "#e0f2fe"],
    [0.78, "#8b5cf6"],
    [1.00, "#f43f5e"],
]

ERROR_SCALE = [
    [0.00, "#070b14"],
    [0.25, "#1e1b4b"],
    [0.55, "#be185d"],
    [0.80, "#f59e0b"],
    [1.00, "#fef08a"],
]


def plot_3d_manifold(
    field,
    grid,
    title,
    camera_preset="Isometric orbit",
    rotate=True,
    colorscale=None,
    z_title="velocity u(x,t)",
    height=560,
):
    scale = colorscale or AERO_SCALE
    surface = go.Surface(
        x=grid,
        y=t,
        z=field,
        colorscale=scale,
        colorbar={"title": z_title, "thickness": 12, "tickfont": {"color": "#94a3b8"}},
        contours={
            "z": {"show": True, "usecolormap": True, "project_z": True, "highlightcolor": "#22d3ee"},
            "x": {"show": True, "color": "rgba(148, 163, 184, 0.12)", "width": 1},
            "y": {"show": True, "color": "rgba(148, 163, 184, 0.12)", "width": 1},
        },
        lighting={"ambient": 0.58, "diffuse": 0.82, "specular": 0.35, "roughness": 0.42},
        hovertemplate="x=%{x:.3f} rad<br>t=%{y:.3f} s<br>value=%{z:.5f}<extra></extra>",
    )
    fig = go.Figure(surface)
    fig.update_layout(
        title=dict(text=title, font=dict(family="Space Grotesk, sans-serif", size=16, color="#e2e8f0")),
        height=height,
        margin=dict(l=0, r=0, t=52, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cbd5e1"),
        scene=_dark_scene("space x [rad]", "time t [s]", z_title, _camera_eye(camera_preset)),
    )
    if rotate:
        angles = np.linspace(0, 2 * np.pi, 37)
        fig.frames = [
            go.Frame(
                name=str(i),
                layout=go.Layout(
                    scene_camera={"eye": {"x": 1.95 * np.cos(a), "y": 1.95 * np.sin(a), "z": 0.92}}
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
                    "bgcolor": "#0f172a",
                    "bordercolor": "#2d436b",
                    "font": {"color": "#e2e8f0", "size": 11, "family": "IBM Plex Mono"},
                    "buttons": [
                        {
                            "label": "▶ AUTO-ORBIT",
                            "method": "animate",
                            "args": [
                                None,
                                {
                                    "frame": {"duration": 75, "redraw": False},
                                    "transition": {"duration": 55},
                                    "fromcurrent": True,
                                    "mode": "immediate",
                                },
                            ],
                        },
                        {
                            "label": "❚❚ PAUSE",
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


def plot_3d_waterfall(field, grid, title, height=560):
    fig = go.Figure()
    indices = np.linspace(0, len(t) - 1, min(9, len(t)), dtype=int)
    palette = [
        "#22d3ee",
        "#38bdf8",
        "#60a5fa",
        "#818cf8",
        "#8b5cf6",
        "#a855f7",
        "#c084fc",
        "#e879f9",
        "#f43f5e",
    ]
    for c_idx, idx in enumerate(indices):
        ti = np.full_like(grid, t[idx])
        color = palette[c_idx % len(palette)]
        fig.add_trace(
            go.Scatter3d(
                x=grid,
                y=ti,
                z=field[idx],
                mode="lines",
                name=f"t = {t[idx]:.2f}s",
                line=dict(color=color, width=5),
                hovertemplate="x=%{x:.3f}<br>t=%{y:.2f}s<br>u=%{z:.4f}<extra></extra>",
            )
        )
    fig.update_layout(
        title=dict(text=title, font=dict(family="Space Grotesk, sans-serif", size=15, color="#e2e8f0")),
        height=height,
        margin=dict(l=0, r=0, t=52, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cbd5e1"),
        showlegend=False,
        scene=_dark_scene("space x [rad]", "time t [s]", "u(x, t)", {"x": 1.75, "y": -1.55, "z": 0.78}),
    )
    return fig


def plot_3d_spectral_cascade(field, grid, title, height=520):
    spectrum = np.abs(np.fft.rfft(field, axis=-1)) / len(grid)
    log_spec = np.log10(spectrum + 1e-6)
    k_modes = np.arange(spectrum.shape[1])
    max_k = min(len(k_modes), 24)
    fig = go.Figure(
        go.Surface(
            x=k_modes[:max_k],
            y=t,
            z=log_spec[:, :max_k],
            colorscale="Turbo",
            colorbar={"title": "log10 |Û(k,t)|", "thickness": 12, "tickfont": {"color": "#94a3b8"}},
            contours={"z": {"show": True, "usecolormap": True, "project_z": True}},
            hovertemplate="mode k=%{x}<br>t=%{y:.2f}s<br>log10(amp)=%{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(family="Space Grotesk, sans-serif", size=16, color="#e2e8f0")),
        height=height,
        margin=dict(l=0, r=0, t=50, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cbd5e1"),
        scene=_dark_scene("wavenumber k", "time t [s]", "log10 |Û(k,t)|", {"x": 1.65, "y": -1.65, "z": 0.9}),
    )
    return fig


def plot_energy_conservation(truth, preds, grid):
    dx = float(grid[1] - grid[0])
    fig = go.Figure()
    series = [("Numerical truth", truth, "#10b981", 3.5)] + [
        (name.upper(), preds[name], col, 2.2)
        for name, col in (("cnn", "#f59e0b"), ("fno", "#22d3ee"), ("pino", "#8b5cf6"))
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
        title="Total Kinetic Energy Decay E(t) = ½ ∫ u(x,t)² dx",
        xaxis_title="time t [s]",
        yaxis_title="kinetic energy E(t)",
        height=430,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#080d18",
        font=dict(color="#cbd5e1"),
        xaxis=dict(gridcolor="#1a263d"),
        yaxis=dict(gridcolor="#1a263d"),
        hovermode="x unified",
    )
    return fig


def field_heatmap(field, grid, title, colorscale="RdBu", midpoint=0):
    fig = go.Figure(
        go.Heatmap(
            x=grid,
            y=t,
            z=field,
            colorscale=colorscale,
            zmid=midpoint,
            colorbar_title="u",
            hovertemplate="x=%{x:.3f}<br>t=%{y:.3f}<br>value=%{z:.5f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="space x [rad]",
        yaxis_title="time t [s]",
        height=450,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#080d18",
        font=dict(color="#cbd5e1"),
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
# SIDEBAR: FLIGHT & PHYSICS CONTROLS
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ◈ Physics & Flight Controls")
    st.caption("Adjust fluid properties and initial wave geometry. Every slider updates the live PDE solver.")

    st.markdown("##### 01 · Initial Wave Field")
    seed = st.number_input("Random-state seed", 0, 100000, 7, help="Reproducible Fourier coefficients.")
    ic_kind = st.selectbox(
        "Wave family",
        ["Random Fourier mixture", "Single harmonic wave", "Localized wave packet", "Dual-frequency wave"],
    )
    modes = st.slider("Spectral complexity K", 1, 8, 5, help="Number of Fourier harmonic modes.")
    amplitude = st.slider("Wave amplitude A", 0.10, 1.20, 0.60, 0.05, help="Initial peak velocity scale.")

    st.markdown("##### 02 · Fluid & Grid Regime")
    viscosity = st.slider("Kinematic viscosity ν", 0.005, 0.050, 0.010, 0.001, help="Fluid friction / damping.")
    resolution = st.select_slider("Spatial grid Nₓ", options=[32, 64, 96, 128], value=64)

    st.markdown("##### 03 · 3D Viewport")
    spotlight = st.selectbox("3D spotlight field", ["Numerical reference", "CNN", "FNO", "PINO"])
    camera_preset = st.selectbox("Camera angle", ["Isometric orbit", "Shockwave profile", "Spectral top-down"])
    auto_rotate = st.toggle("Enable 3D auto-orbit", value=True)

    dx_side = 2 * np.pi / resolution
    re_side = max(amplitude, 1e-6) * (2 * np.pi) / viscosity
    tau_diff = ((2 * np.pi) ** 2) / viscosity
    st.markdown("---")
    st.markdown(
        f"""
        <div class="sidebar-telemetry">
          <div><span class="status-dot"></span><b>COMPUTE NODE ONLINE</b></div>
          <div>DEVICE: {str(device).upper()} · FP32</div>
          <div>DOMAIN: [0, 2π) · Δx={dx_side:.4f}</div>
          <div>REYNOLDS PROXY: {re_side:.1f}</div>
          <div>DIFFUSION TIME τ: {tau_diff:.0f} s</div>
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
# HERO HEADER
# ---------------------------------------------------------------------------
st.markdown(
    f"""
<div class="hero">
  <div class="eyebrow">Computational Fluid Dynamics // Physics-Informed Neural Operator Lab</div>
  <h1>PINO-FNO Nonlinear Dynamics Console</h1>
  <p>
    A real-time scientific simulation lab comparing a classical finite-volume PDE solver against
    <b>Fourier Neural Operators (FNO)</b> and <b>Physics-Informed Neural Operators (PINO)</b>
    on the 1D Viscous Burgers' Equation—the foundational prototype for shockwave and fluid turbulence dynamics.
  </p>
  <span class="badge badge-live">● SOLVER READY</span>
  <span class="badge">PDE: uₜ + u·uₓ = ν·uₓₓ</span>
  <span class="badge">SPECTRAL rFFT OPERATOR</span>
  <span class="badge">PINO RESIDUAL LOSS</span>
  <span class="badge">DEVICE: {str(device).upper()}</span>
</div>
""",
    unsafe_allow_html=True,
)

lab_tab, learn_tab = st.tabs(
    ["01 · 3D SIMULATION & TELEMETRY LAB", "02 · PHYSICS & AI BRIEFING (HOW IT WORKS)"]
)

# ===========================================================================
# TAB 1: 3D SIMULATION & TELEMETRY LAB
# ===========================================================================
with lab_tab:
    preview = solve_burgers(u0, viscosity, x, t)
    speed = max(float(np.max(np.abs(u0))), 1e-8)
    dx = 2 * np.pi / resolution
    re_proxy = speed * (2 * np.pi) / viscosity
    regime_label = (
        "Shock-dominated" if re_proxy > 350 else ("Balanced regime" if re_proxy > 150 else "Viscosity-smoothed")
    )

    st.markdown('<div class="kicker">Live Parameterized Telemetry</div>', unsafe_allow_html=True)
    stat_cols = st.columns(5)
    stat_cols[0].metric("Space-Time Grid", f"{resolution} × {len(t)}", f"Δx = {dx:.4f} rad", delta_color="off")
    stat_cols[1].metric("Viscosity ν", f"{viscosity:.3f}", "fluid damping", delta_color="off")
    stat_cols[2].metric("Peak Velocity |u₀|", f"{speed:.3f}", "initial energy scale", delta_color="off")
    stat_cols[3].metric("Reynolds Proxy Re*", f"{re_proxy:.1f}", regime_label, delta_color="off")
    stat_cols[4].metric("Spectral Modes K", str(modes), "rFFT basis", delta_color="off")

    if viscosity != 0.01 or resolution != 64 or ic_kind != "Random Fourier mixture":
        st.info(
            "Out-of-Distribution Extrapolation Mode: parameters differ from the primary training regime "
            "(ν = 0.010, Nₓ = 64, Random Fourier mixture). The numerical solver remains exact; neural models are tested on unseen physics."
        )

    selected_field, selected_title = preview, "3D SPACE-TIME MANIFOLD // Numerical PDE Reference"
    if "predictions" in st.session_state and spotlight != "Numerical reference":
        selected_field = st.session_state.predictions[spotlight.lower()]
        selected_title = f"3D SPACE-TIME MANIFOLD // {spotlight.upper()} Neural Operator"

    col_3d, col_water = st.columns([1.45, 1.0])
    with col_3d:
        st.plotly_chart(
            plot_3d_manifold(selected_field, x, selected_title, camera_preset, auto_rotate),
            width="stretch",
            config={"displaylogo": False, "scrollZoom": True},
        )
        st.markdown(
            '<div class="explain-box"><b>How to read this 3D surface:</b> Space <i>x</i> runs left-to-right, '
            "time <i>t</i> moves forward, and height is wave velocity <i>u(x,t)</i>. Notice how taller wave peaks "
            "travel faster than troughs, causing the wave front to steepen into a sharp <b>shock ridge</b>—just like "
            "a sonic boom before fluid viscosity smooths it out.</div>",
            unsafe_allow_html=True,
        )
    with col_water:
        st.plotly_chart(
            plot_3d_waterfall(selected_field, x, "3D SHOCKWAVE EVOLUTION // Time-Slice Ribbons"),
            width="stretch",
            config={"displaylogo": False, "scrollZoom": True},
        )
        st.markdown(
            '<div class="explain-box"><b>Time-slice waterfall:</b> Nine snapshots from <i>t = 0.0 s</i> (cyan) '
            "to <i>t = 1.0 s</i> (rose). This isolates how the smooth initial profile self-steepens and loses energy "
            "under viscous diffusion.</div>",
            unsafe_allow_html=True,
        )

    terminal(
        [
            f"[GRID] Nₓ={resolution} // Δx={dx:.6f} rad // periodic boundary u(0,t)=u(2π,t)",
            f"[INITIAL] family={ic_kind} // modes K={modes} // amplitude A={amplitude:.2f}",
            f"[FLUID REGIME] ν={viscosity:.3f} // Reynolds proxy Re*={re_proxy:.2f} ({regime_label})",
            "[NUMERICAL SOLVER] Rusanov shock-capturing flux + centered diffusion + SSP-RK2",
            "[NEURAL OPERATOR] rFFT → complex mode multiplication → irFFT + PDE residual check",
            "[STATUS] Ready for coupled numerical vs AI inference",
        ]
    )

    if not checkpoint_ready:
        st.warning("Model checkpoints not found. Train first with `py -3.13 scripts/train_all.py --mode quick`.")
    else:
        run = st.button("▸ EXECUTE COUPLED NUMERICAL + NEURAL OPERATOR PIPELINE", type="primary", width="stretch")
        pred_signature = signature + (float(viscosity),)
        if run:
            with st.status("Executing coupled numerical and neural pipeline…", expanded=True) as status:
                st.write("1/4 · Integrating 1D Viscous Burgers' PDE with SSP-RK2 numerical solver…")
                st.session_state.truth = solve_burgers(u0, viscosity, x, t)
                st.write("2/4 · Running CNN local-stencil baseline…")
                st.write("3/4 · Transforming initial field through FNO & PINO Fourier spectral layers…")
                st.session_state.predictions = predict_all(u0, x, viscosity)
                st.write("4/4 · Differentiating predicted fields to audit Burgers PDE residual…")
                st.session_state.prediction_signature = pred_signature
                status.update(label="Coupled simulation and neural inference complete", state="complete", expanded=False)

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

            st.markdown('<div class="kicker">Accuracy & Physics Consistency Audit</div>', unsafe_allow_html=True)
            res_cols = st.columns(3)
            res_cols[0].metric("Best Trajectory Fit", best_fit["Model"], f"Relative L2: {best_fit['Relative L2']:.4f}", delta_color="off")
            res_cols[1].metric("Highest Physics Consistency", best_physics["Model"], f"PDE Residual: {best_physics['PDE residual']:.3e}", delta_color="off")
            res_cols[2].metric(
                "PINO vs FNO Residual",
                f"{abs(change):.1f}%",
                "lower physics violation" if change >= 0 else "higher residual",
                delta_color="normal" if change >= 0 else "inverse",
            )

            # Live Time-Evolution Scanner
            st.markdown("### ⌖ Live Cross-Section & Virtual Sensor Probe")
            st.markdown(
                '<div class="explain-box"><b>What this does:</b> Scrub through simulation time <i>t</i> and move the '
                "red virtual sensor along the pipe <i>x</i>. Compare how closely CNN, FNO, and PINO track the true "
                "shockwave at any exact coordinate.</div>",
                unsafe_allow_html=True,
            )
            sc_left, sc_right = st.columns([1.3, 1])
            with sc_left:
                time_value = st.slider("Simulation time t", 0.0, 1.0, 0.50, 0.05, format="t = %.2f s", key="trajectory_time")
            with sc_right:
                probe_value = st.slider("Virtual sensor x", 0.0, float(2 * np.pi), float(np.pi), float(dx), format="x = %.3f rad", key="sensor_position")

            frame = int(np.argmin(np.abs(t - time_value)))
            probe = int(np.argmin(np.abs(x - probe_value)))

            line = go.Figure()
            line.add_trace(
                go.Scatter(
                    x=x,
                    y=truth[frame],
                    name="Numerical Truth",
                    line={"color": "#10b981", "width": 3.5},
                    hovertemplate="x=%{x:.3f}<br>truth=%{y:.6f}<extra></extra>",
                )
            )
            colors = {"cnn": "#f59e0b", "fno": "#22d3ee", "pino": "#8b5cf6"}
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
            line.add_vline(x=float(x[probe]), line_dash="dot", line_color="#f43f5e", annotation_text="sensor probe")
            line.update_layout(
                title=f"Wave Cross-Section at t = {t[frame]:.2f} s",
                xaxis_title="space x [rad]",
                yaxis_title="velocity u(x,t)",
                height=420,
                hovermode="x unified",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="#080d18",
                font=dict(color="#cbd5e1"),
                xaxis=dict(gridcolor="#1a263d"),
                yaxis=dict(gridcolor="#1a263d"),
            )
            st.plotly_chart(line, width="stretch", config={"displaylogo": False})

            sensor_cols = st.columns(4)
            sensor_cols[0].metric("Truth Sensor", f"{truth[frame, probe]:+.5f}", f"x={x[probe]:.2f}, t={t[frame]:.2f}", delta_color="off")
            sensor_cols[1].metric("CNN Sensor", f"{preds['cnn'][frame, probe]:+.5f}", f"err {abs(preds['cnn'][frame, probe] - truth[frame, probe]):.2e}", delta_color="off")
            sensor_cols[2].metric("FNO Sensor", f"{preds['fno'][frame, probe]:+.5f}", f"err {abs(preds['fno'][frame, probe] - truth[frame, probe]):.2e}", delta_color="off")
            sensor_cols[3].metric("PINO Sensor", f"{preds['pino'][frame, probe]:+.5f}", f"err {abs(preds['pino'][frame, probe] - truth[frame, probe]):.2e}", delta_color="off")

            # 3D & Spectral Multi-View Diagnostics
            st.markdown("### ◈ 3D Diagnostics, Spectral Cascade & Conservation")
            diag_tabs = st.tabs(
                [
                    "3D ERROR TOPOLOGY",
                    "3D SPECTRAL CASCADE (rFFT)",
                    "ENERGY CONSERVATION",
                    "3D DUAL VIEWPORT",
                    "2D HEATMAPS",
                ]
            )

            with diag_tabs[0]:
                err_model = st.radio("Select model for 3D error surface", ["CNN", "FNO", "PINO"], horizontal=True)
                err_field = np.abs(preds[err_model.lower()] - truth)
                st.plotly_chart(
                    plot_3d_manifold(
                        err_field,
                        x,
                        f"3D ERROR TOPOLOGY // |{err_model} − Truth|",
                        camera_preset,
                        False,
                        ERROR_SCALE,
                        "absolute error |Δu|",
                        height=520,
                    ),
                    width="stretch",
                    config={"displaylogo": False, "scrollZoom": True},
                )
                st.markdown(
                    '<div class="explain-box"><b>Why spikes appear:</b> A flat dark floor means zero error. '
                    "Notice how errors cluster along steep <b>shockwave fronts</b> where velocity changes rapidly. "
                    "CNN struggles most here because it only sees local neighbors, while FNO/PINO see global wavelengths.</div>",
                    unsafe_allow_html=True,
                )

            with diag_tabs[1]:
                spec_choice = st.radio("Select field for 3D Fourier spectrum", ["Numerical Truth", "CNN", "FNO", "PINO"], horizontal=True)
                spec_data = truth if spec_choice == "Numerical Truth" else preds[spec_choice.lower()]
                st.plotly_chart(
                    plot_3d_spectral_cascade(spec_data, x, f"3D SPECTRAL ENERGY CASCADE // {spec_choice}"),
                    width="stretch",
                    config={"displaylogo": False, "scrollZoom": True},
                )
                st.markdown(
                    '<div class="explain-box"><b>Aerospace/Turbulence insight (Energy Cascade):</b> Using Fast Fourier Transform (rFFT), '
                    "we decompose the wave into spatial frequencies <i>k</i>. As the wave steepens into a shock, energy spills from "
                    "low frequencies (<i>k=1..5</i>) into high frequencies—exactly why FNO operates in frequency space!</div>",
                    unsafe_allow_html=True,
                )

            with diag_tabs[2]:
                st.plotly_chart(plot_energy_conservation(truth, preds, x), width="stretch", config={"displaylogo": False})
                st.markdown(
                    '<div class="explain-box"><b>Conservation law check:</b> In a viscous fluid with no external forcing, '
                    "total kinetic energy <i>E(t) = ½ ∫ u² dx</i> must decay smoothly due to friction (viscosity ν). "
                    "If a model's energy curve jumps upward or drifts away from the emerald Truth curve, it is violating energy conservation.</div>",
                    unsafe_allow_html=True,
                )

            with diag_tabs[3]:
                dual_choice = st.selectbox("Compare Numerical Reference against:", ["PINO", "FNO", "CNN"])
                d1, d2 = st.columns(2)
                with d1:
                    st.plotly_chart(
                        plot_3d_manifold(truth, x, "NUMERICAL REFERENCE (Ground Truth)", camera_preset, False, height=490),
                        width="stretch",
                        config={"displaylogo": False, "scrollZoom": True},
                    )
                with d2:
                    st.plotly_chart(
                        plot_3d_manifold(
                            preds[dual_choice.lower()],
                            x,
                            f"{dual_choice} NEURAL SURROGATE",
                            camera_preset,
                            False,
                            height=490,
                        ),
                        width="stretch",
                        config={"displaylogo": False, "scrollZoom": True},
                    )

            with diag_tabs[4]:
                hm_choice = st.radio("Heatmap view", ["Numerical Reference", "CNN", "FNO", "PINO", "Absolute Error"], horizontal=True)
                if hm_choice == "Absolute Error":
                    hm_err_m = st.radio("Error target", ["CNN", "FNO", "PINO"], horizontal=True, key="hm_err")
                    hm_data = np.abs(preds[hm_err_m.lower()] - truth)
                    st.plotly_chart(field_heatmap(hm_data, x, f"{hm_err_m} Absolute Error", "Magma", None), width="stretch")
                else:
                    hm_data = truth if hm_choice == "Numerical Reference" else preds[hm_choice.lower()]
                    st.plotly_chart(field_heatmap(hm_data, x, f"{hm_choice} Space-Time Field"), width="stretch")

            st.markdown("#### Quantitative Error & Physics Residual Table")
            st.dataframe(
                pd.DataFrame(rows).style.format(
                    {"Relative L2": "{:.5f}", "PDE residual": "{:.5e}", "IC error": "{:.5e}"}
                ),
                width="stretch",
                hide_index=True,
            )

            # Performance Benchmark
            st.markdown("### ⚡ Solver vs Neural Operator Speed Benchmark")
            st.markdown(
                '<div class="explain-box"><b>Why AI surrogates matter:</b> Traditional CFD solvers must march '
                "through tiny time steps (limited by the CFL stability condition). A trained Neural Operator predicts "
                "the entire space-time trajectory in a single vectorized GPU/CPU pass.</div>",
                unsafe_allow_html=True,
            )
            workload = st.radio("Benchmark workload", ["Single case", "Batch of 32 cases"], horizontal=True)
            if st.button("⚡ MEASURE SOLVER VS AI SPEEDUP", width="stretch"):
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
                labels = ["Numerical solver", "CNN", "FNO", "PINO"]
                keys = ["numerical_solver", "cnn", "fno", "pino"]
                values = [timing[k]["mean_time"] for k in keys]
                bar = go.Figure(
                    go.Bar(
                        x=labels,
                        y=values,
                        marker_color=["#475569", "#f59e0b", "#22d3ee", "#8b5cf6"],
                        text=[f"{v:.5f}s" for v in values],
                        textposition="outside",
                    )
                )
                bar.update_layout(
                    title="Measured Wall-Clock Computation Time",
                    yaxis_title="seconds (lower is faster)",
                    height=400,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="#080d18",
                    font=dict(color="#cbd5e1"),
                    yaxis=dict(gridcolor="#1a263d"),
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
# TAB 2: PHYSICS & AI BRIEFING (APPROACHABLE + TECHNICAL)
# ===========================================================================
with learn_tab:
    st.markdown('<div class="kicker">Executive & Scientific Briefing</div>', unsafe_allow_html=True)
    st.header("How Physics-Informed Neural Operators Work")
    st.markdown(
        "Standard AI learns purely from data—if it has never seen a scenario, it can output physically impossible results. "
        "Here, we combine **operator learning in Fourier frequency space** with **differentiable fluid mechanics** so the AI "
        "learns the underlying physical law itself."
    )

    c1, c2, c3 = st.columns(3)
    pipeline_cards = [
        (
            "01 // NUMERICAL GROUND TRUTH",
            "Simulate the Physics",
            "A classical finite-volume solver (Rusanov flux + SSP-RK2) integrates the Burgers PDE step-by-step to produce exact reference trajectories.",
        ),
        (
            "02 // FOURIER NEURAL OPERATOR",
            "Learn in Frequency Space",
            "Instead of local pixel convolutions, FNO transforms the wave via rFFT, multiplies key frequency modes with complex weights, and reconstructs the entire future in one pass.",
        ),
        (
            "03 // DIFFERENTIABLE PDE LOSS",
            "Enforce Conservation Laws",
            "PINO differentiates its own predicted surface (uₜ, uₓ, uₓₓ) and plugs it back into the Burgers equation. Any violation adds a physics residual penalty.",
        ),
    ]
    for col, (eyebrow, title, body) in zip((c1, c2, c3), pipeline_cards):
        with col:
            st.markdown(
                f'<div class="card"><div class="eyebrow">{eyebrow}</div><h3>{title}</h3><p>{body}</p></div>',
                unsafe_allow_html=True,
            )

    st.markdown("#### The Governing Law: 1D Viscous Burgers' Equation")
    eq_col, plain_col = st.columns([1.15, 1])
    with eq_col:
        st.latex(
            r"\underbrace{u_t}_{\text{Time Evolution}} + \underbrace{u\,u_x}_{\text{Nonlinear Advection (Shockwave)}} = \underbrace{\nu\,u_{xx}}_{\text{Viscous Diffusion (Damping)}}"
        )
        st.markdown(
            '<div class="formula">'
            "PDE RESIDUAL:  R(x,t) = uₜ + u·uₓ − ν·uₓₓ<br>"
            "PHYSICS LOSS:  L_physics = mean( R(x,t)² )<br>"
            "TOTAL LOSS:    L = λ_data·L_data + λ_ic·L_ic + λ_phys·L_physics"
            "</div>",
            unsafe_allow_html=True,
        )
    with plain_col:
        st.markdown(
            '<div class="explain-box">'
            "<b>Why aerospace & fluid engineers use this equation:</b><br>"
            "Burgers' equation is the 1D prototype of the full <b>Navier–Stokes equations</b>. "
            "It captures the exact tug-of-war between <b>nonlinear advection</b> (faster fluid overtaking slower fluid to form a shockwave) "
            "and <b>viscous diffusion</b> (fluid friction smoothing sharp cliffs).<br><br>"
            "<b>The AI trick:</b> When <i>R(x,t) = 0</i>, the neural network has obeyed the laws of fluid dynamics."
            "</div>",
            unsafe_allow_html=True,
        )

    st.markdown("#### Why FNO & PINO Beat Standard CNNs")
    arch_cols = st.columns(3)
    archs = [
        (
            "BASELINE // CNN",
            "Local Stencil Vision",
            "A 2D CNN only sees immediate neighboring grid points through small 3×3 kernels. When waves propagate fast across the domain, local receptive fields struggle to capture global shock interactions.",
        ),
        (
            "SPECTRAL // FNO",
            "Global Fourier Modes",
            "FNO maps the wave into frequency space (rFFT), where every point interacts globally. It is naturally resolution-invariant—able to infer on finer grids than it was trained on.",
        ),
        (
            "HYBRID // PINO",
            "Spectral + Physics-Informed",
            "PINO keeps FNO's global spectral architecture and adds a differentiable PDE residual check during training, forcing predictions to respect conservation and smoothness.",
        ),
    ]
    for col, (tag, title, body) in zip(arch_cols, archs):
        with col:
            st.markdown(
                f'<div class="card"><div class="eyebrow">{tag}</div><h3>{title}</h3><p>{body}</p></div>',
                unsafe_allow_html=True,
            )

    with st.expander("Technical Vocabulary Decoder (Plain-English Reference)", expanded=True):
        v1, v2 = st.columns(2)
        with v1:
            st.markdown(
                """
- **Partial Differential Equation (PDE):** A mathematical law linking rates of change across space and time.
- **Operator Learning:** Learning a mapping between *entire functions* (initial wave → full space-time field), not just single numbers.
- **Reynolds Proxy ($Re^* = UL/\\nu$):** Ratio of inertial forces to viscous friction. High $Re^*$ creates sharp shock fronts; low $Re^*$ creates smooth decay.
"""
            )
        with v2:
            st.markdown(
                """
- **Spectral Convolution (rFFT):** Decomposing a signal into pure sine/cosine waves so the network learns how frequencies interact.
- **PDE Residual ($R$):** The numerical error left over when plugging an AI prediction back into the real physics equation.
- **CFL Condition:** A stability speed limit that forces classical solvers to take tiny time steps—which neural operators bypass.
"""
            )

    st.markdown(
        '<div class="notice"><b>Scientific Precision:</b> PINO does not replace the need for governing equations—it learns an approximate '
        "solution operator for a parameterized PDE family while using the known physical law as an active training constraint.</div>",
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="footer">PINO-FNO // NONLINEAR DYNAMICS & SPECTRAL TELEMETRY CONSOLE // REAL PDE SOLVER + ACTUAL NEURAL WEIGHTS</div>',
    unsafe_allow_html=True,
)

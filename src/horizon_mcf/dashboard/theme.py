"""Dark quant mission-control theme: Streamlit CSS and a shared Plotly layout.

Offline only: system font stack, no ``@import``/``url()``, no web fonts.
"""

from __future__ import annotations

import plotly.graph_objects as go

CANVAS = "#0B1120"
CARD = "#111827"
BORDER = "#1E293B"
TEXT = "#E2E8F0"
MUTED = "#94A3B8"
CYAN = "#00E5FF"  # HORIZON-MCF
EMERALD = "#10B981"  # trusted / low load
AMBER = "#F59E0B"  # medium load / warning
CRIMSON = "#EF4444"  # shock / distrusted
VIOLET = "#A855F7"  # one-step spike
SLATE = "#64748B"  # baseline

FONT = "ui-sans-serif, system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"
MONO = "ui-monospace, 'Cascadia Mono', Consolas, Menlo, monospace"

CSS = f"""
<style>
.stApp {{ background: {CANVAS}; color: {TEXT}; font-family: {FONT}; }}
header[data-testid="stHeader"] {{ background: transparent; height: 0; }}
.block-container {{ padding-top: 1.2rem; padding-bottom: 1rem; max-width: 100%; }}
section[data-testid="stSidebar"] {{ display: none; }}
h1, h2, h3, h4 {{ color: {TEXT}; letter-spacing: .01em; }}

.mc-card {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px; padding: 10px 14px; }}
.mc-kpi {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px;
          padding: 10px 14px 0 14px; box-shadow: 0 0 14px rgba(0,229,255,.08); }}
.mc-kpi .lbl {{ color: {MUTED}; font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; }}
.mc-kpi .val {{ color: {TEXT}; font: 600 1.7rem {MONO}; line-height: 1.2; }}
.mc-kpi .sub {{ color: {MUTED}; font-size: .75rem; }}
.mc-up {{ color: {EMERALD}; font: 600 .85rem {MONO}; }}
.mc-down {{ color: {CRIMSON}; font: 600 .85rem {MONO}; }}
.mc-flat {{ color: {MUTED}; font: 600 .85rem {MONO}; }}

.mc-pill {{ display: inline-block; padding: 3px 12px; border-radius: 999px; font: 600 .78rem {MONO};
           border: 1px solid; letter-spacing: .05em; margin: 2px 4px 2px 0; }}
.mc-live {{ color: {EMERALD}; border-color: {EMERALD}; background: rgba(16,185,129,.10); }}
.mc-paused {{ color: {AMBER}; border-color: {AMBER}; background: rgba(245,158,11,.10); }}
.mc-trusted {{ color: {EMERALD}; border-color: {EMERALD}; background: rgba(16,185,129,.10); }}
.mc-distrusted {{ color: {CRIMSON}; border-color: {CRIMSON}; background: rgba(239,68,68,.10); }}
.mc-beyond {{ color: {AMBER}; border-color: {AMBER}; background: rgba(245,158,11,.08); }}
.mc-spike {{ color: {VIOLET}; border-color: {VIOLET}; background: rgba(168,85,247,.10); }}
.mc-neutral {{ color: {MUTED}; border-color: {BORDER}; }}

.mc-num {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px; padding: 8px 12px; }}
.mc-num .lbl {{ color: {MUTED}; font-size: .75rem; text-transform: uppercase; letter-spacing: .05em; }}
.mc-num .row {{ display: flex; justify-content: space-between; font: 600 1.05rem {MONO}; }}
.mc-num .h {{ color: {CYAN}; }}
.mc-num .b {{ color: {SLATE}; }}

.stTabs [data-baseweb="tab-list"] {{ gap: 6px; border-bottom: 1px solid {BORDER}; }}
.stTabs [data-baseweb="tab"] {{ background: {CARD}; border: 1px solid {BORDER}; border-bottom: none;
    border-radius: 8px 8px 0 0; padding: 6px 18px; color: {MUTED}; }}
.stTabs [aria-selected="true"] {{ color: {CYAN} !important; border-color: {CYAN} !important;
    box-shadow: 0 -2px 10px rgba(0,229,255,.15); }}

div.stButton > button, div.stDownloadButton > button {{ background: {CARD}; color: {TEXT};
    border: 1px solid {BORDER}; border-radius: 8px; }}
div.stButton > button:hover {{ border-color: {CYAN}; color: {CYAN}; }}
div.stButton > button[kind="primary"] {{ background: rgba(239,68,68,.12); color: {CRIMSON};
    border: 1px solid {CRIMSON}; font-weight: 700; box-shadow: 0 0 12px rgba(239,68,68,.25); }}
div.stButton > button[kind="primary"]:hover {{ background: rgba(239,68,68,.25); color: #FFF; }}

[data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; border-radius: 8px; }}
.mc-banner {{ background: rgba(245,158,11,.08); border: 1px solid {AMBER}; color: {AMBER};
             border-radius: 8px; padding: 8px 12px; font-size: .85rem; }}
</style>
"""


def inject_css() -> None:
    """Inject the mission-control CSS into the current Streamlit page."""
    import streamlit as st

    st.markdown(CSS, unsafe_allow_html=True)


def apply_mission_theme(fig: go.Figure, *, height: int | None = None, legend: bool = True) -> go.Figure:
    """Apply the shared dark layout to ``fig`` in place and return it."""
    fig.update_layout(
        paper_bgcolor=CARD,
        plot_bgcolor=CARD,
        font=dict(family=FONT, color=TEXT, size=12),
        margin=dict(l=48, r=16, t=40, b=36),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=CANVAS, bordercolor=BORDER, font=dict(family=MONO, color=TEXT)),
        title_font=dict(size=14, color=TEXT),
    )
    fig.update_xaxes(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER, color=MUTED)
    fig.update_yaxes(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER, color=MUTED)
    if height is not None:
        fig.update_layout(height=height)
    return fig

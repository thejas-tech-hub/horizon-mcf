"""HORIZON-MCF offline mission-control dashboard.

Run from the repo root (fully offline; telemetry disabled in .streamlit/config.toml):

    streamlit run src/horizon_mcf/dashboard/app.py

Every number comes from the live paired simulation (``LiveDemoSession``) or from
CSVs under ``experiments/results/``. Nothing is hardcoded.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from horizon_mcf.dashboard.session import BASELINE_CHOICES, SCENARIO_CHOICES, LiveDemoSession
from horizon_mcf.dashboard.theme import (
    AMBER, BORDER, CARD, CRIMSON, CYAN, EMERALD, MUTED, SLATE, TEXT, VIOLET,
    apply_mission_theme, inject_css,
)
from horizon_mcf.runner.benchmarks import _student_t_ci95_half_width, compute_oracle_capture_ratio

RESULTS_DIR = Path(__file__).resolve().parents[3] / "experiments" / "results"
EVIDENCE_PRIORITY = ("finals_test_30seed", "finals_long_run_10seed", "scalability", "stress_analysis")
PLOT_CFG = {"displaylogo": False, "displayModeBar": False}
AUTO_STEPS_PER_TICK = 2

st.set_page_config(page_title="HORIZON-MCF Mission Control", layout="wide",
                   initial_sidebar_state="collapsed")
inject_css()
ss = st.session_state


# ---------------------------------------------------------------- state
def _rebuild() -> None:
    ss.sess.reset(scenario=ss.scenario, baseline=ss.baseline, seed=int(ss.seed))
    ss.running = False


def _toggle_run() -> None:
    ss.running = not ss.running


if "sess" not in ss:
    ss.sess = LiveDemoSession(scenario="shock", baseline="Fixed-H5", seed=42)
    ss.running = False
    ss.scenario, ss.baseline, ss.seed, ss.focus = "shock", "Fixed-H5", 42, 0
sess: LiveDemoSession = ss.sess


def _plot(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, config=PLOT_CFG, key=key, width="stretch")


def _fmt(x: float, spec: str, na: str = "n/a") -> str:
    return na if x is None or not np.isfinite(x) else format(x, spec)


# ---------------------------------------------------------------- top control bar
c = st.columns([1.5, 1.4, 1.4, 0.8, 0.8, 0.7, 0.7, 0.9, 0.7, 1.0, 1.5])
c[0].markdown("<div style='font:700 1.25rem ui-monospace,Consolas,monospace;color:#00E5FF;"
              "padding-top:26px'>HORIZON-MCF</div>", unsafe_allow_html=True)
c[1].selectbox("Scenario", SCENARIO_CHOICES, key="scenario", on_change=_rebuild)
c[2].selectbox("Baseline", list(BASELINE_CHOICES), key="baseline", on_change=_rebuild)
c[3].selectbox("Focus zone", range(sess.num_zones), key="focus", format_func=lambda z: f"Z{z}")
c[4].number_input("Seed", min_value=0, max_value=2**31 - 1, step=1, key="seed", on_change=_rebuild)
with c[5]:
    st.write("")
    if st.button("+1", width="stretch"):
        sess.step(1)
with c[6]:
    st.write("")
    if st.button("+10", width="stretch"):
        sess.step(10)
with c[7]:
    st.write("")
    st.button("Pause" if ss.running else "Auto-Run", key="autorun", width="stretch",
              disabled=sess.done, on_click=_toggle_run)
with c[8]:
    st.write("")
    st.button("Reset", key="reset", width="stretch", on_click=_rebuild)
with c[9]:
    st.write("")
    if st.button("Run to shock", width="stretch",
                 help="Step to the scheduled shock, or to gate warm-up end if the scenario has none."):
        sess.run_to_shock()
with c[10]:
    st.write("")
    if st.button(f"⚡ Inject 5× Shock (Z{ss.focus})", type="primary", width="stretch"):
        sess.inject_persistent_shock(zone=int(ss.focus), factor=5.0)


# ---------------------------------------------------------------- figure builders
def _sparkline(y: np.ndarray, color: str) -> go.Figure:
    y = y[-120:]
    fig = go.Figure(go.Scatter(y=y, mode="lines", line=dict(color=color, width=2),
                               fill="tozeroy", fillcolor="rgba(0,229,255,0.06)",
                               hovertemplate="%{y:.3f}<extra></extra>"))
    apply_mission_theme(fig, height=56, legend=False)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def _kpi(col, label: str, value: str, delta: float, delta_fmt: str, higher_better: bool | None,
         spark: np.ndarray, sub: str = "") -> None:
    if np.isfinite(delta):
        good = (delta > 0) == higher_better
        cls = "mc-flat" if delta == 0 or higher_better is None else ("mc-up" if good else "mc-down")
        arrow = "▲" if delta > 0 else ("▼" if delta < 0 else "■")
        dtxt = f"<span class='{cls}'>{arrow} {format(delta, delta_fmt)} vs {sess.baseline}</span>"
    else:
        dtxt = "<span class='mc-flat'>no data yet</span>"
    col.markdown(f"<div class='mc-kpi'><div class='lbl'>{label}</div><div class='val'>{value}</div>"
                 f"{dtxt}<div class='sub'>{sub}</div></div>", unsafe_allow_html=True)
    if spark.size:
        with col:
            _plot(_sparkline(spark, CYAN), key=f"spark_{label}")


def _node_load(rec: dict, zone: int, cap: float) -> tuple[str, float]:
    """Local load = (queue + observed demand) / (capacity × vehicles kept in zone)."""
    pending = float(rec["queue"][zone] + rec["observed_demand"][zone])
    serving = cap * float(rec["flows"][zone, zone])
    ratio = pending / serving if serving > 0 else (np.inf if pending > 0 else 0.0)
    color = EMERALD if ratio < 0.8 else (AMBER if ratio <= 1.0 else CRIMSON)
    return color, ratio


def topology_figure() -> go.Figure:
    n = sess.num_zones
    ang = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    pos = np.c_[np.cos(ang), np.sin(ang)]
    fig = go.Figure()
    if not sess.history:
        fig.add_annotation(text="Press +1 / Auto-Run to start", showarrow=False,
                           font=dict(color=MUTED, size=14))
    else:
        rec = sess.history[-1]["horizon"]
        flows = rec["active_flows"]
        for u, v, cnt, eta in flows:
            d = pos[v] - pos[u]
            perp = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9) * 0.035
            p0, p1 = pos[u] + d * 0.16 + perp, pos[u] + d * 0.84 + perp
            color = CYAN if eta <= 2 else AMBER
            fig.add_annotation(x=p1[0], y=p1[1], ax=p0[0], ay=p0[1], xref="x", yref="y",
                               axref="x", ayref="y", showarrow=True, arrowhead=3,
                               arrowsize=1.1, arrowwidth=1 + min(cnt, 8) * 0.45,
                               arrowcolor=color, opacity=0.9, text="")
        if flows:
            mids = np.array([(pos[u] + pos[v]) / 2 + np.array([-(pos[v] - pos[u])[1], (pos[v] - pos[u])[0]]) * 0.02
                             for u, v, _, _ in flows])
            fig.add_trace(go.Scatter(
                x=mids[:, 0], y=mids[:, 1], mode="markers",
                marker=dict(size=9, color=[CYAN if f[3] <= 2 else AMBER for f in flows], opacity=0.55),
                hovertext=[f"Z{u} → Z{v}: {cnt} vans, τ={eta}" for u, v, cnt, eta in flows],
                hoverinfo="text", showlegend=False))
        hs = rec["trusted_horizons"]
        colors, hover = [], []
        for i in range(n):
            col, ratio = _node_load(rec, i, sess.spec.capacity_c)
            colors.append(col)
            hover.append(
                f"<b>Z{i}</b><br>H={int(hs[i])}<br>queue {rec['queue'][i]:.0f} · demand {rec['observed_demand'][i]:.1f}"
                f"<br>idle {int(rec['idle'][i])} · kept {int(rec['flows'][i, i])}"
                f"<br>Stage 2 target {int(rec['int_targets'][i])}<br>load ratio {_fmt(ratio, '.2f', '∞')}")
        fig.add_trace(go.Scatter(
            x=pos[:, 0], y=pos[:, 1], mode="markers+text",
            marker=dict(size=46, color=CARD, line=dict(color=colors, width=4)),
            text=[f"<b>Z{i}</b><br>H={int(hs[i])}" for i in range(n)],
            textfont=dict(color=TEXT, size=12), hovertext=hover, hoverinfo="text", showlegend=False))
        k = sess.summary("horizon")
        fig.add_trace(go.Scatter(
            x=[0], y=[0], mode="markers+text",
            marker=dict(size=96, color=CARD, line=dict(color=CYAN, width=2)),
            text=[f"<b>Fleet</b><br>{int(k['idle'])} / {int(k['total_vehicles'])}<br><span style='font-size:10px'>idle / total</span>"],
            textfont=dict(color=TEXT, size=14), hoverinfo="skip", showlegend=False))
        for name, col in (("Low load (<0.8)", EMERALD), ("Medium (0.8–1.0)", AMBER), ("High (>1.0)", CRIMSON)):
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=name,
                                     marker=dict(size=10, color=CARD, line=dict(color=col, width=3))))
        for name, col in (("Dispatch τ≤2", CYAN), ("Dispatch τ≥3", AMBER)):
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=name, line=dict(color=col, width=3)))
    apply_mission_theme(fig, height=520)
    fig.update_layout(title=f"8-Zone City Topology · HORIZON-MCF dispatch at step {sess.history[-1]['step'] if sess.history else '–'}",
                      legend=dict(orientation="v", x=1.0, y=1.0, xanchor="right"))
    fig.update_xaxes(range=[-1.35, 1.35], showticklabels=False, zeroline=False)
    fig.update_yaxes(range=[-1.25, 1.25], showticklabels=False, zeroline=False, scaleanchor="x")
    return fig


def race_figure(h: dict, b: dict) -> go.Figure:
    cats = ["Fulfilment %", "Jain's Fairness %", "ACI Coverage %"]
    keys = ["fulfilment", "jains_index", "aci_coverage"]
    fig = go.Figure()
    for name, k, col in (("HORIZON-MCF", h, CYAN), (sess.baseline, b, SLATE)):
        vals = [100 * k[x] if np.isfinite(k[x]) else None for x in keys]
        fig.add_bar(x=cats, y=vals, name=name, marker_color=col,
                    text=[f"{v:.1f}" if v is not None else "n/a" for v in vals], textposition="outside")
    apply_mission_theme(fig, height=300)
    fig.update_layout(barmode="group", title="Live Race · percentages (0–100)")
    fig.update_yaxes(range=[0, 110])
    return fig


def _markers(fig: go.Figure, rows: int = 1) -> None:
    """Scheduled scenario shocks/outliers and injected events as vertical lines."""
    spec = sess.spec
    sched = set()
    if spec.shock_step is not None:
        sched.add(spec.shock_step)
    sched |= {p.start_step for p in spec.phases if p.name.startswith(("outlier", "second_shock"))}
    kw = dict(row="all", col=1) if rows > 1 else {}
    for s in sorted(sched):
        col = VIOLET if sess.scenario == "false_alarm" else CRIMSON
        fig.add_vline(x=s, line=dict(color=col, dash="dot", width=1), **kw)
    for ev in sess.events:
        col = CRIMSON if ev.kind == "persistent" else VIOLET
        fig.add_vline(x=ev.start_step, line=dict(color=col, width=2), **kw)


def _frozen_spans(frozen: np.ndarray, steps: np.ndarray) -> list[tuple[float, float]]:
    spans, start = [], None
    for f, t in zip(frozen, steps):
        if f and start is None:
            start = t
        if not f and start is not None:
            spans.append((start - 0.5, t - 0.5))
            start = None
    if start is not None:
        spans.append((start - 0.5, steps[-1] + 0.5))
    return spans


# ---------------------------------------------------------------- evidence loaders
def _scan_results(root: str) -> dict[str, list[str]]:
    base = Path(root)
    found: dict[str, list[str]] = {}
    if base.is_dir():
        for p in sorted(base.rglob("*.csv")):
            rel = p.parent.relative_to(base).as_posix() or "."
            found.setdefault(rel, []).append(p.name)
    return found


@st.cache_data(show_spinner=False)
def _read_csv(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


def _load(folder: Path, name: str) -> pd.DataFrame:
    p = folder / name
    return _read_csv(str(p), p.stat().st_mtime)


# ---------------------------------------------------------------- live body
def live_body() -> None:
    if ss.running:
        if sess.done:
            ss.running = False
            st.rerun()  # full rerun clears the fragment timer and refreshes the top bar
        else:
            sess.step(AUTO_STEPS_PER_TICK)

    h, b = sess.summary("horizon"), sess.summary("baseline")
    pill = "<span class='mc-pill mc-live'>● LIVE SIMULATION</span>" if ss.running else \
        "<span class='mc-pill mc-paused'>❚❚ PAUSED</span>"
    if sess.done:
        pill = "<span class='mc-pill mc-neutral'>■ EPISODE COMPLETE</span>"
    ev_txt = " ".join(
        f"<span class='mc-pill {'mc-distrusted' if e.kind == 'persistent' else 'mc-spike'}'>"
        f"{'5× shock' if e.kind == 'persistent' else '1-step spike'} Z{e.zone} ×{e.factor:g} @t={e.start_step}</span>"
        for e in sess.events)
    st.markdown(
        f"{pill}<span class='mc-pill mc-neutral'>Timestep {sess.current_step} / {sess.spec.steps}</span>"
        f"<span class='mc-pill mc-neutral'>Scenario {sess.scenario} · seed {sess.seed}</span>"
        f"<span class='mc-pill mc-neutral'>Gate warm-up until t={sess.warmup_steps}</span>{ev_txt}",
        unsafe_allow_html=True)

    k = st.columns(4)
    hist = bool(sess.history)
    _kpi(k[0], "Fulfilment rate (cumulative)", _fmt(100 * h["fulfilment"], ".1f") + "%",
         100 * (h["fulfilment"] - b["fulfilment"]), "+.2f", True,
         sess.series("horizon", "fulfilment_rate") if hist else np.array([]), "pp delta · spark = per-step")
    idle_series = np.array([r["horizon"]["idle"].sum() for r in sess.history], dtype=float)
    _kpi(k[1], "Idle / total fleet", f"{_fmt(h['idle'], '.0f')} / {_fmt(h['total_vehicles'], '.0f')}",
         h["idle"] - b["idle"], "+.0f", None, idle_series,
         f"in transit {_fmt(h['total_vehicles'] - h['idle'], '.0f')}")
    _kpi(k[2], "Open backlog queue", f"{_fmt(h['open_queue'], '.0f')} req",
         h["open_queue"] - b["open_queue"], "+.0f", False,
         sess.series("horizon", "total_queue") if hist else np.array([]))
    _kpi(k[3], "Jain's fairness (mean)", _fmt(h["jains_index"], ".3f"),
         h["jains_index"] - b["jains_index"], "+.3f", True,
         sess.series("horizon", "jains_index") if hist else np.array([]))

    t1, t2, t3 = st.tabs(["1 · Live Fleet Command Center", "2 · Trust Gate X-Ray", "3 · Finals Evidence Explorer"])
    with t1:
        tab_fleet(h, b)
    with t2:
        tab_gate()
    with t3:
        tab_evidence()


def tab_fleet(h: dict, b: dict) -> None:
    left, right = st.columns([3, 2])
    with left:
        _plot(topology_figure(), "topology")
    with right:
        _plot(race_figure(h, b), "race")
        cards = (("Open backlog queue", "open_queue", ".0f"),
                 ("Mean active H<sub>i</sub>(t)", "mean_active_h", ".2f"),
                 ("p95 decision latency ms", "p95_latency_ms", ".2f"))
        cc = st.columns(3)
        for col, (lbl, key, f) in zip(cc, cards):
            col.markdown(
                f"<div class='mc-num'><div class='lbl'>{lbl}</div>"
                f"<div class='row'><span class='h'>{_fmt(h[key], f)}</span><span class='b'>{_fmt(b[key], f)}</span></div>"
                f"<div class='lbl' style='display:flex;justify-content:space-between'><span>HORIZON</span>"
                f"<span>{sess.baseline}</span></div></div>", unsafe_allow_html=True)
        st.write("")
        z = int(ss.focus)
        bc = st.columns(2)
        if bc[0].button(f"⚡ Inject 5× Persistent Shock (Z{z})", type="primary", width="stretch",
                        key="inj_persist", disabled=sess.done):
            sess.inject_persistent_shock(zone=z, factor=5.0)
            st.rerun()
        if bc[1].button(f"⚡ Inject 1-Step Outlier Spike ×4 (Z{z})", width="stretch",
                        key="inj_spike", disabled=sess.done):
            sess.inject_one_step_spike(zone=z, factor=4.0)
            st.rerun()
        st.caption("Injections hit both paired environments from the next sampled step. "
                   "Focus zone is set in the top bar.")


def tab_gate() -> None:
    if not sess.history:
        st.info("No steps yet. Press +1, +10 or Auto-Run.")
        return
    z, H = int(ss.focus), sess.h_max
    steps = np.array([r["step"] for r in sess.history])
    obs = sess.zone_series("horizon", "observed_demand", z)
    fc = sess.gate_series("forecasts", z)  # (T, H): forecast made at t for t+h

    a, c_ = st.columns(2)
    with a:
        fig = go.Figure()
        fig.add_scatter(x=steps, y=[r["rates"][z] for r in sess.history], name="Poisson mean",
                        line=dict(color=MUTED, dash="dot", width=1))
        fig.add_scatter(x=steps, y=obs, name="Observed demand", line=dict(color=TEXT, width=1.5))
        fig.add_scatter(x=steps + 1, y=fc[:, 0], name="RLS forecast h=1", line=dict(color=CYAN, width=1.5))
        fig.add_scatter(x=steps + H, y=fc[:, H - 1], name=f"RLS forecast h={H}",
                        line=dict(color=AMBER, width=1.5, dash="dash"))
        _markers(fig)
        apply_mission_theme(fig, height=330)
        fig.update_layout(title=f"A · Z{z} observed demand vs RLS forecasts (plotted at target step)")
        _plot(fig, "gate_a")
    with c_:
        hs = sess.gate_series("trusted_leads", z)
        th = np.array([r["horizon"]["trusted_horizons"][z] for r in sess.history])
        fig = go.Figure(go.Scatter(x=steps, y=th, line=dict(color=CYAN, width=2, shape="hv"),
                                   name="H<sub>i</sub>(t)", fill="tozeroy", fillcolor="rgba(0,229,255,0.07)"))
        _markers(fig)
        fig.add_vrect(x0=-0.5, x1=sess.warmup_steps - 0.5, fillcolor=SLATE, opacity=0.12, line_width=0,
                      annotation_text="warm-up", annotation_position="top left")
        apply_mission_theme(fig, height=250, legend=False)
        fig.update_layout(title=f"C · Earned horizon H<sub>{z}</sub>(t) staircase")
        fig.update_yaxes(range=[-0.2, H + 0.4], dtick=1)
        _plot(fig, "gate_c")
        g = sess.history[-1]["horizon"]["gate"]
        cur_h = int(th[-1])
        chips = []
        for lead in range(1, H + 1):
            ok = bool(hs[-1, lead - 1])
            if ok and lead <= cur_h:
                chips.append(f"<span class='mc-pill mc-trusted'>h={lead} TRUSTED</span>")
            elif ok:
                chips.append(f"<span class='mc-pill mc-beyond'>h={lead} TRUSTED · beyond prefix cutoff</span>")
            else:
                chips.append(f"<span class='mc-pill mc-distrusted'>h={lead} DISTRUSTED</span>")
        frozen = bool(g["window_frozen"][z])
        st.markdown(
            "".join(chips) + f"<br><span class='mc-pill mc-neutral'>H<sub>{z}</sub>(t) = {cur_h} "
            f"(contiguous trusted prefix)</span><span class='mc-pill "
            f"{'mc-distrusted' if frozen else 'mc-neutral'}'>window_frozen={frozen} · "
            f"steps_frozen={int(g['steps_frozen'][z])}</span>", unsafe_allow_html=True)

    lead_opt = st.radio("Panel B lead", ["All leads"] + [f"h={i}" for i in range(1, H + 1)],
                        horizontal=True, key="lead_sel")
    errs = sess.gate_series("normalized_errors", z)
    thr = sess.gate_series("thresholds", z)
    leads = list(range(H)) if lead_opt == "All leads" else [int(lead_opt[2:]) - 1]
    fig = make_subplots(rows=len(leads), cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        subplot_titles=[f"h={i + 1}" for i in leads] if len(leads) > 1 else None)
    for r, li in enumerate(leads, start=1):
        fig.add_scatter(x=steps, y=errs[:, li], name="e<sub>h</sub>", line=dict(color=CYAN, width=1.3),
                        showlegend=r == 1, row=r, col=1)
        fig.add_scatter(x=steps, y=thr[:, li], name="rolling P99 threshold",
                        line=dict(color=CRIMSON, width=1.3, dash="dash"), showlegend=r == 1, row=r, col=1)
    for x0, x1 in _frozen_spans(sess.gate_series("window_frozen", z), steps):
        fig.add_vrect(x0=x0, x1=x1, fillcolor=CRIMSON, opacity=0.13, line_width=0, row="all", col=1)
    _markers(fig, rows=len(leads))
    apply_mission_theme(fig, height=170 + 110 * len(leads))
    fig.update_layout(title=f"B · Z{z} per-lead normalized error vs rolling P99 threshold "
                            "(red bands = CALIBRATION WINDOW FROZEN)")
    _plot(fig, "gate_b")

    st.markdown("**D · Fleet & MCF dispatch per zone (HORIZON-MCF, latest decision)**")
    rec = sess.history[-1]["horizon"]
    out = {i: [] for i in range(sess.num_zones)}
    for u, v, cnt, eta in rec["active_flows"]:
        out[u].append(f"→Z{v}×{cnt} (τ{eta})")
    df = pd.DataFrame({
        "Zone": [f"Z{i}" for i in range(sess.num_zones)],
        "Queue": rec["queue"].round(1),
        "Idle": rec["idle"],
        **{f"ETA {j + 1}": rec["arrivals_by_eta"][:, j] for j in range(4)},
        "H_i(t)": rec["trusted_horizons"],
        "Stage 1 target": rec["continuous_targets"].round(2),
        "Stage 2 int target": rec["int_targets"],
        "Active outbound flows": [", ".join(out[i]) or "—" for i in range(sess.num_zones)],
    })
    st.dataframe(df, hide_index=True, width="stretch")


def tab_evidence() -> None:
    found = _scan_results(str(RESULTS_DIR))
    missing = [d for d in EVIDENCE_PRIORITY if d not in found]
    if missing:
        st.markdown(f"<div class='mc-banner'>Not found under <code>experiments/results/</code>: "
                    f"{', '.join(missing)}. Showing only CSVs present locally; copy the locked result "
                    f"folders there to populate this tab.</div>", unsafe_allow_html=True)
    if not found:
        return
    order = sorted(found, key=lambda d: (EVIDENCE_PRIORITY.index(d) if d in EVIDENCE_PRIORITY else 99, d))
    folder_name = st.selectbox("Results folder", order, key="ev_folder")
    folder = RESULTS_DIR / folder_name
    files = found[folder_name]
    st.caption(f"Files: {', '.join(files)}")

    episodes = None
    for name in (["raw_episodes.csv"] if "raw_episodes.csv" in files else []) + files:
        df = _load(folder, name)
        if {"scenario", "controller", "overall_fulfilment"} <= set(df.columns):
            episodes, ep_name = df, name
            break

    if episodes is not None:
        st.markdown(f"#### (a) Overall fulfilment · mean ± Student-t 95% CI  <small>({ep_name})</small>",
                    unsafe_allow_html=True)
        f1, f2 = st.columns(2)
        scen = f1.multiselect("Scenarios", sorted(episodes["scenario"].unique()),
                              default=sorted(episodes["scenario"].unique()), key="ev_scen")
        ctrls = f2.multiselect("Controllers", sorted(episodes["controller"].unique()),
                               default=sorted(episodes["controller"].unique()), key="ev_ctrl")
        sub = episodes[episodes["scenario"].isin(scen) & episodes["controller"].isin(ctrls)]
        agg = (sub.groupby(["scenario", "controller"])["overall_fulfilment"]
               .agg(mean="mean", n="count",
                    ci=lambda s: _student_t_ci95_half_width(s.to_numpy(dtype=float)))
               .reset_index())
        fig = go.Figure()
        for ctrl in ctrls:
            d = agg[agg["controller"] == ctrl]
            col = CYAN if ctrl == "HORIZON-MCF" else None
            fig.add_bar(x=d["scenario"], y=100 * d["mean"], name=ctrl, marker_color=col,
                        error_y=dict(type="data", array=100 * d["ci"].fillna(0), color=TEXT, thickness=1),
                        customdata=np.c_[d["n"], 100 * d["ci"]],
                        hovertemplate=f"{ctrl}<br>%{{x}}: %{{y:.2f}}% ± %{{customdata[1]:.2f}} (n=%{{customdata[0]}})<extra></extra>")
        apply_mission_theme(fig, height=380)
        lo = float(100 * (agg["mean"] - agg["ci"].fillna(0)).min()) if len(agg) else 0.0
        fig.update_layout(barmode="group")
        fig.update_yaxes(title="fulfilment %", range=[max(0.0, lo - 3), 100.5])
        _plot(fig, "ev_a")

        if "ClairvoyantOracle" in set(episodes["controller"]):
            st.markdown("#### (c) Oracle capture ratio · (target − baseline) / (oracle − baseline)")
            rows = []
            for s_name, grp in episodes.groupby("scenario"):
                m = grp.groupby("controller")["overall_fulfilment"].mean()
                for base in ("ProportionalGreedy", "ProportionalMCF"):
                    if base not in m.index:
                        continue
                    for ctrl, val in m.items():
                        if ctrl in (base, "ClairvoyantOracle"):
                            continue
                        rows.append({"scenario": s_name, "controller": ctrl, "vs": base,
                                     "capture": compute_oracle_capture_ratio(val, m[base], m["ClairvoyantOracle"])})
            cap = pd.DataFrame(rows)
            if not cap.empty:
                st.dataframe(cap.pivot_table(index=["scenario", "controller"], columns="vs", values="capture")
                             .round(4), width="stretch")
        else:
            st.caption("(c) Oracle capture: no ClairvoyantOracle rows in this folder.")
    else:
        st.caption("(a) No episode-level CSV (scenario, controller, overall_fulfilment) in this folder.")

    if "central_claim_report.csv" in files:
        cc = _load(folder, "central_claim_report.csv")
        passed = cc["non_inferior_2pp"].astype(str).str.lower().eq("true")
        st.markdown(f"#### (b) Phase-level non-inferiority vs best Fixed-H · "
                    f"**{int(passed.sum())} / {len(cc)} PASS** (margin {cc['margin'].iloc[0]:g})")
        view = cc.assign(verdict=np.where(passed, "PASS", "FAIL"))[
            ["verdict", "scenario", "phase", "best_fixed_h", "n_pairs", "target_mean", "best_fixed_mean",
             "mean_diff", "ci95_low", "ci95_high", "wilcoxon_pvalue", "win_rate", "beats_best_fixed"]]
        styled = view.style.map(
            lambda v: f"color:{EMERALD};font-weight:700" if v == "PASS" else f"color:{CRIMSON};font-weight:700",
            subset=["verdict"]).format(precision=4)
        st.dataframe(styled, hide_index=True, width="stretch")
    else:
        st.caption("(b) No central_claim_report.csv in this folder.")

    extra = [d for d in found if "scalab" in d or "stress" in d]
    if extra:
        st.markdown("#### (d) Scalability / stress results")
        for d in extra:
            for name in found[d]:
                with st.expander(f"{d}/{name}"):
                    st.dataframe(_load(RESULTS_DIR / d, name), hide_index=True, width="stretch")
    md = folder / "summary_table.md"
    if md.is_file():
        with st.expander("summary_table.md"):
            st.markdown(md.read_text(encoding="utf-8"))


st.fragment(run_every=0.6 if ss.running else None)(live_body)()

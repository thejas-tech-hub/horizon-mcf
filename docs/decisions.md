# Architecture & Design Decisions

All decisions below are frozen for the Perceptron Hackathon 2026 build unless explicitly reopened and recorded with a superseding entry.

---

## D1 — MVP Scope vs. Gated Stretch (2026-11-28)
- **Status:** FROZEN
- **Decision:** The MVP consists strictly of **Stage 1 + Stage 2**:
  - **Stage 1:** Per-zone online RLS forecasters + Trust Gate + Adaptive Conformal Inference (ACI) buffer + fairness blend.
  - **Stage 2:** Static-step OR-Tools Min-Cost Flow (MCF) integer dispatcher.
  - **Deferred (gated stretch):** Stage 3 PPO residual/learned allocator and NYC Taxi replay dataset integration are deferred until Stages 1–2 are implemented, unit-tested, and verified passing across all 5 synthetic demand scenarios.
- **Rationale:** Guarantees a complete, interpretable, mathematically sound, and fast system within hackathon timelines without risking half-finished RL training destabilizing the core deliverable.

---

## D2 — Fairness Blend Wording & Rounding Semantics (2026-11-28)
- **Status:** FROZEN
- **Decision:** Target shares are formed via the convex combination $\text{share} = 0.2 \cdot p + 0.8 \cdot q$ (where $p$ is the immediate workload share — `(queues + observed_demand)` normalized, falling back to uniform only when total load is 0 — and $q$ is the Stage 1 planner target share, falling back to $p$ if continuous targets sum to 0), converted to integer fleet targets using largest-remainder rounding. In all documentation, code comments, and presentations, this must be described accurately as a **continuous pre-rounding 20% fairness floor**, **not** a strict post-rounding integer floor.
- **Rationale:** When the available idle fleet is small relative to $N$, $0.2 \cdot p_i \cdot V_{\text{idle}}$ can be less than $1$ vehicle, so largest-remainder rounding may legitimately assign $0$ vehicles to some zones. Accurate wording prevents overclaiming guarantees that discrete rounding cannot uphold.

---

## D3 — Observation Isolation & Read-Only Arrays (2026-11-28)
- **Status:** FROZEN
- **Decision:** Every controller (HORIZON-MCF Stage 1, Stage 2, and all rule-based baselines) consumes `FleetObservation` **only** — never `FleetState` and never `true_demand`. All NumPy arrays stored in `contracts.py` dataclasses are defensively copied when needed to own memory and locked with `setflags(write=False)`.
- **Rationale:** Prevents accidental ground-truth leakage (cheating) in controllers and eliminates silent aliasing bugs where downstream planning or solver code mutates simulator state buffers in-place.

---

## D4 — Static-Step Transportation MCF for MVP (2026-11-28)
- **Status:** FROZEN
- **Decision:** Stage 2 solves a **static-step transportation Min-Cost Flow** problem at each step $t$ (routing currently idle vehicles `obs.idle_vehicles` to meet Stage 1 targets while accounting for in-transit arrivals via `obs.arriving_within(...)`), rather than a multi-step time-expanded MPC network.
- **Rationale:** Keeps the OR-Tools solve deterministic, sub-millisecond to low-millisecond at hackathon scale, easy to debug, and cleanly decoupled from Stage 1's adaptive trusted-horizon planning.

---

## D5 — Stationary-Normalized Target Equation, ETA-Weighted Arrivals & Fairness Floor Wording (2026-12-05)
- **Status:** FROZEN
- **Decision:** Stage 1 continuous vehicle targets refine the Round 1 abstract target equation in two principled ways:
  1. **Stationary-normalized discounting:** Multi-lead horizon demand is normalized by the discount-weight sum $\sum_{h=1}^{H_{\max}} \gamma^{h-1}$ rather than $H_{\max}$, so stationary demand $\mu$ with zero queue, zero ACI buffer, and zero incoming arrivals maps to exactly $\mu / c$ vehicles instead of systematically under-allocating when $\gamma < 1$.
  2. **ETA-weighted arrival credit:** In-transit vehicles arriving at step $\text{eta} \in \{1, \dots, H_{\max}\}$ receive fractional capacity credit $(H_{\max} - \text{eta} + 1) / H_{\max}$ reflecting the fraction of the $H_{\max}$-step horizon they are actually available to serve, rather than treating an $\text{eta} = H_{\max}$ arrival as equivalent to an $\text{eta} = 1$ arrival.
  3. **Fairness floor wording (reaffirming D2):** The Stage 2 share blend $\text{share} = 0.2 \cdot p + 0.8 \cdot q$ with Hamilton largest-remainder rounding is strictly a **continuous pre-rounding 20% fairness floor**, not a post-rounding integer guarantee.
- **Rationale:** Eliminates steady-state downward bias and arrival-timing distortion while keeping the Stage 1–Stage 2 interface identical across `HorizonStage1Planner`, ablations, and `ClairvoyantOraclePlanner`.

---

## D6 — Earned Cold-Start Trust & `warmup_steps + H_max` Diagnostic Masking (2026-12-05)
- **Status:** FROZEN
- **Decision:**
  1. **Earned cold-start trust:** Each zone's trust gate starts with all leads untrusted (`H_i = 0`, reactive persistence) during warm-up and grants trust lead-by-lead (`H_i = 0 -> 1 -> ... -> H_max`) only after each lead's rolling calibration window reaches `warmup_steps = 20` matured residuals, without freezing the calibration window during warm-up.
  2. **Diagnostic mask:** Pre-shock false-alarm diagnostics in `run_episode` mask the first `warmup_steps + H_max` steps (`20 + 5 = 25` for `HorizonStage1Planner`), because lead $h = H_{\max}$ cannot even mature its first forecast until step $H_{\max}$ and therefore finishes its 20-sample calibration window at step `warmup_steps + H_max - 1`.
- **Rationale:** Prevents uncalibrated cold-start forecasts from triggering premature relocations while ensuring lead-5 warm-up steps (`20..24`) are never miscounted as false alarms.

---

## D7 — Disciplined Finals Scope: Deferring Stage 3 Residual PPO & NYC Taxi Replay (2026-12-05)
- **Status:** FROZEN
- **Decision:** Formally defer **Stage 3 Residual PPO** (gated stretch) and **NYC Taxi replay** (optional external dataset) out of the Finals deliverable as a deliberate scope, schedule, and runtime-stability decision. All Finals engineering is concentrated on locked 30-seed Stage 1–2 evaluation (`TEST_SEEDS = 1000..1029`), controlled common-router ablations (`ProportionalMCF`, `Fixed-H0..H5`, `CUSUMReset`), adversarial stress testing (`Seeds 2000..2014`), and a deterministic 100% offline FastAPI Mission-Control demo.
- **Rationale:** Disciplined engineering scope protects the mathematical interpretability, exact integer conservation, and real-time latency (1.61 ms p95 at N=8, scaling to 30.5 ms p95 at N=100) of the Stage 1–2 pipeline, avoiding late-schedule RL training variance or ad-hoc external data-cleaning artifacts that would dilute causal attribution between the Trust Gate and OR-Tools MCF routing.

---

## D8 — Frozen-Core Provenance Across `52d3ff1` and `1b4f55a` Result Artifacts (2026-12-09)
- **Status:** FROZEN
- **Decision:** Core simulation, forecasting, trust-gating, allocation, and evaluation modules (`src/horizon_mcf/{contracts.py,simulator/,forecasting/,allocator/,runner/}`) remain strictly frozen at commit `52d3ff1`. Locked long-run and supplementary CSV artifacts (`experiments/results/finals_long_run_30seed/raw_episodes.csv`, `scalability/scalability_results.csv`, and `stress_analysis/stress_results.csv`) stamped `git_commit=1b4f55a` were executed on a post-freeze UI branch whose diff against `52d3ff1` across all core modules is completely empty (`git diff --exit-code 52d3ff1..1b4f55a -- src/horizon_mcf/contracts.py src/horizon_mcf/simulator src/horizon_mcf/forecasting src/horizon_mcf/allocator src/horizon_mcf/runner`).
- **Rationale:** Explicitly records byte-identical frozen-core provenance for every locked CSV consumed by the offline Benchmark Evidence suite without re-running or altering pre-registered test outputs.

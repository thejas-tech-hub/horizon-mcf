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
- **Decision:** Target shares are formed via the convex combination $\text{share} = 0.2 \cdot p + 0.8 \cdot q$ (where $p$ is the uniform/fair baseline distribution and $q$ is the urgency/demand-weighted distribution), converted to integer fleet targets using largest-remainder rounding. In all documentation, code comments, and presentations, this must be described accurately as a **continuous pre-rounding 20% fairness floor**, **not** a strict post-rounding integer floor.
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

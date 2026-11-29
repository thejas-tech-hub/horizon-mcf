# State Contract & Discrete-Time Lifecycle

This document is the authoritative specification for simulation dynamics, units, and observation boundaries in `horizon-mcf`. All Python types referenced below live in [`src/horizon_mcf/contracts.py`](../src/horizon_mcf/contracts.py).

## 1. Discrete-Time Lifecycle (6-Step Order)

Let $N$ be the number of zones ($i, u, v \in \{0, \dots, N-1\}$), $V$ be the fixed total fleet size (`total_vehicles`), and $c > 0$ be per-vehicle service capacity (`capacity_c`). Each discrete time step $t \in \{0, 1, \dots, T-1\}$ executes in the **exact** six-step order below:

### Step 1 — Arrivals
All active transit batches whose remaining travel time has reached $\text{eta} = 0$ (after Step 6 of step $t - 1$) arrive at their destination zones and are removed from `in_transit`:

$$
I_v^{\text{start}}(t) = I_v^{\text{post}}(t-1) + \sum_{\substack{b \in \mathcal{B}(t-1) \\ b.\text{dest} = v,\; b.\text{eta} = 0}} b.\text{count}
$$

At $t = 0$, $\mathcal{B}(-1) = \emptyset$ and $I^{\text{start}}(0)$ is the initial idle vehicle distribution satisfying $\sum_i I_i^{\text{start}}(0) = V$. After Step 1 completes, every remaining batch in `in_transit` has $\text{eta} \ge 1$.

### Step 2 — Demand Observation
The active `DemandGenerator` produces ground-truth demand $d^{\text{true}}(t) \in \mathbb{R}_{\ge 0}^N$ and noisy observed demand $d^{\text{obs}}(t) \in \mathbb{R}_{\ge 0}^N$.

The simulator constructs:
- `FleetObservation` with `step=t`, `observed_demand` $= d^{\text{obs}}(t)$, `queues` $= q(t)$, `idle_vehicles` $= I^{\text{start}}(t)$, remaining `in_transit` batches (all $\text{eta} \ge 1$), and `transit_matrix` $\tau \in \mathbb{Z}_{\ge 0}^{N \times N}$ ($\tau_{ii} = 0$).
- `FleetState` wrapping `FleetObservation` plus `true_demand` $= d^{\text{true}}(t)$ for evaluation/metrics only.

### Step 3 — Decide
The controller receives **only** `obs = state.to_observation()` (never `true_demand`):

1. **Stage 1 (`Stage1Planner.plan(obs)`):** updates per-zone RLS forecasters, trust gates, and ACI buffers, returning `Stage1Output` with `continuous_targets` $\in \mathbb{R}_{\ge 0}^N$.
2. **Stage 2 (`Stage2Dispatcher.dispatch(obs, continuous_targets)`):** solves the static-step min-cost flow problem to produce `DispatchAction(flows=F)` with $F \in \mathbb{Z}_{\ge 0}^{N \times N}$.

`DispatchAction.validate_against(obs)` enforces exact row-sum conservation:

$$
\sum_{v=0}^{N-1} F_{u,v} = I_u^{\text{start}}(t) \quad \forall u \in \{0, \dots, N-1\}
$$

### Step 4 — Departures
Vehicles are split between staying local and relocating:

- **Stay idle:** diagonal entries $F_{u,u}$ remain available to serve demand at zone $u$:
  $$I_u^{\text{post}}(t) = F_{u,u}$$
- **Depart:** every off-diagonal flow $F_{u,v} > 0$ ($u \ne v$) spawns a new `TransitBatch`:
  $$\text{origin} = u, \quad \text{dest} = v, \quad \text{count} = F_{u,v}, \quad \text{eta} = \tau_{u,v} + \delta_{u,v}(t)$$
  where $\tau_{u,v} = \text{transit\_matrix}[u, v] \ge 1$ is nominal travel time and $\delta_{u,v}(t) \in \mathbb{Z}_{\ge 0}$ is any scenario-specific congestion/delay ($\delta = 0$ under nominal conditions).

Vehicle conservation holds identically across idle and in-transit pools:

$$
\sum_{u=0}^{N-1} I_u^{\text{post}}(t) + \sum_{b \in \mathcal{B}^{\text{active}}(t)} b.\text{count} = V
$$

### Step 5 — Service & Queue Update
Remaining idle vehicles at zone $i$ serve pending queue plus ground-truth arriving demand up to capacity $c \cdot I_i^{\text{post}}(t)$:

$$
s_i(t) = \min\!\Big(q_i(t) + d_i^{\text{true}}(t),\; c \cdot I_i^{\text{post}}(t)\Big)
$$

Unserved requests carry over into the next step's queue:

$$
q_i(t + 1) = q_i(t) + d_i^{\text{true}}(t) - s_i(t) \ge 0
$$

Vehicles that serve local demand at zone $i$ remain stationed at zone $i$ for the next step (they do not disappear from $I_i^{\text{post}}(t)$). Evaluation metrics (`StepMetrics`) are computed here using $d^{\text{true}}(t)$, $s(t)$, and $q(t+1)$.

### Step 6 — Transit Tick
Decrement `eta` by $1$ for every active transit batch (including batches departed in Step 4):

$$
b.\text{eta} \leftarrow b.\text{eta} - 1 \quad \forall b \in \mathcal{B}^{\text{active}}(t)
$$

Because this tick runs after Step 4, a 1-step trip dispatched at step $t$ ($\tau_{u,v} + \delta = 1$) decrements to $\text{eta} = 0$ at the end of step $t$ and arrives in Step 1 of step $t + 1$. Note that $\text{eta} = 0$ exists only transiently inside the simulator between Step 6 and Step 1 of the next step; every `TransitBatch` exposed inside `FleetObservation` always satisfies $\text{eta} \ge 1$.

---

## 2. Units & Parameter Ranges

| Quantity | Contract Field | Type / Shape | Units | Range / Convention |
|---|---|---|---|---|
| Observed demand | `observed_demand` | `float64`, `(N,)` | requests / step | $\ge 0$ |
| Ground-truth demand | `true_demand` | `float64`, `(N,)` | requests / step | $\ge 0$ (evaluation only) |
| Backlog queue | `queues` | `float64`, `(N,)` | requests | $\ge 0$ |
| Vehicle service capacity | `capacity_c` | `float` | requests / vehicle / step | $> 0$ |
| Idle vehicles | `idle_vehicles` | `int64`, `(N,)` | vehicles | $\ge 0$ |
| Total fleet | `total_vehicles` | `int` | vehicles | Constant across episode |
| Dispatch flows | `flows` | `int64`, `(N, N)` | vehicles | $\ge 0$, row sums $= I^{\text{start}}$ |
| Max forecast horizon | $H_{\max}$ (`forecasts.shape[0]`) | `int` | steps | Default $H_{\max} = 5$ |
| Trusted horizon | `trusted_horizon` | `int` | steps | $0 \le H_i \le H_{\max}$ |
| Nominal transit time | `transit_matrix` | `int64`, `(N, N)` | steps | $1\text{..}4$ off-diagonal; $0$ on diagonal |
| Remaining travel time | `TransitBatch.eta` | `int` | steps | $\ge 1$ in `FleetObservation` |
| Compute latency | `solver_latency_ms`, `decision_latency_ms` | `float` | milliseconds (ms) | $\ge 0$ |

---

## 3. PettingZoo `ParallelEnv` Mapping

The multi-agent simulator implements the PettingZoo `ParallelEnv` API while keeping `FleetObservation` as the canonical shared contract:

- **Agents:** Each zone is an agent with ID `"zone_0"`, `"zone_1"`, ..., `"zone_{N-1}"` (`possible_agents = [f"zone_{i}" for i in range(N)]`).
- **Observations:** `reset()` and `step()` return per-zone observation dictionaries keyed by agent ID, derived strictly from `FleetObservation` (never `true_demand`). The environment also exposes the current `FleetObservation` snapshot so centralized or two-stage controllers (HORIZON-MCF and baselines) can consume `FleetObservation` directly without duplicating state logic.
- **Actions:** Each agent `"zone_u"` submits a length-$N$ non-negative integer dispatch vector corresponding to row $u$ of `DispatchAction.flows` (summing to `idle_vehicles[u]`). Stacking rows $u = 0, \dots, N-1$ yields `DispatchAction.flows`, which is validated with `DispatchAction.validate_against(obs)` before Step 4 executes.
- **Evaluation & Infos:** `FleetState` (including `true_demand`) and `StepMetrics` remain strictly on the simulator/runner side (surfaced in `infos` for logging, never consumed by any policy).

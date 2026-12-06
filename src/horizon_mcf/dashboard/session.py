"""Paired, deterministic live-demo session for the HORIZON-MCF dashboard.

Pure Python (no Streamlit). Two ``FleetEnv`` instances run in lockstep on the
same seed and scenario: one driven by HORIZON-MCF (``HorizonStage1Planner`` +
``MinCostFlowDispatcher``), one by a selectable baseline. Each env owns its own
demand generator, but both read one shared :class:`ShockOverlay`, so every
injected shock or spike changes the Poisson rates of both envs identically and
their demand streams (keyed by seed and step) stay equal.

Without injections the demand stream reproduces the benchmark scenario env
(``ScenarioSpec.env_factory``) bit-for-bit, so live traces match the locked CSVs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable

import numpy as np

from horizon_mcf.allocator.mcf import MinCostFlowDispatcher
from horizon_mcf.contracts import BaseAllocator, Stage1Output
from horizon_mcf.forecasting.ablations import CUSUMResetPlanner
from horizon_mcf.forecasting.targets import HorizonStage1Planner
from horizon_mcf.runner.loop import HorizonMCFController, _extract_aci_empirical_coverage
from horizon_mcf.simulator.baselines import ProportionalGreedyAllocator, ProportionalMCFAllocator
from horizon_mcf.simulator.env import FleetEnv
from horizon_mcf.simulator.scenarios import ScenarioSpec, get_benchmark_scenarios

__all__ = [
    "SCENARIO_CHOICES",
    "BASELINE_CHOICES",
    "ShockEvent",
    "ShockOverlay",
    "LiveDemoSession",
]

SCENARIO_CHOICES = ("shock", "shock_in_drift", "drift", "false_alarm", "stable")
_MAX_ETA = 4

# Same constructions as scripts/run_benchmarks.py.
BASELINE_CHOICES: dict[str, Callable[[], BaseAllocator]] = {
    "Fixed-H5": lambda: HorizonMCFController(
        HorizonStage1Planner(forced_horizon=5), MinCostFlowDispatcher()
    ),
    "Fixed-H0": lambda: HorizonMCFController(
        HorizonStage1Planner(forced_horizon=0), MinCostFlowDispatcher()
    ),
    "CUSUMReset": lambda: HorizonMCFController(CUSUMResetPlanner(), MinCostFlowDispatcher()),
    "ProportionalMCF": ProportionalMCFAllocator,
    "ProportionalGreedy": ProportionalGreedyAllocator,
}


@dataclass(frozen=True)
class ShockEvent:
    """An interactive demand injection. ``start_step`` is the first affected step."""

    kind: str  # "persistent" or "spike"
    zone: int
    factor: float
    start_step: int


@dataclass
class ShockOverlay:
    """Multiplicative rate overlay shared by both paired demand generators."""

    events: list[ShockEvent] = field(default_factory=list)

    def multipliers(self, step: int, num_zones: int) -> np.ndarray:
        mult = np.ones(num_zones, dtype=np.float64)
        for ev in self.events:
            if (ev.kind == "persistent" and step >= ev.start_step) or (
                ev.kind == "spike" and step == ev.start_step
            ):
                mult[ev.zone] *= ev.factor
        return mult


class _OverlayScheduledDemand:
    """``_ScheduledPoissonDemand`` (simulator/scenarios.py) plus the shock overlay.

    Mirrors its RNG streams and 0.25 observation noise exactly; only the rates
    are multiplied by the overlay, so with no events the draws are identical.
    """

    def __init__(self, spec: ScenarioSpec, overlay: ShockOverlay) -> None:
        self._spec = spec
        self._overlay = overlay

    def rates(self, step: int) -> np.ndarray:
        table = self._spec._rates  # read-only rate schedule shared with the oracle
        base = table[:, min(step, table.shape[1] - 1)]
        return base * self._overlay.multipliers(step, base.size)

    def reset(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self._noise_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0,)))

    def sample(self, step: int) -> tuple[np.ndarray, np.ndarray]:
        rates = self.rates(step)
        true_demand = self._rng.poisson(rates).astype(np.float64)
        noise = self._noise_rng.normal(scale=0.25, size=rates.shape)
        return true_demand, np.maximum(true_demand + noise, 0.0)


def _gate_arrays(out: Stage1Output) -> dict[str, np.ndarray]:
    snaps = out.zone_snapshots
    return {
        "forecasts": np.stack([s.forecasts for s in snaps]),
        "normalized_errors": np.stack([s.normalized_errors for s in snaps]),
        "thresholds": np.stack([s.thresholds for s in snaps]),
        "trusted_leads": np.stack([s.trusted_leads for s in snaps]),
        "window_frozen": np.array([s.window_frozen for s in snaps], dtype=bool),
        "steps_frozen": np.array([s.steps_frozen for s in snaps], dtype=np.int64),
        "aci_buffer": np.array([s.aci_buffer for s in snaps], dtype=np.float64),
    }


class LiveDemoSession:
    """HORIZON-MCF vs. one baseline on paired envs with interactive shock injection."""

    SIDES = ("horizon", "baseline")

    def __init__(
        self, scenario: str = "shock", baseline: str = "Fixed-H5", seed: int = 42
    ) -> None:
        self._specs = get_benchmark_scenarios()
        self.reset(scenario=scenario, baseline=baseline, seed=seed)

    # ------------------------------------------------------------------ setup
    def reset(
        self,
        scenario: str | None = None,
        baseline: str | None = None,
        seed: int | None = None,
    ) -> None:
        """Rebuild both envs and controllers; clears history and injected shocks."""
        scenario = scenario if scenario is not None else self.scenario
        baseline = baseline if baseline is not None else self.baseline
        seed = int(seed) if seed is not None else self.seed
        if scenario not in SCENARIO_CHOICES:
            raise ValueError(f"Unknown scenario {scenario!r}; choose from {SCENARIO_CHOICES}")
        if baseline not in BASELINE_CHOICES:
            raise ValueError(f"Unknown baseline {baseline!r}; choose from {tuple(BASELINE_CHOICES)}")

        self.scenario, self.baseline, self.seed = scenario, baseline, seed
        self.spec = self._specs[scenario]
        self.overlay = ShockOverlay()
        self.history: list[dict[str, Any]] = []
        self.controllers: dict[str, BaseAllocator] = {
            "horizon": HorizonMCFController(HorizonStage1Planner(), MinCostFlowDispatcher()),
            "baseline": BASELINE_CHOICES[baseline](),
        }
        self.generators: dict[str, _OverlayScheduledDemand] = {}
        self.envs: dict[str, FleetEnv] = {}
        for side in self.SIDES:
            gen = _OverlayScheduledDemand(self.spec, self.overlay)
            env = FleetEnv(
                num_zones=self.spec.num_zones,
                total_vehicles=self.spec.total_vehicles,
                capacity_c=self.spec.capacity_c,
                max_cycles=self.spec.steps,
                demand_generator=gen,
                transit_delay_probability=self.spec.transit_delay_probability,
            )
            env.reset(seed=seed)
            self.controllers[side].reset()
            self.generators[side], self.envs[side] = gen, env

    # --------------------------------------------------------------- queries
    @property
    def num_zones(self) -> int:
        return int(self.spec.num_zones)

    @property
    def h_max(self) -> int:
        return int(self.controllers["horizon"].stage1.H_max)

    @property
    def warmup_steps(self) -> int:
        """Steps before the gate can trust every lead (``warmup_steps + H_max``)."""
        return int(self.controllers["horizon"].stage1.warmup_steps) + self.h_max

    @property
    def current_step(self) -> int:
        """Step of the next decision (pre-dispatch snapshot)."""
        return int(self.envs["horizon"].observation.step)

    @property
    def done(self) -> bool:
        return not self.envs["horizon"].agents

    @property
    def events(self) -> tuple[ShockEvent, ...]:
        return tuple(self.overlay.events)

    def effective_rates(self, step: int) -> np.ndarray:
        """Poisson means used at ``step`` (scenario schedule x injected overlay)."""
        return self.generators["horizon"].rates(step)

    # ------------------------------------------------------------- injection
    def _inject(self, kind: str, zone: int, factor: float) -> ShockEvent:
        if not 0 <= int(zone) < self.num_zones:
            raise ValueError(f"zone must be in [0, {self.num_zones}), got {zone!r}")
        if not np.isfinite(factor) or factor <= 0.0:
            raise ValueError(f"factor must be finite and > 0, got {factor!r}")
        # Current step's demand is already sampled; the next sampled step is the first affected.
        ev = ShockEvent(kind, int(zone), float(factor), self.current_step + 1)
        self.overlay.events.append(ev)
        return ev

    def inject_persistent_shock(self, zone: int = 0, factor: float = 5.0) -> ShockEvent:
        """Multiply ``zone``'s rate by ``factor`` from the next step onward, in both envs."""
        return self._inject("persistent", zone, factor)

    def inject_one_step_spike(self, zone: int = 0, factor: float = 4.0) -> ShockEvent:
        """Multiply ``zone``'s rate by ``factor`` for the next step only, in both envs."""
        return self._inject("spike", zone, factor)

    # -------------------------------------------------------------- stepping
    def _step_side(self, side: str) -> dict[str, Any]:
        env, ctrl = self.envs[side], self.controllers[side]
        state = env.current_state
        obs = state.observation

        t0 = time.perf_counter()
        action = ctrl.act(obs)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        latency_ms = (
            float(ctrl.last_decision_latency_ms) if isinstance(ctrl, HorizonMCFController) else wall_ms
        )
        stage1_out = getattr(ctrl, "last_stage1_output", None)
        stage1 = getattr(ctrl, "stage1", None)

        arrivals = np.zeros((self.num_zones, _MAX_ETA), dtype=np.int64)
        for b in obs.in_transit:
            arrivals[b.dest, b.eta - 1] += b.count
        flows = np.asarray(action.flows, dtype=np.int64)
        off_diag = [
            (int(u), int(v), int(flows[u, v]), int(obs.transit_matrix[u, v]))
            for u, v in zip(*np.nonzero(flows))
            if u != v
        ]

        _, metrics = env.step_dispatch(action)

        rec: dict[str, Any] = {
            "true_demand": np.array(state.true_demand),
            "observed_demand": np.array(obs.observed_demand),
            "queue": np.array(obs.queues),
            "idle": np.array(obs.idle_vehicles),
            "in_transit_total": int(sum(b.count for b in obs.in_transit)),
            "arrivals_by_eta": arrivals,
            "flows": flows,
            "active_flows": off_diag,
            # MCF meets every integer target exactly, so column sums are the Stage 2 targets.
            "int_targets": flows.sum(axis=0),
            "continuous_targets": None,
            "trusted_horizons": None,
            "gate": None,
            "requests_arrived": float(metrics.requests_arrived),
            "requests_served": float(metrics.requests_served),
            "fulfilment_rate": float(metrics.fulfilment_rate),
            "total_queue": float(metrics.total_queue),
            "jains_index": float(metrics.jains_index),
            "aci_coverage": _extract_aci_empirical_coverage(stage1),
            "latency_ms": latency_ms,
        }
        if isinstance(stage1_out, Stage1Output):
            rec["continuous_targets"] = np.array(stage1_out.continuous_targets)
            rec["trusted_horizons"] = np.array(stage1_out.trusted_horizons)
            rec["gate"] = _gate_arrays(stage1_out)
        return rec

    def step(self, n: int = 1) -> int:
        """Advance both envs ``n`` decisions in lockstep; stops at episode end. Returns steps run."""
        ran = 0
        for _ in range(max(0, int(n))):
            if self.done:
                break
            t = self.current_step
            rec: dict[str, Any] = {"step": t, "rates": self.effective_rates(t)}
            for side in self.SIDES:
                rec[side] = self._step_side(side)
            self.history.append(rec)
            ran += 1
        return ran

    def run_to_shock(self) -> int:
        """Step to the scenario's scheduled shock (or to gate warm-up end if none)."""
        target = self.spec.shock_step if self.spec.shock_step is not None else self.warmup_steps
        return self.step(max(0, target - self.current_step))

    # ----------------------------------------------------------- aggregates
    def series(self, side: str, key: str) -> np.ndarray:
        """Per-step scalar series for ``side`` (float array, NaN where missing)."""
        return np.array([float(r[side][key]) for r in self.history], dtype=np.float64)

    def zone_series(self, side: str, key: str, zone: int) -> np.ndarray:
        return np.array([float(r[side][key][zone]) for r in self.history], dtype=np.float64)

    def gate_series(self, key: str, zone: int) -> np.ndarray:
        """HORIZON-MCF gate field for ``zone`` over time: shape (T,) or (T, H_max)."""
        return np.array([r["horizon"]["gate"][key][zone] for r in self.history])

    def summary(self, side: str) -> dict[str, float]:
        """Live KPIs; NaN where a value does not exist for this controller."""
        nan = float("nan")
        if not self.history:
            return dict.fromkeys(
                ("fulfilment", "jains_index", "aci_coverage", "open_queue",
                 "mean_active_h", "p95_latency_ms", "idle", "total_vehicles"), nan
            )
        last = self.history[-1][side]
        arrived = float(self.series(side, "requests_arrived").sum())
        served = float(self.series(side, "requests_served").sum())
        th = last["trusted_horizons"]
        env = self.envs[side]
        return {
            # Cumulative served / arrived, as run_episode's overall_fulfilment.
            "fulfilment": served / arrived if arrived > 0 else 1.0,
            "jains_index": float(np.mean(self.series(side, "jains_index"))),
            "aci_coverage": float(last["aci_coverage"]),
            "open_queue": float(env.observation.queues.sum()),
            "mean_active_h": float(np.mean(th)) if th is not None else nan,
            "p95_latency_ms": float(np.percentile(self.series(side, "latency_ms"), 95)),
            "idle": float(env.observation.idle_vehicles.sum()),
            "total_vehicles": float(self.spec.total_vehicles),
        }

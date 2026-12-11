"""Paired, deterministic live-demo session for the HORIZON-MCF Finals prototype.

Pure Python (zero web/UI dependencies). Two ``FleetEnv`` instances run in lockstep
on the same seed and scenario: one driven by ``HORIZON-MCF`` (``HorizonStage1Planner``
+ ``MinCostFlowDispatcher``), and one by a selectable baseline. Each environment
owns its own demand generator, and both generators read one shared :class:`ShockOverlay`,
so every scheduled regime shift or live injected shock/spike changes Poisson rates
identically and produces bit-for-bit identical ``true_demand`` and ``observed_demand``.

Without interactive injections, the demand stream reproduces ``ScenarioSpec.env_factory``
bit-for-bit, matching the locked Finals evaluation trajectories.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable

import numpy as np

from horizon_mcf.allocator.mcf import MinCostFlowDispatcher
from horizon_mcf.contracts import BaseAllocator, Stage1Output
from horizon_mcf.forecasting.ablations import CUSUMResetPlanner
from horizon_mcf.forecasting.targets import HorizonStage1Planner
from horizon_mcf.forecasting.trust_gate import ZoneTrustGate
from horizon_mcf.runner.loop import HorizonMCFController, _extract_aci_empirical_coverage
from horizon_mcf.simulator.baselines import ProportionalGreedyAllocator, ProportionalMCFAllocator
from horizon_mcf.simulator.env import FleetEnv
from horizon_mcf.simulator.scenarios import ScenarioSpec, get_benchmark_scenarios

__all__ = [
    "SCENARIO_CHOICES",
    "BASELINE_CHOICES",
    "DEMO_PRESETS",
    "ShockEvent",
    "ShockOverlay",
    "LiveDemoSession",
]

SCENARIO_CHOICES = ("shock", "shock_in_drift", "drift", "false_alarm", "stable")
_MAX_ETA = 4
_DEFAULT_GATES = ZoneTrustGate()
_DEFAULT_FREEZE_TIMEOUT = _DEFAULT_GATES.freeze_timeout
_DEFAULT_RECOVERY_STEPS = _DEFAULT_GATES.recovery_steps
_DEFAULT_TRIP_FACTOR = _DEFAULT_GATES.instant_trip_factor

# Same controller constructions as scripts/run_benchmarks.py.
BASELINE_CHOICES: dict[str, Callable[[], BaseAllocator]] = {
    "ProportionalGreedy": ProportionalGreedyAllocator,
    "Fixed-H0": lambda: HorizonMCFController(
        HorizonStage1Planner(forced_horizon=0), MinCostFlowDispatcher()
    ),
    "CUSUMReset": lambda: HorizonMCFController(CUSUMResetPlanner(), MinCostFlowDispatcher()),
    "ProportionalMCF": ProportionalMCFAllocator,
    "Fixed-H5": lambda: HorizonMCFController(
        HorizonStage1Planner(forced_horizon=5), MinCostFlowDispatcher()
    ),
}

# Pre-configured 1-click Finals stage moments: (scenario, seed, target_step).
DEMO_PRESETS: dict[str, tuple[str, int, int]] = {
    "calm": ("shock", 42, 45),
    "shock_demo": ("shock", 42, 165),
    "spike_demo": ("false_alarm", 42, 104),
}

_PRESET_ALIASES: dict[str, str] = {
    "shock_live": "shock_demo",
    "outlier_honest": "spike_demo",
}

# Guided 4-beat story entry points: (scenario, seed, target_step).
_STORY_PRESETS: dict[str, tuple[str, int, int]] = {
    "story_calm": ("shock", 42, 45),
    "story_shock": ("shock", 42, 148),
    "story_reroute": ("shock", 42, 152),
    "story_spike": ("false_alarm", 42, 100),
}

_PHASE_LABELS: dict[str, str] = {
    "calm": "Calm Steady-State",
    "shock_onset": "5× Shock Onset",
    "shock_impact": "5× Demand Shock",
    "persistent_stabilization": "Sustained 5× Shock",
    "drift": "Spatial Drift",
    "drift_pre": "Pre-Shock Drift",
    "drift_post": "Post-Shock Drift",
    "recovery": "Post-Shock Recovery",
    "outlier_1": "1-Step Outlier Spike",
    "between_outliers": "Post-Spike Steady",
    "outlier_2": "1-Step Outlier Spike",
    "post_outliers": "Post-Spike Steady",
}


def _clean_float(val: float | int | np.floating[Any], default: float = 0.0) -> float:
    f = float(val)
    return f if math.isfinite(f) else float(default)


def _vans(count: int) -> str:
    n = int(count)
    return "1 van" if n == 1 else f"{n} vans"


def _fleet_load_tone(pct: float) -> str:
    if pct < 75.0:
        return "emerald"
    if pct <= 95.0:
        return "amber"
    return "crimson"


def _format_zone_ranges(zone_ids: list[int]) -> str:
    if not zone_ids:
        return "no zones"
    ordered = sorted(set(int(z) for z in zone_ids))
    parts: list[str] = []
    start = prev = ordered[0]
    for z in ordered[1:]:
        if z == prev + 1:
            prev = z
        else:
            parts.append(f"Z{start}" if start == prev else f"Z{start}–Z{prev}")
            start = prev = z
    parts.append(f"Z{start}" if start == prev else f"Z{start}–Z{prev}")
    return ", ".join(parts)


@dataclass(frozen=True)
class ShockEvent:
    """An interactive demand injection. ``start_step`` is the first affected step."""

    kind: str  # "persistent" or "spike"
    zone: int
    factor: float
    start_step: int


@dataclass
class ShockOverlay:
    """Multiplicative rate overlay shared by both paired demand generators.

    Persistent shocks on the same zone cap/replace via ``max`` rather than
    multiplying together, preventing accidental ``5x * 5x = 25x`` runaway loads
    from repeated button clicks.
    """

    events: list[ShockEvent] = field(default_factory=list)

    def split_multipliers(self, step: int, num_zones: int) -> tuple[np.ndarray, np.ndarray]:
        persistent = np.ones(num_zones, dtype=np.float64)
        spike = np.ones(num_zones, dtype=np.float64)
        for ev in self.events:
            if ev.kind == "persistent" and step >= ev.start_step:
                persistent[ev.zone] = max(persistent[ev.zone], ev.factor)
            elif ev.kind == "spike" and step == ev.start_step:
                spike[ev.zone] = max(spike[ev.zone], ev.factor)
        return persistent, spike

    def multipliers(self, step: int, num_zones: int) -> np.ndarray:
        persistent, spike = self.split_multipliers(step, num_zones)
        return persistent * spike


class _OverlayScheduledDemand:
    """``_ScheduledPoissonDemand`` (simulator/scenarios.py) plus the shock overlay.

    Mirrors its RNG streams and 0.25 observation noise exactly; only the rates
    are multiplied by the overlay, so with no events the draws are identical.
    When a zone already has a scheduled 5x scenario shock active at ``step``,
    persistent manual shocks cap against that 5x jump instead of stacking to 25x.
    """

    def __init__(self, spec: ScenarioSpec, overlay: ShockOverlay) -> None:
        self._spec = spec
        self._overlay = overlay

    def rates(self, step: int) -> np.ndarray:
        table = self._spec._rates  # read-only rate schedule shared with the oracle
        base = table[:, min(step, table.shape[1] - 1)].copy()
        persistent, spike = self._overlay.split_multipliers(step, base.size)
        # Drift alone never exceeds 1.3x base_rates; >2.0x indicates an active 5x scenario shock.
        already_shocked = base > (2.0 * self._spec.base_rates)
        eff_persistent = np.where(
            already_shocked & (persistent > 1.0),
            np.maximum(1.0, persistent / 5.0),
            persistent,
        )
        return base * eff_persistent * spike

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
    """HORIZON-MCF vs. one selectable lockstep baseline with live shock injection."""

    SIDES = ("horizon", "baseline")

    def __init__(
        self,
        scenario: str = "shock",
        baseline: str = "ProportionalGreedy",
        seed: int = 42,
        *,
        prestep: int = 0,
        focus_zone: int = 0,
    ) -> None:
        self._specs = get_benchmark_scenarios()
        self.focus_zone = 0
        self.reset(scenario=scenario, baseline=baseline, seed=seed, prestep=prestep)
        self.set_focus_zone(focus_zone)

    # ------------------------------------------------------------------ setup
    def calm_prestep_limit(self, requested: int = 45) -> int:
        """Clamp ``requested`` pre-steps safely before any scheduled shock or episode end."""
        req = max(0, int(requested))
        cap = int(self.spec.steps)
        if self.spec.shock_step is not None:
            cap = min(cap, max(0, int(self.spec.shock_step) - 1))
        return min(req, cap)

    def set_focus_zone(self, zone: int) -> int:
        """Set and validate the active Focus Zone index."""
        z = int(zone)
        if not 0 <= z < self.num_zones:
            raise ValueError(f"focus_zone must be in [0, {self.num_zones}), got {zone!r}")
        self.focus_zone = z
        return z

    def reset(
        self,
        scenario: str | None = None,
        baseline: str | None = None,
        seed: int | None = None,
        *,
        prestep: int = 0,
    ) -> None:
        """Rebuild both envs and controllers; clears history and injected shocks."""
        scenario = scenario if scenario is not None else self.scenario
        baseline = baseline if baseline is not None else self.baseline
        seed = int(seed) if seed is not None else self.seed
        if scenario not in SCENARIO_CHOICES:
            raise ValueError(f"Unknown scenario {scenario!r}; choose from {SCENARIO_CHOICES}")
        if baseline not in BASELINE_CHOICES:
            raise ValueError(
                f"Unknown baseline {baseline!r}; choose from {tuple(BASELINE_CHOICES)}"
            )

        self.scenario, self.baseline, self.seed = scenario, baseline, seed
        self.spec = self._specs[scenario]
        if not 0 <= getattr(self, "focus_zone", 0) < self.spec.num_zones:
            self.focus_zone = 0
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

        if prestep > 0:
            self.step(self.calm_prestep_limit(prestep))

    def reconfigure_baseline(self, baseline: str) -> None:
        """Switch rival controller while replaying the exact current step and shocks."""
        if baseline not in BASELINE_CHOICES:
            raise ValueError(
                f"Unknown baseline {baseline!r}; choose from {tuple(BASELINE_CHOICES)}"
            )
        saved_steps = len(self.history)
        saved_events = list(self.overlay.events)
        saved_focus = self.focus_zone
        self.reset(scenario=self.scenario, baseline=baseline, seed=self.seed, prestep=0)
        self.focus_zone = saved_focus
        self.overlay.events.extend(saved_events)
        if saved_steps > 0:
            self.step(saved_steps)

    def jump_to_preset(self, preset: str, *, playback: bool = False) -> None:
        """Jump to a Finals demo preset ('calm', 'shock_demo', 'spike_demo') or guided story beat.

        When ``preset == 'shock_demo'`` and ``playback=True``, jumps to ``t = 147``
        (3 steps before the ``t = 150`` shock). When ``preset == 'spike_demo'`` and
        ``playback=True``, jumps to ``t = 100`` so live UI playback steps across the
        1-step outlier burst in real time.
        """
        if preset in _STORY_PRESETS:
            scen, preset_seed, target_step = _STORY_PRESETS[preset]
            self.focus_zone = 0
            self.reset(scenario=scen, baseline=self.baseline, seed=preset_seed, prestep=0)
            self.step(target_step)
            return

        canonical = _PRESET_ALIASES.get(preset, preset)
        if canonical not in DEMO_PRESETS:
            raise ValueError(f"Unknown preset {preset!r}; choose from {tuple(DEMO_PRESETS)}")
        scen, preset_seed, target_step = DEMO_PRESETS[canonical]
        if canonical == "shock_demo" and playback:
            target_step = 147
        elif canonical == "spike_demo" and playback:
            target_step = 100
        self.focus_zone = 0
        self.reset(scenario=scen, baseline=self.baseline, seed=preset_seed, prestep=0)
        self.step(target_step)

    # Alias for backward compatibility
    jump_to_demo_preset = jump_to_preset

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
    def freeze_timeout(self) -> int:
        """Maximum calibration window freeze duration in steps."""
        gate = getattr(self.controllers["horizon"].stage1, "_gate", None)
        zones = getattr(gate, "zones", None)
        if zones:
            return int(zones[0].freeze_timeout)
        return int(_DEFAULT_FREEZE_TIMEOUT)

    @property
    def _recovery_steps(self) -> int:
        gate = getattr(self.controllers["horizon"].stage1, "_gate", None)
        zones = getattr(gate, "zones", None)
        if zones:
            return int(zones[0].recovery_steps)
        return int(_DEFAULT_RECOVERY_STEPS)

    @property
    def _instant_trip_factor(self) -> float:
        gate = getattr(self.controllers["horizon"].stage1, "_gate", None)
        zones = getattr(gate, "zones", None)
        if zones:
            return float(zones[0].instant_trip_factor)
        return float(_DEFAULT_TRIP_FACTOR)

    @property
    def current_step(self) -> int:
        """Step of the next decision (equals count of executed steps)."""
        return int(self.envs["horizon"].observation.step)

    @property
    def current_phase(self) -> str:
        """Scenario phase covering the latest executed step (or step 0 before stepping)."""
        probe = self.history[-1]["step"] if self.history else 0
        for phase in self.spec.phases:
            if phase.start_step <= probe < phase.end_step:
                return phase.name
        return self.spec.phases[-1].name if self.spec.phases else "calm"

    @property
    def done(self) -> bool:
        return not self.envs["horizon"].agents

    @property
    def events(self) -> tuple[ShockEvent, ...]:
        return tuple(self.overlay.events)

    def effective_rates(self, step: int) -> np.ndarray:
        """Poisson means used at ``step`` (scenario schedule * injected overlay)."""
        return self.generators["horizon"].rates(step)

    # ------------------------------------------------------------- injection
    def _inject(self, kind: str, zone: int, factor: float) -> ShockEvent:
        z = int(zone)
        if not 0 <= z < self.num_zones:
            raise ValueError(f"zone must be in [0, {self.num_zones}), got {zone!r}")
        if not np.isfinite(factor) or factor <= 0.0:
            raise ValueError(f"factor must be finite and > 0, got {factor!r}")
        f_val = float(factor)
        next_step = self.current_step + 1
        # Deduplicate redundant persistent shocks on a zone already shocked at >= factor.
        if kind == "persistent":
            for existing in reversed(self.overlay.events):
                if (
                    existing.kind == "persistent"
                    and existing.zone == z
                    and existing.start_step <= next_step
                    and existing.factor >= f_val
                ):
                    return existing
        # Current step's demand is already sampled; the next sampled step is the first affected.
        ev = ShockEvent(kind, z, f_val, next_step)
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

        pre_window_counts: np.ndarray | None = None
        if side == "horizon":
            stage1_pre = getattr(ctrl, "stage1", None)
            gate_pre = getattr(stage1_pre, "_gate", None)
            zones_pre = getattr(gate_pre, "zones", None)
            if zones_pre:
                pre_window_counts = np.array(
                    [[len(w) for w in zg.windows] for zg in zones_pre], dtype=np.int64
                )
            else:
                pre_window_counts = np.zeros((self.num_zones, self.h_max), dtype=np.int64)

        t0 = time.perf_counter()
        action = ctrl.act(obs)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        latency_ms = (
            float(ctrl.last_decision_latency_ms)
            if isinstance(ctrl, HorizonMCFController)
            else wall_ms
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
            "post_queue": np.array(env.observation.queues),
            "idle": np.array(obs.idle_vehicles),
            "in_transit_total": int(sum(b.count for b in obs.in_transit)),
            "arrivals_by_eta": arrivals,
            "flows": flows,
            "active_flows": off_diag,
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
            gate_dict = _gate_arrays(stage1_out)
            gate_post = getattr(stage1, "_gate", None)
            zones_post = getattr(gate_post, "zones", None)
            if zones_post:
                post_counts = np.array(
                    [[len(w) for w in zg.windows] for zg in zones_post], dtype=np.int64
                )
                good_steps = np.array(
                    [int(zg.consecutive_good_steps) for zg in zones_post], dtype=np.int64
                )
            else:
                post_counts = (
                    pre_window_counts.copy()
                    if pre_window_counts is not None
                    else np.zeros((self.num_zones, self.h_max), dtype=np.int64)
                )
                good_steps = np.zeros(self.num_zones, dtype=np.int64)
            gate_dict["pre_window_counts"] = (
                pre_window_counts
                if pre_window_counts is not None
                else post_counts.copy()
            )
            gate_dict["post_window_counts"] = post_counts
            gate_dict["consecutive_good_steps"] = good_steps
            rec["gate"] = gate_dict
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
        """Live KPIs for ``side``; NaN where undefined (before the first step or for baselines)."""
        nan = float("nan")
        keys = (
            "fulfilment",
            "jains_index",
            "jains_index_all",
            "aci_coverage",
            "open_queue",
            "mean_active_h",
            "latency_ms",
            "p95_latency_ms",
            "idle",
            "in_transit",
            "total_vehicles",
        )
        if not self.history:
            return dict.fromkeys(keys, nan)

        last = self.history[-1][side]
        arrived = float(self.series(side, "requests_arrived").sum())
        served = float(self.series(side, "requests_served").sum())
        fulf = served / arrived if arrived > 0 else 1.0

        j_series = self.series(side, "jains_index")
        j_post = j_series[self.warmup_steps :] if j_series.size > self.warmup_steps else j_series
        j_val = float(np.mean(j_post))
        j_all = float(np.mean(j_series))

        th = last["trusted_horizons"]
        mean_h = float(np.mean(th)) if th is not None else nan
        env = self.envs[side]
        open_q = float(env.observation.queues.sum())
        idle = float(env.observation.idle_vehicles.sum())
        in_transit = float(sum(b.count for b in env.observation.in_transit))
        lat_series = self.series(side, "latency_ms")

        return {
            "fulfilment": fulf,
            "jains_index": j_val,
            "jains_index_all": j_all,
            "aci_coverage": float(last["aci_coverage"]),
            "open_queue": open_q,
            "mean_active_h": mean_h,
            "latency_ms": float(last["latency_ms"]),
            "p95_latency_ms": float(np.percentile(lat_series, 95)),
            "idle": idle,
            "in_transit": in_transit,
            "total_vehicles": float(self.spec.total_vehicles),
        }

    # --------------------------------------------------- JSON state payload
    def _zone_load_level(self, post_queue: float, demand: float, frozen: bool) -> str:
        fair_cap = float(self.spec.capacity_c) * (float(self.spec.total_vehicles) / self.num_zones)
        pressure = (post_queue + demand) / max(fair_cap, 1e-6)
        if frozen or post_queue >= 10.0 or pressure >= 1.75:
            return "high"
        if post_queue >= 3.0 or pressure >= 1.15:
            return "medium"
        return "low"

    def _classify_regime(
        self,
    ) -> tuple[str, str, ShockEvent | None, ShockEvent | None, bool, int | None]:
        """Classify active live banner phase label, badge tone, and active shock/spike context."""
        if not self.history:
            return "CALM STEADY-STATE", "emerald", None, None, False, None

        last_step = int(self.history[-1]["step"])
        frozen_arr = self.history[-1]["horizon"]["gate"]["window_frozen"]

        manual_shock: ShockEvent | None = None
        manual_spike: ShockEvent | None = None
        for ev in self.overlay.events:
            if ev.kind == "persistent" and last_step >= ev.start_step:
                manual_shock = ev
            elif ev.kind == "spike" and ev.start_step <= last_step <= ev.start_step + 3:
                manual_spike = ev

        scenario_spike_step: int | None = None
        if self.scenario == "false_alarm":
            if 100 <= last_step <= 103:
                scenario_spike_step = 100
            elif 200 <= last_step <= 203:
                scenario_spike_step = 200

        scenario_shock = (
            self.scenario == "shock"
            and self.spec.shock_step is not None
            and last_step >= int(self.spec.shock_step)
        ) or (self.scenario == "shock_in_drift" and self.current_phase == "shock_impact")

        if manual_spike is not None and (
            manual_shock is None or manual_spike.start_step >= manual_shock.start_step
        ):
            return "1-STEP SPIKE", "violet", manual_shock, manual_spike, scenario_shock, scenario_spike_step
        if manual_shock is not None or scenario_shock:
            return "5× SHOCK ACTIVE", "crimson", manual_shock, manual_spike, scenario_shock, scenario_spike_step
        if scenario_spike_step is not None:
            return "1-STEP SPIKE", "violet", manual_shock, manual_spike, scenario_shock, scenario_spike_step
        if any(bool(f) for f in frozen_arr):
            return "TRUST GATE ACTIVE", "amber", manual_shock, manual_spike, scenario_shock, scenario_spike_step
        return "CALM STEADY-STATE", "emerald", manual_shock, manual_spike, scenario_shock, scenario_spike_step

    def _build_narrative(
        self,
        focus_zone: int,
        h_sum: dict[str, float],
        b_sum: dict[str, float],
    ) -> str:
        if not self.history:
            return (
                f"System initialized on '{self.scenario}' (seed {self.seed}) — "
                f"{_vans(self.spec.total_vehicles)} distributed across {self.num_zones} city zones."
            )

        last_rec = self.history[-1]
        last_step = int(last_rec["step"])
        rec_h = last_rec["horizon"]
        gate = rec_h["gate"]
        horizons = rec_h["trusted_horizons"]
        frozen_arr = gate["window_frozen"]
        steps_frozen_arr = gate["steps_frozen"]
        rerouted_vans = int(sum(cnt for _, _, cnt, _ in rec_h["active_flows"]))
        h_q = int(round(_clean_float(h_sum["open_queue"])))
        b_q = int(round(_clean_float(b_sum["open_queue"])))
        lat_ms = _clean_float(h_sum["latency_ms"], 1.0)

        _, _, manual_shock, manual_spike, scenario_shock, scenario_spike_step = self._classify_regime()

        # 1) Recent manual 1-step spike (check actual horizon so H == 0 never claims no collapse)
        if manual_spike is not None and (
            manual_shock is None or manual_spike.start_step >= manual_shock.start_step
        ):
            ez = focus_zone if focus_zone == manual_spike.zone else manual_spike.zone
            eh = int(horizons[ez])
            efrz = bool(frozen_arr[ez])
            if eh == 0:
                frz_clause = " and froze calibration" if efrz else ""
                return (
                    f"1-Step {manual_spike.factor:g}× Spike tripped Zone Z{ez} (3× P99 burst) — "
                    f"Trust Gate contracted H=0{frz_clause} (queue {h_q} vs {b_q} on {self.baseline})."
                )
            if efrz or eh < self.h_max:
                return (
                    f"1-Step {manual_spike.factor:g}× Spike on Zone Z{ez} (t={manual_spike.start_step}) — "
                    f"Trust Gate trimmed Z{ez} to H={eh} while 2-of-3 hysteresis prevented collapse to H=0 "
                    f"(queue {h_q} vs {b_q} on {self.baseline})."
                )
            return (
                f"1-Step {manual_spike.factor:g}× Spike tested on Zone Z{ez} (t={manual_spike.start_step}) — "
                f"2-of-3 hysteresis prevents false collapse (Z{ez} at H={eh}, queue {h_q} vs {b_q} on {self.baseline})."
            )

        # 2) Active manual persistent 5x shock
        if manual_shock is not None:
            ez = manual_shock.zone
            eh = int(horizons[ez])
            efrz = bool(frozen_arr[ez])
            inbound = int(sum(cnt for _, v, cnt, _ in rec_h["active_flows"] if v == ez))
            if efrz:
                gate_msg = (
                    f"Trust Gate cut Z{ez} horizon to H={eh} and froze calibration "
                    f"({int(steps_frozen_arr[ez])}/{self.freeze_timeout})"
                )
            elif eh < self.h_max:
                gate_msg = f"Trust Gate contracted Z{ez} horizon to H={eh}"
            else:
                gate_msg = f"Stage 1 adapting Z{ez} target (H={eh})"

            if inbound > 0:
                route_msg = f"rerouted {_vans(inbound)} into Z{ez}"
            elif rerouted_vans > 0:
                route_msg = f"rebalanced {_vans(rerouted_vans)} citywide"
            else:
                route_msg = "stabilized local supply"

            return (
                f"{manual_shock.factor:g}× Demand Shock active on Zone Z{ez} — "
                f"{gate_msg}, {route_msg}, holding queue at {h_q} vs {b_q} ({self.baseline})."
            )

        # 3) Cold-start warm-up
        if last_step < self.warmup_steps:
            return (
                f"Cold-start calibration (t={last_step}/{self.warmup_steps}) — "
                f"forecast leads earn trust after 20 matured residuals; Zone Z{focus_zone} at H={int(horizons[focus_zone])}."
            )

        # 4) False-alarm 1-step outlier window
        if scenario_spike_step is not None or (
            self.scenario == "false_alarm" and (100 <= last_step <= 107 or 200 <= last_step <= 207)
        ):
            spike_t = scenario_spike_step if scenario_spike_step is not None else (100 if last_step < 150 else 200)
            hz = int(horizons[focus_zone])
            if hz == 0:
                return (
                    f"1-Step 5× Spike tripped Zone Z{focus_zone} (3× P99 burst) — "
                    f"Trust Gate contracted H=0 and froze calibration "
                    f"(waiting queue {h_q} vs {b_q} on {self.baseline})."
                )
            return (
                f"1-Step 5× Outlier Spike at t={spike_t} absorbed — "
                f"2-of-3 hysteresis prevents false collapse (Zone Z{focus_zone} at H={hz}, "
                f"waiting queue {h_q} vs {b_q} on {self.baseline})."
            )

        # 5) Scheduled scenario 5x shock
        if scenario_shock:
            sz = self.spec.shock_zones[0] if self.spec.shock_zones else 0
            sh = int(horizons[sz])
            sfrz = bool(frozen_arr[sz])
            inbound = int(sum(cnt for _, v, cnt, _ in rec_h["active_flows"] if v == sz))
            if sfrz or sh < self.h_max:
                frz_clause = (
                    f", froze calibration ({int(steps_frozen_arr[sz])}/{self.freeze_timeout}),"
                    if sfrz
                    else ""
                )
                if inbound > 0:
                    van_clause = f"rerouted {_vans(inbound)} toward Z{sz}"
                elif rerouted_vans > 0:
                    van_clause = f"dispatched {_vans(rerouted_vans)} across calm zones"
                else:
                    van_clause = "stabilized local supply"
                return (
                    f"5× Demand Shock active on Zone Z{sz} — Trust Gate cut Z{sz} horizon 5 → {sh}"
                    f"{frz_clause} and {van_clause} (queue {h_q} vs {b_q} on {self.baseline})."
                )
            return (
                f"Sustained 5× Shock on Zone Z{sz} — RLS adapted & recovered H={sh}; "
                f"OR-Tools MCF holds waiting queue at {h_q} req vs {b_q} req on {self.baseline} "
                f"({lat_ms:.1f} ms)."
            )

        # 6) Routine statistical variance freeze WITHOUT any active shock
        frozen_zones = [i for i in range(self.num_zones) if bool(frozen_arr[i])]
        if frozen_zones:
            fz = focus_zone if bool(frozen_arr[focus_zone]) else frozen_zones[0]
            fh = int(horizons[fz])
            other_full = [
                i for i in range(self.num_zones) if int(horizons[i]) == self.h_max and i != fz
            ]
            keep_clause = (
                f" while keeping {_format_zone_ranges(other_full)} at H={self.h_max}"
                if other_full
                else ""
            )
            return (
                f"Routine variance freeze on Zone Z{fz} — Trust Gate trimmed Z{fz} horizon to "
                f"H={fh}{keep_clause} (queue {h_q} vs {b_q} on {self.baseline})."
            )

        # 7) Calm / drift steady operation
        n_full = int(sum(1 for h_val in horizons if int(h_val) == self.h_max))
        if n_full == self.num_zones:
            horizon_clause = f"all {self.num_zones} zones forecasting {self.h_max} steps ahead"
        else:
            trimmed = [i for i in range(self.num_zones) if int(horizons[i]) < self.h_max]
            other_full = [i for i in range(self.num_zones) if int(horizons[i]) == self.h_max]
            if len(trimmed) == 1 and other_full:
                tz = trimmed[0]
                horizon_clause = (
                    f"Zone Z{tz} trimmed to H={int(horizons[tz])} while keeping "
                    f"{_format_zone_ranges(other_full)} at H={self.h_max}"
                )
            else:
                horizon_clause = (
                    f"{n_full}/{self.num_zones} zones at full H={self.h_max} "
                    f"(mean H={_clean_float(h_sum['mean_active_h']):.1f})"
                )
        return (
            f"Calm steady state — {horizon_clause}; "
            f"OR-Tools MCF balancing {_vans(self.spec.total_vehicles)} in {lat_ms:.1f} ms "
            f"(queue {h_q} vs {b_q} on {self.baseline})."
        )

    def _zone_effective_tau(self, zone: int) -> int:
        obs = self.envs["horizon"].observation
        stage1 = getattr(self.controllers["horizon"], "stage1", None)
        aci_bufs = getattr(stage1, "aci_buffers", ())
        if zone < len(aci_bufs):
            return int(aci_bufs[zone].tau)
        col = obs.transit_matrix[:, zone]
        pos = col[col > 0]
        tau = int(np.round(pos.mean())) if pos.size else 1
        return int(np.clip(tau, 1, self.h_max))

    def _build_decision_trace(self, z: int) -> dict[str, Any]:
        obs_now = self.envs["horizon"].observation
        stage1 = self.controllers["horizon"].stage1
        h_max = int(self.h_max)
        gamma = float(getattr(stage1, "discount_gamma", 0.95))
        cap_c = float(self.spec.capacity_c)
        epsilon = 0.2
        disp = getattr(self.controllers["horizon"], "stage2", None)
        if disp is not None and hasattr(disp, "epsilon"):
            epsilon = float(disp.epsilon)
        eta_weights = [round((h_max - eta + 1) / h_max, 2) for eta in range(1, _MAX_ETA + 1)]
        tau_steps = self._zone_effective_tau(z)

        if not self.history:
            d_val = round(_clean_float(obs_now.observed_demand[z], 0.0), 2)
            q_val = round(_clean_float(obs_now.queues[z], 0.0), 2)
            idle_z = int(obs_now.idle_vehicles[z])
            city_idle = int(obs_now.idle_vehicles.sum())
            line1 = (
                f"Cold-start t=0 on Zone Z{z}: observed demand {d_val:.1f} req, "
                f"waiting queue {q_val:.1f} req, H=0/{h_max} (reactive persistence)."
            )
            line2 = (
                f"All {idle_z} local idle vans remain stationed in Z{z} "
                f"({city_idle} vans idle citywide) awaiting first dispatch step."
            )
            return {
                "step": 0,
                "zone_id": int(z),
                "demand_and_queue": {
                    "observed_demand": d_val,
                    "waiting_queue": q_val,
                    "post_service_queue": q_val,
                    "immediate_workload": round(d_val + q_val, 2),
                },
                "trusted_forecast": {
                    "earned_horizon": 0,
                    "h_max": h_max,
                    "lead_forecasts": [d_val] * h_max,
                    "effective_sequence": [d_val] * h_max,
                    "discount_gamma": round(gamma, 3),
                    "discounted_rate": d_val,
                },
                "aci_safety_buffer": {
                    "buffer_requests": 0.0,
                    "per_step_rate": 0.0,
                    "tau_steps": tau_steps,
                    "gross_vehicle_need": round(d_val / max(cap_c, 1e-6), 2),
                },
                "eta_arrival_credit": {
                    "arrivals_by_eta": [0] * _MAX_ETA,
                    "weights_by_eta": eta_weights,
                    "total_incoming_vans": 0,
                    "credited_capacity_vans": 0.0,
                    "stage1_continuous_target": round(d_val / max(cap_c, 1e-6), 2),
                },
                "fairness_and_mcf": {
                    "epsilon_floor": round(epsilon, 2),
                    "workload_share_pct": round(100.0 / self.num_zones, 1),
                    "planner_share_pct": round(100.0 / self.num_zones, 1),
                    "pre_rounding_floor_vans": round(epsilon * city_idle / self.num_zones, 2),
                    "blended_raw_quota_vans": float(idle_z),
                    "hamilton_integer_target": idle_z,
                    "city_idle_vans": city_idle,
                    "zone_idle_before": idle_z,
                    "kept_local_vans": idle_z,
                    "inbound_vans": 0,
                    "outbound_vans": 0,
                    "inbound_routes": [],
                    "outbound_routes": [],
                },
                "explanation_lines": [line1, line2],
                "explanation": f"{line1} {line2}",
            }

        last_rec = self.history[-1]
        step_num = int(last_rec["step"])
        rh = last_rec["horizon"]
        gate = rh["gate"]

        obs_dem_vec = np.asarray(rh["observed_demand"], dtype=np.float64)
        pre_q_vec = np.asarray(rh["queue"], dtype=np.float64)
        post_q_vec = np.asarray(rh["post_queue"], dtype=np.float64)
        idle_vec = np.asarray(rh["idle"], dtype=np.int64)
        cont_vec = np.asarray(rh["continuous_targets"], dtype=np.float64)

        d_i = _clean_float(obs_dem_vec[z], 0.0)
        q_i = _clean_float(pre_q_vec[z], 0.0)
        post_q_i = _clean_float(post_q_vec[z], 0.0)
        hz = int(rh["trusted_horizons"][z])
        frz = bool(gate["window_frozen"][z])
        fcs_z = np.asarray(gate["forecasts"][z], dtype=np.float64)
        seq_z = np.array(
            [fcs_z[ld - 1] if ld <= hz else d_i for ld in range(1, h_max + 1)],
            dtype=np.float64,
        )
        weights = np.array([gamma**k for k in range(h_max)], dtype=np.float64)
        disc_rate = _clean_float(float((seq_z @ weights) / weights.sum()), d_i)

        buf_i = _clean_float(gate["aci_buffer"][z], 0.0)
        buf_rate = buf_i / h_max
        gross_need = _clean_float(((q_i / h_max) + disc_rate + buf_rate) / max(cap_c, 1e-6), 0.0)

        arr_eta = [int(x) for x in rh["arrivals_by_eta"][z]]
        incoming_total = int(sum(arr_eta))
        eta_credit = sum(
            arr_eta[eta - 1] * ((h_max - eta + 1) / h_max) for eta in range(1, _MAX_ETA + 1)
        )
        cont_target = _clean_float(cont_vec[z], max(0.0, gross_need - eta_credit))

        city_idle = int(idle_vec.sum())
        idle_z = int(idle_vec[z])
        load_vec = pre_q_vec + obs_dem_vec
        load_sum = float(load_vec.sum())
        p_vec = (
            load_vec / load_sum
            if load_sum > 0.0
            else np.full(self.num_zones, 1.0 / self.num_zones, dtype=np.float64)
        )
        cont_sum = float(cont_vec.sum())
        q_vec = cont_vec / cont_sum if cont_sum > 0.0 else p_vec
        share_vec = epsilon * p_vec + (1.0 - epsilon) * q_vec
        share_sum = float(share_vec.sum())
        if share_sum > 0.0:
            share_vec = share_vec / share_sum

        p_z = _clean_float(p_vec[z], 1.0 / self.num_zones)
        q_z = _clean_float(q_vec[z], p_z)
        floor_vans = _clean_float(epsilon * p_z * city_idle, 0.0)
        raw_quota = _clean_float(share_vec[z] * city_idle, 0.0)
        int_target = int(rh["int_targets"][z])
        kept_vans = int(rh["flows"][z, z])

        inbound_routes = [
            {"origin": int(u), "count": int(cnt), "eta": int(eta)}
            for u, v, cnt, eta in rh["active_flows"]
            if v == z
        ]
        outbound_routes = [
            {"dest": int(v), "count": int(cnt), "eta": int(eta)}
            for u, v, cnt, eta in rh["active_flows"]
            if u == z
        ]
        inbound_vans = int(sum(r["count"] for r in inbound_routes))
        outbound_vans = int(sum(r["count"] for r in outbound_routes))

        if frz or hz < h_max:
            frz_note = " (calibration frozen)" if frz else ""
            line1 = (
                f"Trust Gate set Z{z} to H={hz}/{h_max}{frz_note} on {d_i:.1f} req demand + "
                f"{q_i:.1f} queue; +{buf_i:.2f} ACI buffer and −{eta_credit:.2f} ETA credit "
                f"yielded {cont_target:.2f} Stage 1 target → {int_target} MCF target."
            )
        else:
            line1 = (
                f"With full H={hz}/{h_max} trust (discounted {disc_rate:.2f} req/step), "
                f"+{buf_i:.2f} ACI buffer, and −{eta_credit:.2f} ETA arrival credit, "
                f"D2 blend + Hamilton rounding set Z{z} target to {int_target} vans (20% floor {floor_vans:.2f})."
            )

        if inbound_vans > 0 and outbound_vans == 0:
            src_str = ", ".join(f"Z{r['origin']} ({r['count']}v, τ={r['eta']})" for r in inbound_routes[:3])
            line2 = (
                f"Zone Z{z} held {idle_z} local idle vans vs. target {int_target}, so OR-Tools MCF "
                f"kept all {kept_vans} local vans and dispatched +{inbound_vans} inbound from {src_str}."
            )
        elif outbound_vans > 0 and inbound_vans == 0:
            dst_str = ", ".join(f"Z{r['dest']} ({r['count']}v, τ={r['eta']})" for r in outbound_routes[:3])
            line2 = (
                f"Zone Z{z} had {idle_z} idle vans vs. target {int_target}, so OR-Tools MCF "
                f"retained {kept_vans} locally and routed {outbound_vans} surplus vans to {dst_str}."
            )
        elif inbound_vans > 0 and outbound_vans > 0:
            line2 = (
                f"OR-Tools MCF kept {kept_vans} local vans, received +{inbound_vans} inbound, and "
                f"sent {outbound_vans} outbound so Z{z} hit target {int_target} at minimum city travel cost."
            )
        else:
            extra_in = (
                f" ({incoming_total} in-transit vans already credited via D5)"
                if incoming_total > 0
                else ""
            )
            line2 = (
                f"Zone Z{z}'s {idle_z} local idle vans matched its Hamilton-rounded MCF target "
                f"({int_target}){extra_in}, requiring zero cross-zone dispatch on step {step_num}."
            )

        return {
            "step": step_num,
            "zone_id": int(z),
            "demand_and_queue": {
                "observed_demand": round(d_i, 2),
                "waiting_queue": round(q_i, 2),
                "post_service_queue": round(post_q_i, 2),
                "immediate_workload": round(d_i + q_i, 2),
            },
            "trusted_forecast": {
                "earned_horizon": hz,
                "h_max": h_max,
                "lead_forecasts": [round(_clean_float(v, 0.0), 2) for v in fcs_z],
                "effective_sequence": [round(_clean_float(v, 0.0), 2) for v in seq_z],
                "discount_gamma": round(gamma, 3),
                "discounted_rate": round(disc_rate, 2),
            },
            "aci_safety_buffer": {
                "buffer_requests": round(buf_i, 2),
                "per_step_rate": round(buf_rate, 2),
                "tau_steps": tau_steps,
                "gross_vehicle_need": round(gross_need, 2),
            },
            "eta_arrival_credit": {
                "arrivals_by_eta": arr_eta,
                "weights_by_eta": eta_weights,
                "total_incoming_vans": incoming_total,
                "credited_capacity_vans": round(_clean_float(eta_credit, 0.0), 2),
                "stage1_continuous_target": round(cont_target, 2),
            },
            "fairness_and_mcf": {
                "epsilon_floor": round(epsilon, 2),
                "workload_share_pct": round(p_z * 100.0, 1),
                "planner_share_pct": round(q_z * 100.0, 1),
                "pre_rounding_floor_vans": round(floor_vans, 2),
                "blended_raw_quota_vans": round(raw_quota, 2),
                "hamilton_integer_target": int_target,
                "city_idle_vans": city_idle,
                "zone_idle_before": idle_z,
                "kept_local_vans": kept_vans,
                "inbound_vans": inbound_vans,
                "outbound_vans": outbound_vans,
                "inbound_routes": inbound_routes,
                "outbound_routes": outbound_routes,
            },
            "explanation_lines": [line1, line2],
            "explanation": f"{line1} {line2}",
        }

    def _build_trust_xray(
        self,
        z: int,
        steps_list: list[int],
        start_idx: int,
        focus_dem_series: list[float],
        focus_h_series: list[int],
        focus_frz_series: list[bool],
        ordered_events: list[dict[str, Any]],
        h_sum: dict[str, float],
    ) -> dict[str, Any]:
        stage1 = self.controllers["horizon"].stage1
        h_max = int(self.h_max)
        warmup_req = int(stage1.warmup_steps)
        freeze_to = int(self.freeze_timeout)
        rec_req = int(self._recovery_steps)
        trip_factor = float(self._instant_trip_factor)

        forecasts_by_lead: dict[str, list[float]] = {str(ld): [] for ld in range(1, h_max + 1)}
        errors_by_lead: dict[str, list[float]] = {str(ld): [] for ld in range(1, h_max + 1)}
        p99_by_lead: dict[str, list[float]] = {str(ld): [] for ld in range(1, h_max + 1)}
        trip3x_by_lead: dict[str, list[float]] = {str(ld): [] for ld in range(1, h_max + 1)}
        aci_series: list[float] = []
        steps_frz_series: list[int] = []

        for idx in range(start_idx, len(self.history)):
            rh = self.history[idx]["horizon"]
            g = rh["gate"]
            aci_series.append(round(_clean_float(g["aci_buffer"][z], 0.0), 3))
            steps_frz_series.append(int(g["steps_frozen"][z]))
            for ld in range(1, h_max + 1):
                key = str(ld)
                fc_idx = idx - ld if idx >= ld else 0
                fc_val = self.history[fc_idx]["horizon"]["gate"]["forecasts"][z, ld - 1]
                err_val = g["normalized_errors"][z, ld - 1]
                thr_val = g["thresholds"][z, ld - 1]
                clean_thr = _clean_float(thr_val, 0.5)
                forecasts_by_lead[key].append(round(_clean_float(fc_val, 0.0), 2))
                errors_by_lead[key].append(round(_clean_float(err_val, 0.0), 3))
                p99_by_lead[key].append(round(clean_thr, 3))
                trip3x_by_lead[key].append(round(clean_thr * trip_factor, 3))

        cold_leads: list[dict[str, Any]] = []
        if self.history:
            last_h = self.history[-1]["horizon"]
            last_g = last_h["gate"]
            cur_hz = int(last_h["trusted_horizons"][z])
            pre_cnts = last_g["pre_window_counts"][z]
            post_cnts = last_g["post_window_counts"][z]
            raw_tr = last_g["trusted_leads"][z]
            win_frz = bool(last_g["window_frozen"][z])
            st_frz = int(last_g["steps_frozen"][z])
            good_st = int(last_g["consecutive_good_steps"][z])
            cur_aci = _clean_float(last_g["aci_buffer"][z], 0.0)
            for ld in range(1, h_max + 1):
                m_cnt = int(min(int(pre_cnts[ld - 1]), warmup_req))
                cold_leads.append(
                    {
                        "lead": ld,
                        "matured": m_cnt,
                        "required": warmup_req,
                        "window_samples": int(post_cnts[ld - 1]),
                        "trusted": bool(ld <= cur_hz),
                        "raw_trusted": bool(raw_tr[ld - 1]),
                    }
                )
        else:
            cur_hz = 0
            win_frz = False
            st_frz = 0
            good_st = 0
            cur_aci = 0.0
            for ld in range(1, h_max + 1):
                cold_leads.append(
                    {
                        "lead": ld,
                        "matured": 0,
                        "required": warmup_req,
                        "window_samples": 0,
                        "trusted": False,
                        "raw_trusted": False,
                    }
                )

        aci_bufs = stage1.aci_buffers
        if z < len(aci_bufs):
            z_cov_raw = aci_bufs[z].empirical_coverage
            zone_cov_pct = _clean_float(z_cov_raw * 100.0, 90.0)
        else:
            zone_cov_pct = 90.0
        city_cov_pct = _clean_float(h_sum["aci_coverage"] * 100.0, 90.0)

        return {
            "zone_id": int(z),
            "h_max": h_max,
            "warmup_required": warmup_req,
            "diagnostic_mask_steps": int(self.warmup_steps),
            "instant_trip_factor": round(trip_factor, 2),
            "cold_start": {
                "initial_horizon": 0,
                "earned_horizon": cur_hz,
                "h_max": h_max,
                "warmup_required": warmup_req,
                "leads": cold_leads,
            },
            "calibration": {
                "window_frozen": win_frz,
                "steps_frozen": st_frz,
                "freeze_timeout": freeze_to,
                "consecutive_good_steps": good_st,
                "recovery_steps_required": rec_req,
            },
            "aci": {
                "target_coverage_pct": 90.0,
                "zone_empirical_coverage_pct": round(zone_cov_pct, 2),
                "city_empirical_coverage_pct": round(city_cov_pct, 2),
                "current_buffer": round(cur_aci, 3),
                "tau_steps": self._zone_effective_tau(z),
            },
            "series": {
                "steps": steps_list,
                "observed_demand": focus_dem_series,
                "forecasts_by_lead": forecasts_by_lead,
                "errors_by_lead": errors_by_lead,
                "p99_by_lead": p99_by_lead,
                "trip3x_by_lead": trip3x_by_lead,
                "earned_horizon": focus_h_series,
                "aci_buffer": aci_series,
                "window_frozen": focus_frz_series,
                "steps_frozen": steps_frz_series,
                "shock_events": ordered_events,
            },
            "decision_trace": self._build_decision_trace(z),
        }

    def to_json_state(
        self,
        focus_zone: int | None = None,
        *,
        window: int = 120,
    ) -> dict[str, Any]:
        """Serialize compact, 100% finite JSON state for the single-screen UI."""
        z = self.set_focus_zone(focus_zone) if focus_zone is not None else self.focus_zone
        obs_h = self.envs["horizon"].observation
        obs_b = self.envs["baseline"].observation
        h_sum = self.summary("horizon")
        b_sum = self.summary("baseline")

        if self.history:
            h_served_pct = _clean_float(h_sum["fulfilment"] * 100.0, 100.0)
            b_served_pct = _clean_float(b_sum["fulfilment"] * 100.0, 100.0)
            h_queue = int(round(_clean_float(h_sum["open_queue"], 0.0)))
            b_queue = int(round(_clean_float(b_sum["open_queue"], 0.0)))
            h_fair = _clean_float(h_sum["jains_index"], 1.0)
            b_fair = _clean_float(b_sum["jains_index"], 1.0)
            decision_ms = round(_clean_float(h_sum["latency_ms"], 0.0), 2)
        else:
            h_served_pct, b_served_pct = 100.0, 100.0
            h_queue = int(round(float(obs_h.queues.sum())))
            b_queue = int(round(float(obs_b.queues.sum())))
            h_fair, b_fair = 1.0, 1.0
            decision_ms = 0.0

        idle_total = int(obs_h.idle_vehicles.sum())
        transit_total = int(sum(batch.count for batch in obs_h.in_transit))
        total_vans = int(self.spec.total_vehicles)
        fleet_capacity = float(self.spec.capacity_c) * float(total_vans)
        city_demand_req = (
            float(np.sum(self.history[-1]["horizon"]["observed_demand"]))
            if self.history
            else float(np.sum(obs_h.observed_demand))
        )
        fleet_load_pct = round(
            _clean_float(100.0 * city_demand_req / max(fleet_capacity, 1e-6), 0.0), 1
        )
        fleet_load_tone = _fleet_load_tone(fleet_load_pct)
        demand_req_int = int(round(_clean_float(city_demand_req, 0.0)))
        fleet_load_payload = {
            "pct": fleet_load_pct,
            "demand_req": round(_clean_float(city_demand_req, 0.0), 1),
            "demand_req_int": demand_req_int,
            "total_vans": total_vans,
            "capacity_req": round(fleet_capacity, 1),
            "tone": fleet_load_tone,
            "label": (
                f"Fleet Load: {int(round(fleet_load_pct))}% "
                f"({demand_req_int} req / {total_vans} vans)"
            ),
        }

        # Build 8-zone payload & active MCF transfers
        zones_payload: list[dict[str, Any]] = []
        transfers_payload: list[dict[str, int]] = []
        if self.history:
            last_h = self.history[-1]["horizon"]
            gate = last_h["gate"]
            horizons = last_h["trusted_horizons"]
            frozen_arr = gate["window_frozen"]
            steps_frozen_arr = gate["steps_frozen"]
            trusted_mat = gate["trusted_leads"]
            demands = last_h["observed_demand"]
            post_queues = obs_h.queues
            idles = obs_h.idle_vehicles

            for i in range(self.num_zones):
                q_val = int(round(float(post_queues[i])))
                d_val = round(float(demands[i]), 1)
                frz_val = bool(frozen_arr[i])
                h_val = int(horizons[i])
                zones_payload.append(
                    {
                        "id": i,
                        "load_level": self._zone_load_level(float(q_val), d_val, frz_val),
                        "queue": q_val,
                        "demand": d_val,
                        "idle": int(idles[i]),
                        "horizon": h_val,
                        "trusted_leads": [bool(x) for x in trusted_mat[i]],
                        "window_frozen": frz_val,
                        "steps_frozen": int(steps_frozen_arr[i]),
                    }
                )

            sorted_flows = sorted(
                last_h["active_flows"],
                key=lambda item: (-item[2], item[0], item[1]),
            )
            for u, v, cnt, eta in sorted_flows:
                transfers_payload.append(
                    {"origin": int(u), "dest": int(v), "count": int(cnt), "eta": int(eta)}
                )
        else:
            for i in range(self.num_zones):
                q_val = int(round(float(obs_h.queues[i])))
                d_val = round(float(obs_h.observed_demand[i]), 1)
                zones_payload.append(
                    {
                        "id": i,
                        "load_level": self._zone_load_level(float(q_val), d_val, False),
                        "queue": q_val,
                        "demand": d_val,
                        "idle": int(obs_h.idle_vehicles[i]),
                        "horizon": 0,
                        "trusted_leads": [False] * self.h_max,
                        "window_frozen": False,
                        "steps_frozen": 0,
                    }
                )

        # Build last `window` (120) time-series slice
        win = max(1, int(window))
        start_idx = max(0, len(self.history) - win)
        steps_list: list[int] = []
        h_q_series: list[float] = []
        b_q_series: list[float] = []
        focus_dem_series: list[float] = []
        focus_fc1_series: list[float] = []
        focus_h_series: list[int] = []
        focus_frz_series: list[bool] = []

        for idx in range(start_idx, len(self.history)):
            rec = self.history[idx]
            rh = rec["horizon"]
            rb = rec["baseline"]
            steps_list.append(int(rec["step"]))
            h_q_series.append(round(_clean_float(rh["total_queue"]), 1))
            b_q_series.append(round(_clean_float(rb["total_queue"]), 1))
            focus_dem_series.append(round(_clean_float(rh["observed_demand"][z]), 2))
            # Causal 1-step forecast made at t-1 for step t (fallback to idx 0 on step 0)
            fc_src_idx = idx - 1 if idx > 0 else 0
            fc_val = self.history[fc_src_idx]["horizon"]["gate"]["forecasts"][z, 0]
            focus_fc1_series.append(round(_clean_float(fc_val), 2))
            focus_h_series.append(int(rh["trusted_horizons"][z]))
            focus_frz_series.append(bool(rh["gate"]["window_frozen"][z]))

        # Collect shock/spike markers relevant to the current timeline
        max_seen_step = steps_list[-1] if steps_list else 0
        min_seen_step = steps_list[0] if steps_list else 0
        shock_markers: dict[int, dict[str, Any]] = {}
        if self.spec.shock_step is not None and min_seen_step <= int(self.spec.shock_step) <= max_seen_step:
            s_step = int(self.spec.shock_step)
            is_spike = self.scenario == "false_alarm"
            shock_markers[s_step] = {
                "step": s_step,
                "kind": "spike" if is_spike else "shock",
                "label": "Spike" if is_spike else "5× Shock",
            }
        for phase in self.spec.phases:
            if phase.name.startswith(("outlier", "second_shock")):
                p_step = int(phase.start_step)
                if min_seen_step <= p_step <= max_seen_step:
                    is_spike = phase.name.startswith("outlier")
                    shock_markers[p_step] = {
                        "step": p_step,
                        "kind": "spike" if is_spike else "shock",
                        "label": "Spike" if is_spike else "Shock",
                    }
        for ev in self.overlay.events:
            if min_seen_step <= ev.start_step <= max_seen_step + 1:
                shock_markers[ev.start_step] = {
                    "step": int(ev.start_step),
                    "kind": "spike" if ev.kind == "spike" else "shock",
                    "label": (
                        f"Spike Z{ev.zone}"
                        if ev.kind == "spike"
                        else f"{ev.factor:g}× Shock Z{ev.zone}"
                    ),
                }
        ordered_events = [shock_markers[k] for k in sorted(shock_markers)]

        # Build Focus-Zone Trust Gate Ladder (h = 1..5)
        warmup_req = int(self.controllers["horizon"].stage1.warmup_steps)
        trust_ladder: list[dict[str, Any]] = []
        if self.history:
            last_gate = self.history[-1]["horizon"]["gate"]
            cur_hz = int(self.history[-1]["horizon"]["trusted_horizons"][z])
            raw_leads = last_gate["trusted_leads"][z]
            fcs = last_gate["forecasts"][z]
            errs = last_gate["normalized_errors"][z]
            thrs = last_gate["thresholds"][z]
            pre_cnts = last_gate["pre_window_counts"][z]
            cutoff_lead = cur_hz + 1 if cur_hz < self.h_max else None
            for ld in range(1, self.h_max + 1):
                in_prefix = ld <= cur_hz
                trust_ladder.append(
                    {
                        "lead": ld,
                        "trusted": bool(in_prefix),
                        "raw_trusted": bool(raw_leads[ld - 1]),
                        "is_cutoff": bool(cutoff_lead == ld),
                        "forecast": round(_clean_float(fcs[ld - 1], 0.0), 2),
                        "error_norm": round(_clean_float(errs[ld - 1], 0.0), 3),
                        "p99_threshold": round(_clean_float(thrs[ld - 1], 0.5), 3),
                        "matured_residuals": int(min(int(pre_cnts[ld - 1]), warmup_req)),
                        "warmup_required": warmup_req,
                    }
                )
        else:
            init_dem = round(_clean_float(obs_h.observed_demand[z], 0.0), 2)
            for ld in range(1, self.h_max + 1):
                trust_ladder.append(
                    {
                        "lead": ld,
                        "trusted": False,
                        "raw_trusted": False,
                        "is_cutoff": ld == 1,
                        "forecast": init_dem,
                        "error_norm": 0.0,
                        "p99_threshold": 0.5,
                        "matured_residuals": 0,
                        "warmup_required": warmup_req,
                    }
                )

        trust_xray = self._build_trust_xray(
            z,
            steps_list,
            start_idx,
            focus_dem_series,
            focus_h_series,
            focus_frz_series,
            ordered_events,
            h_sum,
        )

        raw_phase = self.current_phase
        phase_label, phase_tone, *_ = self._classify_regime()
        return {
            "step": int(self.current_step),
            "max_steps": int(self.spec.steps),
            "done": bool(self.done),
            "scenario": self.scenario,
            "seed": int(self.seed),
            "focus_zone": int(z),
            "baseline_name": self.baseline,
            "baseline_choices": list(BASELINE_CHOICES),
            "phase": raw_phase,
            "phase_label": phase_label,
            "phase_tone": phase_tone,
            "narrative": self._build_narrative(z, h_sum, b_sum),
            "decision_ms": decision_ms,
            "fleet_load_pct": fleet_load_pct,
            "fleet_load": fleet_load_payload,
            "h_max": int(self.h_max),
            "freeze_timeout": int(self.freeze_timeout),
            "kpis": {
                "orders_served_pct": {
                    "horizon": round(h_served_pct, 2),
                    "baseline": round(b_served_pct, 2),
                    "delta": round(h_served_pct - b_served_pct, 2),
                },
                "waiting_queue": {
                    "horizon": h_queue,
                    "baseline": b_queue,
                    "delta": h_queue - b_queue,
                },
                "fairness": {
                    "horizon": round(h_fair, 4),
                    "baseline": round(b_fair, 4),
                    "delta": round(h_fair - b_fair, 4),
                },
                "idle_vehicles": idle_total,
                "in_transit_vehicles": transit_total,
                "total_vehicles": int(self.spec.total_vehicles),
            },
            "zones": zones_payload,
            "transfers": transfers_payload,
            "series": {
                "steps": steps_list,
                "horizon_queue": h_q_series,
                "baseline_queue": b_q_series,
                "shock_steps": [ev["step"] for ev in ordered_events],
                "shock_events": ordered_events,
                "focus_demand": focus_dem_series,
                "focus_forecast_h1": focus_fc1_series,
                "focus_horizon": focus_h_series,
                "focus_frozen_flags": focus_frz_series,
            },
            "trust_ladder": trust_ladder,
            "trust_xray": trust_xray,
        }

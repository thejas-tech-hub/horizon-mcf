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
_DEFAULT_FREEZE_TIMEOUT = ZoneTrustGate().freeze_timeout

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
        """Jump to a Finals demo preset ('calm', 'shock_demo', or 'spike_demo').

        When ``preset == 'shock_demo'`` and ``playback=True``, jumps to ``t = 147``
        (3 steps before the ``t = 150`` shock) so live UI playback shows the
        calm-to-shock transition in real time.
        """
        canonical = _PRESET_ALIASES.get(preset, preset)
        if canonical not in DEMO_PRESETS:
            raise ValueError(f"Unknown preset {preset!r}; choose from {tuple(DEMO_PRESETS)}")
        scen, preset_seed, target_step = DEMO_PRESETS[canonical]
        if canonical == "shock_demo" and playback:
            target_step = 147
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
        trust_ladder: list[dict[str, Any]] = []
        if self.history:
            last_gate = self.history[-1]["horizon"]["gate"]
            cur_hz = int(self.history[-1]["horizon"]["trusted_horizons"][z])
            raw_leads = last_gate["trusted_leads"][z]
            errs = last_gate["normalized_errors"][z]
            thrs = last_gate["thresholds"][z]
            cutoff_lead = cur_hz + 1 if cur_hz < self.h_max else None
            for ld in range(1, self.h_max + 1):
                in_prefix = ld <= cur_hz
                trust_ladder.append(
                    {
                        "lead": ld,
                        "trusted": bool(in_prefix),
                        "raw_trusted": bool(raw_leads[ld - 1]),
                        "is_cutoff": bool(cutoff_lead == ld),
                        "error_norm": round(_clean_float(errs[ld - 1], 0.0), 3),
                        "p99_threshold": round(_clean_float(thrs[ld - 1], 0.5), 3),
                    }
                )
        else:
            for ld in range(1, self.h_max + 1):
                trust_ladder.append(
                    {
                        "lead": ld,
                        "trusted": False,
                        "raw_trusted": False,
                        "is_cutoff": ld == 1,
                        "error_norm": 0.0,
                        "p99_threshold": 0.5,
                    }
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
        }

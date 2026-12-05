"""Calibrated benchmark rates and a privileged forecast reference."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from horizon_mcf.contracts import (
    BaseAllocator,
    DemandGenerator,
    DispatchAction,
    FleetObservation,
    Stage1Output,
    Stage1Planner,
    ZoneGateSnapshot,
)
from horizon_mcf.runner.loop import HorizonMCFController
from horizon_mcf.simulator.env import FleetEnv

__all__ = [
    "PhaseWindow",
    "ScenarioSpec",
    "get_benchmark_scenarios",
    "verify_scenario_solvability",
    "ClairvoyantOraclePlanner",
    "ClairvoyantOracle",
]


def _is_step(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value >= 0


@dataclass(frozen=True, slots=True)
class PhaseWindow:
    """A named half-open evaluation interval, including start and excluding end."""

    name: str
    start_step: int
    end_step: int

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("PhaseWindow.name must be non-empty")
        if not (
            _is_step(self.start_step)
            and _is_step(self.end_step)
            and self.start_step < self.end_step
        ):
            raise ValueError("PhaseWindow requires integer boundaries 0 <= start_step < end_step")


@dataclass(frozen=True, slots=True, eq=False)
class ScenarioSpec:
    """Fleet settings and one rate schedule shared by the sampler and oracle.

    The schedule has shape (num_zones, steps). Base rates are its first column.
    The shock fields describe the first event for the episode-level metrics.
    Phase windows identify subsequent events and their recovery periods.
    """

    name: str
    num_zones: int
    total_vehicles: int
    capacity_c: float
    steps: int
    shock_step: int | None
    shock_zones: tuple[int, ...]
    phases: tuple[PhaseWindow, ...]
    _rates: NDArray[np.float64] = field(repr=False)
    transit_delay_probability: float = 0.0
    base_rates: NDArray[np.float64] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("ScenarioSpec.name must be non-empty")
        if not _is_step(self.num_zones) or not 8 <= self.num_zones <= 10:
            raise ValueError("num_zones must be an integer from 8 to 10")
        if not _is_step(self.total_vehicles) or not 40 <= self.total_vehicles <= 60:
            raise ValueError("total_vehicles must be an integer from 40 to 60")
        if not np.isfinite(self.capacity_c) or self.capacity_c <= 0.0:
            raise ValueError("capacity_c must be finite and positive")
        if not 0.0 <= self.transit_delay_probability <= 1.0:
            raise ValueError("transit_delay_probability must be between 0 and 1")
        if not _is_step(self.steps) or self.steps < 1:
            raise ValueError("steps must be a positive integer")

        phases = tuple(self.phases)
        next_start = 0
        seen_names: set[str] = set()
        for phase in phases:
            if phase.start_step != next_start or phase.name in seen_names:
                raise ValueError("phases must be contiguous and have unique names")
            next_start = phase.end_step
            seen_names.add(phase.name)
        if next_start != self.steps:
            raise ValueError("phases must cover every episode step")

        zones = tuple(self.shock_zones)
        if self.shock_step is None:
            if zones:
                raise ValueError("shock_zones requires shock_step")
        elif not (
            _is_step(self.shock_step)
            and 0 < self.shock_step < self.steps
            and zones
            and all(_is_step(zone) and zone < self.num_zones for zone in zones)
            and len(set(zones)) == len(zones)
        ):
            raise ValueError("provide an in-episode shock_step and distinct valid shock_zones")

        rates = np.array(self._rates, dtype=np.float64, copy=True)
        if rates.shape != (self.num_zones, self.steps):
            raise ValueError("rate schedule must have shape (num_zones, steps)")
        if not np.all(np.isfinite(rates)) or np.any(rates < 0.0):
            raise ValueError("rate schedule must contain finite non-negative values")
        rates.setflags(write=False)
        object.__setattr__(self, "_rates", rates)
        object.__setattr__(self, "base_rates", rates[:, 0])
        object.__setattr__(self, "phases", phases)
        object.__setattr__(self, "shock_zones", zones)

    def env_factory(self, seed: int | None = None) -> FleetEnv:
        """Construct a fresh environment. Reset it here if a seed is supplied."""
        env = _ScenarioEnv(self)
        if seed is not None:
            env.reset(seed=seed)
        return env

    def true_future_rates(self, step: int, horizon: int) -> NDArray[np.float64]:
        """Return the Poisson means for leads 1 through horizon, for the oracle.

        Lead 1 is step + 1, matching the causal forecasters. The final rate
        holds beyond the episode so tail forecasts still have a full horizon.
        """
        if not _is_step(step) or not _is_step(horizon):
            raise ValueError("step and horizon must be non-negative integers")
        last_step = self.steps - 1
        first_lead = min(int(step) + 1, last_step)
        indices = np.minimum(first_lead + np.arange(horizon, dtype=np.int64), last_step)
        return self._rates[:, indices]


class _ScheduledPoissonDemand(DemandGenerator):
    """Sample the calibrated rate table with the standard demand/noise streams."""

    def __init__(self, rates: NDArray[np.float64]) -> None:
        self._rates = rates

    def reset(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self._noise_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0,)))

    def sample(self, step: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        # FleetEnv samples one terminal snapshot after the last dispatch.
        rates = self._rates[:, min(step, self._rates.shape[1] - 1)]
        true_demand = self._rng.poisson(rates).astype(np.float64)
        noise = self._noise_rng.normal(scale=0.25, size=rates.shape)
        return true_demand, np.maximum(true_demand + noise, 0.0)


class _ScenarioEnv(FleetEnv):
    """Expose the spec to the benchmark oracle's existing environment-binding hook."""

    def __init__(self, spec: ScenarioSpec) -> None:
        super().__init__(
            num_zones=spec.num_zones,
            total_vehicles=spec.total_vehicles,
            capacity_c=spec.capacity_c,
            max_cycles=spec.steps,
            demand_generator=_ScheduledPoissonDemand(spec._rates),
            transit_delay_probability=spec.transit_delay_probability,
        )
        self._scenario_spec = spec


def _build_scenario(
    name: str,
    phase_bounds: tuple[tuple[str, int, int], ...],
    *,
    base_utilization: float = 0.60,
    drift_knots: tuple[tuple[int, float], ...] = (),
    shocks: tuple[tuple[int, int, tuple[int, ...]], ...] = (),
    transit_delay_probability: float = 0.0,
) -> ScenarioSpec:
    num_zones, total_vehicles, capacity_c = 8, 56, 1.0
    phases = tuple(PhaseWindow(*bounds) for bounds in phase_bounds)
    steps = phases[-1].end_step
    base_rate = base_utilization * (total_vehicles * capacity_c / num_zones)
    rates = np.full((num_zones, steps), base_rate, dtype=np.float64)

    if drift_knots:
        knot_steps, shifts = zip(*drift_knots)
        drift = np.interp(np.arange(steps), knot_steps, shifts)
        midpoint = num_zones // 2
        rates[:midpoint] *= 1.0 - drift
        rates[midpoint:] *= 1.0 + drift

    for start, end, zones in shocks:
        rates[list(zones), start:end] *= 5.0

    return ScenarioSpec(
        name=name,
        num_zones=num_zones,
        total_vehicles=total_vehicles,
        capacity_c=capacity_c,
        steps=steps,
        shock_step=shocks[0][0] if shocks else None,
        shock_zones=shocks[0][2] if shocks else (),
        phases=phases,
        _rates=rates,
        transit_delay_probability=transit_delay_probability,
    )


def get_benchmark_scenarios() -> dict[str, ScenarioSpec]:
    """Build six fixed benchmarks with common fleet and observation settings.

    The plain ``shock`` scenario starts at 54% base load and applies a
    **persistent** fivefold jump on zone 0 across the entire post-shock
    interval ``[150, 400)`` (demand never reverts to baseline; recovery in
    this regime means fleet and forecaster adaptation to the new 81% citywide
    load and 270% local fair-share load). Its post-shock phases distinguish
    acute adaptation (``shock_onset`` ``[150, 165)``), short-term shock load
    (``shock_impact`` ``[165, 210)``), and long-run stabilization under
    persistent 5x demand (``persistent_stabilization`` ``[210, 400)``).

    By contrast, ``shock_in_drift`` applies a temporary 60-step 5x shock on
    zone 0 during ``[500, 560)`` before demand reverts to the ongoing 30%
    spatial drift during ``recovery`` ``[560, 700)`` and ``drift_post``
    ``[700, 1000)``. Similarly, ``long_run`` starts at 55% load, reverses
    spatial drift mid-episode, and applies two temporary 200-step 5x shocks
    (``[1400, 1600)`` on zone 4 and ``[3700, 3900)`` on zone 0) that revert
    to the drifting baseline during ``recovery`` ``[1600, 2300)`` and
    ``second_recovery`` ``[3900, 5000)``. In ``shock_in_drift`` and
    ``long_run``, each relocation batch has a 15% chance of one extra step.
    """
    return {
        "stable": _build_scenario("stable", (("calm", 0, 300),)),
        "drift": _build_scenario(
            "drift", (("drift", 0, 400),), drift_knots=((0, 0.0), (399, 0.30))
        ),
        "shock": _build_scenario(
            "shock",
            (
                ("calm", 0, 150),
                ("shock_onset", 150, 165),
                ("shock_impact", 165, 210),
                ("persistent_stabilization", 210, 400),
            ),
            base_utilization=0.54,
            shocks=((150, 400, (0,)),),
        ),
        "shock_in_drift": _build_scenario(
            "shock_in_drift",
            (
                ("calm", 0, 100),
                ("drift_pre", 100, 500),
                ("shock_impact", 500, 560),
                ("recovery", 560, 700),
                ("drift_post", 700, 1_000),
            ),
            drift_knots=((100, 0.0), (999, 0.30)),
            shocks=((500, 560, (0,)),),
            transit_delay_probability=0.15,
        ),
        "false_alarm": _build_scenario(
            "false_alarm",
            (
                ("calm", 0, 100),
                ("outlier_1", 100, 101),
                ("between_outliers", 101, 200),
                ("outlier_2", 200, 201),
                ("post_outliers", 201, 300),
            ),
            shocks=((100, 101, (0,)), (200, 201, (0,))),
        ),
        "long_run": _build_scenario(
            "long_run",
            (
                ("calm", 0, 500),
                ("drift", 500, 1_400),
                ("shock_impact", 1_400, 1_600),
                ("recovery", 1_600, 2_300),
                ("opposite_drift", 2_300, 3_700),
                ("second_shock_impact", 3_700, 3_900),
                ("second_recovery", 3_900, 5_000),
            ),
            base_utilization=0.55,
            drift_knots=((500, 0.0), (1_400, 0.30), (2_300, 0.30), (3_700, -0.30)),
            shocks=((1_400, 1_600, (4,)), (3_700, 3_900, (0,))),
            transit_delay_probability=0.15,
        ),
    }


def verify_scenario_solvability(spec: ScenarioSpec) -> dict[str, float]:
    """Compare peak expected load with citywide and fair-share local capacity.

    The ratios audit the expected rates. Poisson bursts and vehicle travel can
    still create queues even with spare citywide capacity.
    """
    fleet_capacity = spec.total_vehicles * spec.capacity_c
    return {
        "max_citywide_utilization": float(spec._rates.sum(axis=0).max() / fleet_capacity),
        "peak_local_overload_ratio": float(spec._rates.max() / (fleet_capacity / spec.num_zones)),
    }


class ClairvoyantOraclePlanner(Stage1Planner):
    """Use perfect future means and time-weighted arrival capacity.

    This unachievable forecasting reference gives the same Stage 2 MCF an
    informational upper bound. The oracle has the Poisson means for all leads.
    Its realized fulfilment remains a policy score: sampling variance and the
    fixed dispatch policy mean other policies can outperform it on a rollout.
    """

    def __init__(
        self, spec: ScenarioSpec, H_max: int = 5, *, discount_gamma: float = 0.95
    ) -> None:
        if not _is_step(H_max) or H_max < 1:
            raise ValueError("H_max must be a positive integer")
        if not 0.0 < discount_gamma <= 1.0:
            raise ValueError("discount_gamma must be in (0, 1]")
        self.spec = spec
        self.H_max = H_max
        weights = discount_gamma ** np.arange(H_max, dtype=np.float64)
        self._discount_weights = weights / weights.sum()

    def reset(self) -> None:
        """The oracle uses the current step and has no state to reset."""

    def plan(self, obs: FleetObservation) -> Stage1Output:
        """Trust every lead and credit arrivals for the part of the horizon they can serve."""
        if obs.num_zones != self.spec.num_zones:
            raise ValueError("Oracle scenario and observation must have the same number of zones")

        horizon = self.H_max
        forecasts = self.spec.true_future_rates(obs.step, horizon)
        discounted_rate = forecasts @ self._discount_weights
        arriving_eq = np.zeros(obs.num_zones, dtype=np.float64)
        for batch in obs.in_transit:
            if 1 <= batch.eta <= horizon:
                arriving_eq[batch.dest] += batch.count * ((horizon - batch.eta + 1) / horizon)
        targets = np.maximum(
            0.0, (obs.queues / horizon + discounted_rate) / obs.capacity_c - arriving_eq
        )

        trusted_horizons = np.full(obs.num_zones, horizon, dtype=np.int64)
        trusted_leads = np.ones(horizon, dtype=np.bool_)
        zeros = np.zeros(horizon, dtype=np.float64)
        snapshots = tuple(
            ZoneGateSnapshot(
                zone_id=zone,
                forecasts=forecasts[zone],
                trusted_leads=trusted_leads,
                trusted_horizon=horizon,
                window_frozen=False,
                steps_frozen=0,
                normalized_errors=zeros,
                thresholds=zeros,
                aci_buffer=0.0,
                continuous_target=float(targets[zone]),
            )
            for zone in range(obs.num_zones)
        )
        return Stage1Output(snapshots, targets, trusted_horizons)


class ClairvoyantOracle(BaseAllocator):
    """Bind the benchmark CLI's oracle entry to the current scenario."""

    def __init__(self) -> None:
        self._controller: HorizonMCFController | None = None

    def bind_env(self, env: FleetEnv) -> None:
        """Give only the oracle the calibrated scenario's rate schedule."""
        if not isinstance(env, _ScenarioEnv):
            raise ValueError("ClairvoyantOracle requires an environment from ScenarioSpec")
        self._controller = HorizonMCFController(ClairvoyantOraclePlanner(env._scenario_spec))

    def _bound_controller(self) -> HorizonMCFController:
        if self._controller is None:
            raise RuntimeError("Bind the oracle to a benchmark environment before using it")
        return self._controller

    @property
    def last_stage1_output(self) -> Stage1Output | None:
        return self._bound_controller().last_stage1_output

    def reset(self) -> None:
        self._bound_controller().reset()

    def act(self, obs: FleetObservation) -> DispatchAction:
        return self._bound_controller().act(obs)

"""Parallel zone environment and contract-based fleet simulation."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
from gymnasium import spaces
from numpy.typing import ArrayLike
from pettingzoo import ParallelEnv

from horizon_mcf.contracts import (
    DemandGenerator,
    DispatchAction,
    FleetObservation,
    FleetState,
    StepMetrics,
    TransitBatch,
)
from horizon_mcf.simulator.demand import PoissonDemandGenerator


_MAX_TRANSIT_STEPS = 4
ZoneObservation = dict[str, np.ndarray | int]


class _DispatchSpace(spaces.MultiDiscrete):
    """Destination counts with a row sum set by the current idle fleet."""

    def __init__(self, num_zones: int, total_vehicles: int) -> None:
        super().__init__([total_vehicles + 1] * num_zones)
        self.idle_vehicles = 0
        self._destination_probabilities = np.full(num_zones, 1.0 / num_zones)

    def sample(self, mask: tuple[np.ndarray, ...] | None = None) -> np.ndarray:
        if mask is not None:
            raise NotImplementedError("Dispatch sampling does not support per-destination masks")
        row = self.np_random.multinomial(self.idle_vehicles, self._destination_probabilities)
        return row.astype(self.dtype, copy=False)

    def contains(self, x: Any) -> bool:
        row = np.asarray(x)
        return (
            np.issubdtype(row.dtype, np.integer)
            and super().contains(row)
            and int(row.sum()) == self.idle_vehicles
        )


class FleetEnv(ParallelEnv[str, ZoneObservation, np.ndarray]):
    """Relocate and serve with one PettingZoo agent per zone.

    ``observation`` is the current decision snapshot. Both stepping methods
    apply actions to it and expose the next snapshot, including at the time
    limit. Rewards are requests served locally. Agent infos report the
    observation step and, after an action, aggregate metrics for the completed
    step. Trusted evaluators can read the full snapshot via ``current_state``.
    Each observation's ``arrivals_by_eta`` starts with ETA 1. Reset spreads the
    initial idle fleet as evenly as possible across zones.
    """

    metadata = {"name": "horizon_mcf_fleet_v0", "render_modes": [], "is_parallelizable": True}
    render_mode = None

    def __init__(
        self,
        *,
        num_zones: int = 8,
        total_vehicles: int = 48,
        capacity_c: float = 1.0,
        demand_generator: DemandGenerator | None = None,
        transit_matrix: ArrayLike | None = None,
        transit_delay_probability: float = 0.0,
        max_cycles: int = 1_000,
    ) -> None:
        if not isinstance(num_zones, (int, np.integer)) or not 8 <= num_zones <= 10:
            raise ValueError("num_zones must be an integer from 8 to 10")
        if not isinstance(total_vehicles, (int, np.integer)) or not 40 <= total_vehicles <= 60:
            raise ValueError("total_vehicles must be an integer from 40 to 60")
        if not np.isfinite(capacity_c) or capacity_c <= 0.0:
            raise ValueError("capacity_c must be finite and positive")
        if not 0.0 <= transit_delay_probability <= 1.0:
            raise ValueError("transit_delay_probability must be between 0 and 1")
        if (
            not isinstance(max_cycles, (int, np.integer))
            or isinstance(max_cycles, bool)
            or max_cycles < 1
        ):
            raise ValueError("max_cycles must be a positive integer")

        self.num_zones = int(num_zones)
        self.total_vehicles = int(total_vehicles)
        self.capacity_c = float(capacity_c)
        self.transit_delay_probability = float(transit_delay_probability)
        self.max_cycles = int(max_cycles)
        self._configured_transit_matrix = None
        if transit_matrix is not None:
            matrix = np.asarray(transit_matrix)
            if matrix.shape != (num_zones, num_zones) or not np.issubdtype(
                matrix.dtype, np.integer
            ):
                raise ValueError("transit_matrix must be an integer num_zones-by-num_zones matrix")
            off_diagonal = matrix[~np.eye(num_zones, dtype=bool)]
            if np.any(np.diag(matrix) != 0) or np.any(
                (off_diagonal < 1) | (off_diagonal > _MAX_TRANSIT_STEPS)
            ):
                raise ValueError("transit_matrix must be zero on the diagonal and 1..4 elsewhere")
            self._configured_transit_matrix = matrix.astype(np.int64)

        if demand_generator is None:
            demand_generator = PoissonDemandGenerator(
                np.full(num_zones, self.capacity_c * total_vehicles / num_zones)
            )
        self._demand_generator = demand_generator
        self._current_state: FleetState | None = None

        self.possible_agents = [f"zone_{zone}" for zone in range(num_zones)]
        self.agents = []
        self.action_spaces = {
            agent: _DispatchSpace(num_zones, total_vehicles) for agent in self.possible_agents
        }
        self.observation_spaces = {
            agent: spaces.Dict(
                {
                    "observed_demand": spaces.Box(0.0, np.inf, shape=(), dtype=np.float64),
                    "queue": spaces.Box(0.0, np.inf, shape=(), dtype=np.float64),
                    "idle_vehicles": spaces.Discrete(total_vehicles + 1),
                    "transit_times": spaces.Box(
                        0, _MAX_TRANSIT_STEPS, shape=(num_zones,), dtype=np.int64
                    ),
                    "arrivals_by_eta": spaces.Box(
                        0, total_vehicles, shape=(_MAX_TRANSIT_STEPS,), dtype=np.int64
                    ),
                }
            )
            for agent in self.possible_agents
        }

    @property
    def observation(self) -> FleetObservation:
        """Return the current ground-truth-free snapshot for a planner."""
        if self._current_state is None:
            raise RuntimeError("Reset the environment before requesting an observation")
        return self._current_state.to_observation()

    @property
    def current_state(self) -> FleetState:
        """Return the full snapshot, including true demand, for trusted evaluation."""
        if self._current_state is None:
            raise RuntimeError("Reset the environment before requesting the current state")
        return self._current_state

    def observation_space(self, agent: str) -> spaces.Dict:
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> spaces.MultiDiscrete:
        return self.action_spaces[agent]

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, ZoneObservation], dict[str, dict[str, Any]]]:
        """Reset the fleet and prepare the first decision snapshot."""
        self.agents = []
        self._current_state = None
        self._rng = np.random.default_rng(seed)
        self._demand_generator.reset(int(self._rng.integers(2**63)))
        for space in self.action_spaces.values():
            space.seed(int(self._rng.integers(2**63)))

        self._transit_matrix = self._configured_transit_matrix
        if self._transit_matrix is None:
            self._transit_matrix = self._rng.integers(
                1, _MAX_TRANSIT_STEPS + 1, size=(self.num_zones, self.num_zones)
            )
            np.fill_diagonal(self._transit_matrix, 0)

        per_zone, remainder = divmod(self.total_vehicles, self.num_zones)
        idle_vehicles = np.full(self.num_zones, per_zone, dtype=np.int64)
        idle_vehicles[:remainder] += 1
        obs = self._begin_step(0, idle_vehicles, np.zeros(self.num_zones), ()).to_observation()
        self.agents = self.possible_agents.copy()
        return self._zone_observations(obs), {
            agent: {"step": obs.step} for agent in self.agents
        }

    def step(
        self, actions: dict[str, np.ndarray]
    ) -> tuple[
        dict[str, ZoneObservation],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        """Apply one dispatch row per zone and report local service rewards."""
        if self._current_state is None:
            raise RuntimeError("Reset the environment before stepping")
        agents = self.agents
        if actions.keys() != set(agents):
            raise ValueError("Provide exactly one dispatch row for each active zone")
        if not agents:
            return {}, {}, {}, {}, {}

        rows = [np.asarray(actions[agent]) for agent in agents]
        if any(not np.issubdtype(row.dtype, np.integer) for row in rows):
            raise ValueError("Dispatch rows must have integer dtype")
        state, metrics, served = self._advance(DispatchAction(np.stack(rows, dtype=np.int64)))
        obs = state.to_observation()
        return (
            self._zone_observations(obs),
            {agent: float(served[zone]) for zone, agent in enumerate(agents)},
            dict.fromkeys(agents, False),
            dict.fromkeys(agents, not self.agents),
            {agent: {"step": obs.step, "step_metrics": metrics} for agent in agents},
        )

    def step_dispatch(self, action: DispatchAction) -> tuple[FleetState, StepMetrics]:
        """Apply a planner action and return the next state and completed step's metrics."""
        state, metrics, _ = self._advance(action)
        return state, metrics

    def render(self) -> None:
        return None

    def _advance(self, action: DispatchAction) -> tuple[FleetState, StepMetrics, np.ndarray]:
        current_state = self._current_state
        if current_state is None:
            raise RuntimeError("Reset the environment before stepping")
        if not self.agents:
            raise RuntimeError("The episode has ended. Reset the environment before stepping")
        obs = current_state.to_observation()
        action.validate_against(obs)
        if np.any(action.flows > self.total_vehicles):
            raise ValueError("Dispatch flows cannot exceed the fleet size")

        # Step 4: keep the diagonal idle and start each off-diagonal trip.
        idle_vehicles = np.diag(action.flows).copy()
        active_batches = list(obs.in_transit)
        delay_probability = self.transit_delay_probability
        for origin, dest in zip(*np.nonzero(action.flows)):
            if origin == dest:
                continue
            eta = obs.transit_matrix[origin, dest]
            if delay_probability and self._rng.random() < delay_probability:
                eta += 1
            active_batches.append(TransitBatch(origin, dest, action.flows[origin, dest], eta))

        # Step 5: use ground-truth demand and the capacity left after departures.
        true_demand = current_state.true_demand
        pending = obs.queues + true_demand
        served = np.minimum(pending, self.capacity_c * idle_vehicles)
        queues = pending - served
        metrics = _step_metrics(obs.step, true_demand, pending, served, queues, action)

        # Step 6: zero ETAs can exist here until the next arrival phase.
        ticked_batches = tuple((batch, batch.eta - 1) for batch in active_batches)
        state = self._begin_step(obs.step + 1, idle_vehicles, queues, ticked_batches)
        if state.observation.step >= self.max_cycles:
            self.agents = []
        return state, metrics, served

    def _begin_step(
        self,
        step: int,
        idle_vehicles: np.ndarray,
        queues: np.ndarray,
        ticked_batches: tuple[tuple[TransitBatch, int], ...],
    ) -> FleetState:
        # Step 1: complete trips before the next decision can use those vehicles.
        in_transit = []
        for batch, eta in ticked_batches:
            if eta == 0:
                idle_vehicles[batch.dest] += batch.count
            else:
                in_transit.append(replace(batch, eta=eta))

        # Steps 2 and 3: sample once and publish the pre-dispatch snapshot.
        true_demand, observed_demand = self._demand_generator.sample(step)
        observation = FleetObservation(
            step=step,
            num_zones=self.num_zones,
            total_vehicles=self.total_vehicles,
            capacity_c=self.capacity_c,
            observed_demand=observed_demand,
            queues=queues,
            idle_vehicles=idle_vehicles,
            in_transit=tuple(in_transit),
            transit_matrix=self._transit_matrix,
        )
        state = FleetState(observation, true_demand)
        state.validate_invariants()
        for agent, idle in zip(self.possible_agents, observation.idle_vehicles):
            self.action_spaces[agent].idle_vehicles = int(idle)
        self._current_state = state
        return state

    def _zone_observations(self, obs: FleetObservation) -> dict[str, ZoneObservation]:
        arrivals = np.zeros((self.num_zones, _MAX_TRANSIT_STEPS), dtype=np.int64)
        for batch in obs.in_transit:
            arrivals[batch.dest, batch.eta - 1] += batch.count
        return {
            agent: {
                "observed_demand": np.asarray(obs.observed_demand[zone]),
                "queue": np.asarray(obs.queues[zone]),
                "idle_vehicles": int(obs.idle_vehicles[zone]),
                "transit_times": obs.transit_matrix[zone],
                "arrivals_by_eta": arrivals[zone],
            }
            for zone, agent in enumerate(self.possible_agents)
        }


def _step_metrics(
    step: int,
    true_demand: np.ndarray,
    pending: np.ndarray,
    served: np.ndarray,
    queues: np.ndarray,
    action: DispatchAction,
) -> StepMetrics:
    """Measure fulfilment of pending work and fairness across zones with work.

    The dispatch contract supplies solver latency. Trusted horizons are
    available to the runner through the planner output.
    """
    pending_total = float(pending.sum())
    served_total = float(served.sum())
    has_work = pending > 0.0
    zone_fulfilment = served[has_work] / pending[has_work]
    squared_sum = float(np.dot(zone_fulfilment, zone_fulfilment))
    jains_index = 1.0
    if squared_sum:
        jains_index = float(zone_fulfilment.sum()) ** 2 / (zone_fulfilment.size * squared_sum)

    return StepMetrics(
        step=step,
        requests_arrived=float(true_demand.sum()),
        requests_served=served_total,
        fulfilment_rate=served_total / pending_total if pending_total else 1.0,
        total_queue=float(queues.sum()),
        jains_index=jains_index,
        mean_trusted_horizon=0.0,
        decision_latency_ms=float(action.solver_latency_ms),
    )

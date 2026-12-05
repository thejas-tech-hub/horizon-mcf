"""Allocation, routing, and simulator tests for the rule-based baselines."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from horizon_mcf.contracts import BaseAllocator, FleetObservation, TransitBatch
from horizon_mcf.runner.loop import run_episode
from horizon_mcf.simulator.baselines import (
    MaxMinFairShareAllocator,
    ProportionalGreedyAllocator,
    ProportionalMCFAllocator,
)
from horizon_mcf.simulator.demand import PoissonDemandGenerator
from horizon_mcf.simulator.env import FleetEnv


_PROPORTIONAL_ALLOCATORS = (ProportionalGreedyAllocator, ProportionalMCFAllocator)
_GREEDY_ALLOCATORS = (ProportionalGreedyAllocator, MaxMinFairShareAllocator)


@pytest.fixture(params=[*_GREEDY_ALLOCATORS, ProportionalMCFAllocator])
def allocator(request: pytest.FixtureRequest) -> BaseAllocator:
    return request.param()


def _observation(
    idle: list[int],
    *,
    demand: list[float] | None = None,
    queues: list[float] | None = None,
    capacity: float = 1.0,
    transit: list[list[int]] | None = None,
    in_transit: tuple[TransitBatch, ...] = (),
) -> FleetObservation:
    n = len(idle)
    transit_matrix = np.asarray(transit) if transit is not None else 1 - np.eye(n, dtype=np.int64)
    obs = FleetObservation(
        step=0,
        num_zones=n,
        total_vehicles=sum(idle) + sum(batch.count for batch in in_transit),
        capacity_c=capacity,
        observed_demand=np.zeros(n) if demand is None else np.asarray(demand),
        queues=np.zeros(n) if queues is None else np.asarray(queues),
        idle_vehicles=np.asarray(idle, dtype=np.int64),
        in_transit=in_transit,
        transit_matrix=transit_matrix,
    )
    obs.validate_invariants()
    return obs


@pytest.mark.parametrize("allocator", _PROPORTIONAL_ALLOCATORS, indirect=True)
def test_proportional_targets_use_backlog_and_observed_demand(allocator: BaseAllocator) -> None:
    obs = _observation([6, 2, 2], demand=[1, 3, 1], queues=[1, 2, 2])
    action = allocator.act(obs)
    np.testing.assert_array_equal(action.flows.sum(axis=0), [2, 5, 3])


@pytest.mark.parametrize("allocator", _PROPORTIONAL_ALLOCATORS, indirect=True)
@pytest.mark.parametrize(
    ("fleet", "demand", "expected"),
    [
        (5, [1, 2, 3], [1, 2, 2]),  # Quotas of 5/6, 10/6, and 15/6.
        (2, [1, 1, 1], [1, 1, 0]),  # Equal remainders and quotas.
        (2, [1, 0, 3], [0, 0, 2]),  # Equal remainders, larger quota first.
        (4, [0, 1e-9, 1e9], [0, 0, 4]),
    ],
)
def test_proportional_rounding(
    allocator: BaseAllocator, fleet: int, demand: list[float], expected: list[int]
) -> None:
    obs = _observation([fleet, 0, 0], demand=demand)
    action = allocator.act(obs)
    np.testing.assert_array_equal(action.flows.sum(axis=0), expected)


def test_water_filling_progresses_from_the_least_served_zone() -> None:
    obs = _observation([4, 0, 0], queues=[2, 4, 8], capacity=2.0)
    action = MaxMinFairShareAllocator().act(obs)
    # One vehicle per zone gives ratios (1, 1/2, 1/4). The fourth goes to zone 2.
    np.testing.assert_array_equal(action.flows.sum(axis=0), [1, 1, 2])


def test_water_filling_credits_only_arrivals_inside_the_nominal_horizon() -> None:
    obs = _observation(
        [2, 0, 0],
        demand=[4, 4, 0],
        transit=[[0, 1, 2], [2, 0, 1], [1, 2, 0]],
        in_transit=(TransitBatch(2, 0, 2, 2), TransitBatch(2, 1, 3, 3)),
    )
    action = MaxMinFairShareAllocator().act(obs)
    np.testing.assert_array_equal(action.flows.sum(axis=0), [0, 2, 0])
    action.validate_against(obs)


def test_water_filling_stops_at_full_service_and_keeps_unused_vehicles_local() -> None:
    obs = _observation([0, 0, 53], demand=[49, 0.1, 0])
    action = MaxMinFairShareAllocator().act(obs)
    np.testing.assert_array_equal(action.flows[2], [49, 1, 3])


@pytest.mark.parametrize(
    ("idle", "demand", "expected"),
    [
        ([0, 0, 1], [100, 1, 0], [0, 1, 0]),  # Higher next ratio.
        ([0, 1, 0], [1, 1, 0], [0, 1, 0]),  # Can stay local.
        ([0, 0, 1], [1, 1, 0], [1, 0, 0]),  # Lower zone index.
    ],
)
def test_water_filling_resolves_ties_deterministically(
    idle: list[int], demand: list[float], expected: list[int]
) -> None:
    obs = _observation(idle, demand=demand)
    action = MaxMinFairShareAllocator().act(obs)
    np.testing.assert_array_equal(action.flows.sum(axis=0), expected)


@pytest.mark.parametrize(
    ("idle", "demand", "capacity", "in_transit"),
    [
        ([3, 0, 0], [1, 1, 100], 1.0, ()),
        ([2, 0, 2], [6, 3, 0], 1.5, (TransitBatch(2, 0, 2, 1),)),
        ([2, 0, 3], [0.25, 3.2, 11.2], 0.75, ()),
        ([2, 0, 2], [2, 10, 8], 2.0, (TransitBatch(0, 1, 1, 1),)),
    ],
)
def test_water_filling_matches_exhaustive_integer_optimum(
    idle: list[int], demand: list[float], capacity: float, in_transit: tuple[TransitBatch, ...]
) -> None:
    obs = _observation(idle, demand=demand, capacity=capacity, in_transit=in_transit)
    action = MaxMinFairShareAllocator().act(obs)
    load = np.asarray(demand)
    active = load > 0
    arrivals = obs.arriving_within(1)

    def worst_ratio(targets: np.ndarray) -> float:
        service = np.minimum(capacity * (arrivals + targets), load)
        return float(np.min(service[active] / load[active]))

    fleet = sum(idle)
    optimum = max(
        worst_ratio(np.asarray(targets))
        for targets in product(range(fleet + 1), repeat=len(idle))
        if sum(targets) == fleet
    )
    assert worst_ratio(action.flows.sum(axis=0)) == pytest.approx(optimum)


@pytest.mark.parametrize("allocator", _GREEDY_ALLOCATORS, indirect=True)
def test_dispatch_prefers_shortest_route_and_retains_local_vehicles(
    allocator: BaseAllocator,
) -> None:
    obs = _observation(
        [2, 2, 0, 1],
        demand=[0, 0, 3, 2],
        transit=[[0, 1, 3, 2], [1, 0, 1, 4], [2, 1, 0, 1], [1, 2, 1, 0]],
    )
    action = allocator.act(obs)
    np.testing.assert_array_equal(
        action.flows, [[0, 0, 1, 1], [0, 0, 2, 0], [0, 0, 0, 0], [0, 0, 0, 1]]
    )
    action.validate_against(obs)


@pytest.mark.parametrize("allocator", _GREEDY_ALLOCATORS, indirect=True)
def test_equal_cost_routes_are_deterministic_across_resets(allocator: BaseAllocator) -> None:
    assert isinstance(allocator, BaseAllocator)
    obs = _observation([2, 2, 0, 1], demand=[0, 0, 3, 2])
    expected = [[0, 0, 2, 0], [0, 0, 1, 1], [0, 0, 0, 0], [0, 0, 0, 1]]
    for _ in range(3):
        allocator.reset()
        np.testing.assert_array_equal(allocator.act(obs).flows, expected)


def test_proportional_mcf_reduces_travel_cost_with_identical_targets() -> None:
    obs = _observation(
        [1, 1, 0, 0],
        demand=[0, 0, 1, 1],
        transit=[[0, 3, 1, 2], [4, 0, 2, 4], [3, 1, 0, 1], [2, 1, 2, 0]],
    )
    allocator = ProportionalMCFAllocator()
    assert isinstance(allocator, BaseAllocator)
    greedy = ProportionalGreedyAllocator().act(obs)
    mcf = allocator.act(obs)
    mcf.validate_against(obs)
    np.testing.assert_array_equal(mcf.flows.sum(axis=0), greedy.flows.sum(axis=0))
    # Greedy takes the 1-step trip first and leaves a 4-step trip for the other vehicle.
    assert int((greedy.flows * obs.transit_matrix).sum()) == 5
    assert int((mcf.flows * obs.transit_matrix).sum()) == 4


def test_zero_demand_keeps_vehicles_at_their_origins(allocator: BaseAllocator) -> None:
    obs = _observation([0, 5, 1])
    action = allocator.act(obs)
    np.testing.assert_array_equal(action.flows, np.diag(obs.idle_vehicles))
    action.validate_against(obs)


@pytest.mark.parametrize("in_transit", [(), (TransitBatch(1, 2, 6, 1),)])
def test_zero_idle_vehicles_produces_zero_flows(
    allocator: BaseAllocator, in_transit: tuple[TransitBatch, ...]
) -> None:
    obs = _observation([0, 0, 0], demand=[100, 1, 10], in_transit=in_transit)
    action = allocator.act(obs)
    np.testing.assert_array_equal(action.flows, np.zeros((3, 3), dtype=np.int64))
    action.validate_against(obs)


def test_valid_actions_conserve_origin_counts_on_random_observations(
    allocator: BaseAllocator,
) -> None:
    rng = np.random.default_rng(66)
    for _ in range(50):
        idle = rng.integers(0, 7, size=8).tolist()
        obs = _observation(
            idle,
            demand=rng.poisson(4, size=8).tolist(),
            queues=rng.uniform(0, 30, size=8).tolist(),
            capacity=1.25,
            in_transit=(TransitBatch(4, 5, 3, 1),),
        )
        action = allocator.act(obs)
        action.validate_against(obs)
        assert action.flows.dtype == np.int64
        in_transit_total = sum(batch.count for batch in obs.in_transit)
        assert action.flows.sum() + in_transit_total == obs.total_vehicles


def test_simulator_runner_replays_a_seeded_episode(allocator: BaseAllocator) -> None:
    env = FleetEnv(
        total_vehicles=50,
        demand_generator=PoissonDemandGenerator(
            [4.0] * 8, scenario="shock", shock_step=20, observation_noise_std=0.25
        ),
        transit_delay_probability=0.3,
        max_cycles=60,
    )
    first = run_episode(env, allocator, seed=18)
    np.testing.assert_array_equal(first.steps_df["step"], np.arange(60))
    assert not env.agents

    obs = env.observation
    assert obs.idle_vehicles.sum() + sum(batch.count for batch in obs.in_transit) == 50
    backlog = first.steps_df["requests_arrived"].sum() - first.steps_df["requests_served"].sum()
    assert obs.queues.sum() == backlog

    replay = run_episode(env, allocator, seed=18)
    np.testing.assert_array_equal(
        first.steps_df.drop(columns="decision_latency_ms").to_numpy(),
        replay.steps_df.drop(columns="decision_latency_ms").to_numpy(),
    )

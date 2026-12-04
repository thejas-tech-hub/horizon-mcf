"""Demand scenario and fleet lifecycle tests."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from pettingzoo.test import parallel_api_test

from horizon_mcf.contracts import DemandGenerator, DispatchAction, StepMetrics, TransitBatch
from horizon_mcf.simulator.demand import DemandScenario, PoissonDemandGenerator
from horizon_mcf.simulator.env import FleetEnv


def test_conserves_vehicles_over_1000_random_dispatches() -> None:
    env = FleetEnv(num_zones=10, total_vehicles=57, transit_delay_probability=0.35)
    rng = np.random.default_rng(42)
    env.reset(seed=19)
    transit_matrix = env.observation.transit_matrix
    np.testing.assert_array_equal(np.diag(transit_matrix), 0)
    off_diagonal = transit_matrix[~np.eye(10, dtype=bool)]
    assert np.all((1 <= off_diagonal) & (off_diagonal <= 4))

    saw_transit = False
    destination_probabilities = [0.1] * 10
    for step in range(1_000):
        flows = np.stack(
            [rng.multinomial(idle, destination_probabilities) for idle in env.observation.idle_vehicles]
        )
        state, metrics = env.step_dispatch(DispatchAction(flows))
        state.validate_invariants()
        obs = state.to_observation()
        assert metrics.step == step
        assert obs.step == step + 1
        assert obs.idle_vehicles.sum() + sum(batch.count for batch in obs.in_transit) == 57
        saw_transit |= bool(obs.in_transit)

    assert saw_transit
    assert env.agents == []


def test_seeded_rollouts_match_bit_for_bit_through_both_apis() -> None:
    def make_env() -> FleetEnv:
        return FleetEnv(
            demand_generator=PoissonDemandGenerator(
                np.arange(1, 9), scenario="shock_in_drift", shock_step=30, observation_noise_std=3.0
            ),
            transit_delay_probability=0.5,
            max_cycles=100,
        )

    planner_env, parallel_env = make_env(), make_env()
    _, planner_infos = planner_env.reset(seed=240)
    _, parallel_infos = parallel_env.reset(seed=240)
    assert planner_infos == parallel_infos
    assert pickle.dumps(planner_env.current_state) == pickle.dumps(parallel_env.current_state)

    for step in range(100):
        agents = parallel_env.agents.copy()
        planner_rows = [planner_env.action_space(agent).sample() for agent in agents]
        actions = {agent: parallel_env.action_space(agent).sample() for agent in agents}
        np.testing.assert_array_equal(planner_rows, list(actions.values()))
        actions[agents[0]] = actions[agents[0]].astype(np.uint64)

        state, metrics = planner_env.step_dispatch(DispatchAction(np.stack(planner_rows)))
        observations, rewards, terminations, truncations, infos = parallel_env.step(actions)
        info = infos[agents[0]]
        assert pickle.dumps((state, metrics)) == pickle.dumps(
            (parallel_env.current_state, info["step_metrics"])
        )
        assert sum(rewards.values()) == metrics.requests_served
        assert terminations == dict.fromkeys(agents, False)
        assert truncations == dict.fromkeys(agents, step == 99)
        for zone, agent in enumerate(agents):
            observation = observations[agent]
            assert parallel_env.observation_space(agent).contains(observation)
            assert observation["observed_demand"] == state.observation.observed_demand[zone]
            assert "true_demand" not in observation

    assert parallel_env.step({}) == ({}, {}, {}, {}, {})


def test_pettingzoo_infos_expose_only_step_and_aggregate_metrics() -> None:
    env = FleetEnv(max_cycles=1)
    with pytest.raises(RuntimeError, match="Reset"):
        _ = env.current_state

    observations, infos = env.reset(seed=37)
    agents = env.agents.copy()
    assert infos == {agent: {"step": 0} for agent in agents}
    assert all("true_demand" not in obs for obs in observations.values())

    initial = env.current_state
    assert initial.to_observation() is env.observation
    assert initial.true_demand.shape == (env.num_zones,)
    assert not initial.true_demand.flags.writeable
    with pytest.raises(AttributeError):
        setattr(env, "current_state", initial)

    actions = dict(zip(agents, np.diag(env.observation.idle_vehicles)))
    observations, _, _, _, infos = env.step(actions)
    metrics = infos[agents[0]]["step_metrics"]
    assert isinstance(metrics, StepMetrics)
    assert metrics.step == 0
    assert metrics.requests_arrived == initial.true_demand.sum()
    assert infos == {agent: {"step": 1, "step_metrics": metrics} for agent in agents}
    assert all("true_demand" not in obs for obs in observations.values())
    assert env.current_state.observation.step == 1


@pytest.mark.parametrize("delay_probability", [0.0, 1.0])
def test_transit_arrives_before_the_next_eligible_dispatch(delay_probability: float) -> None:
    class FixedDemand:
        def reset(self, seed: int) -> None:
            self.steps = []

        def sample(self, step: int) -> tuple[np.ndarray, np.ndarray]:
            self.steps.append(step)
            return np.array([20.0, 20.0, 0, 0, 0, 0, 0, 0]), np.zeros(8)

    transit_matrix = np.ones((8, 8), dtype=np.int64)
    np.fill_diagonal(transit_matrix, 0)
    demand = FixedDemand()
    env = FleetEnv(
        capacity_c=1.5,
        demand_generator=demand,
        transit_matrix=transit_matrix,
        transit_delay_probability=delay_probability,
    )
    env.reset(seed=5)
    initial = env.observation
    assert demand.steps == [0]
    source_idle, dest_idle = initial.idle_vehicles[:2]
    flows = np.diag(initial.idle_vehicles)
    flows[0, 0] -= 1
    flows[0, 1] = 1

    state, metrics = env.step_dispatch(DispatchAction(flows, solver_latency_ms=1.25))
    next_obs = state.to_observation()
    assert next_obs is env.observation
    assert demand.steps == [0, 1]
    assert next_obs.step == 1
    assert next_obs.idle_vehicles[0] == source_idle - 1
    assert next_obs.idle_vehicles[1] == dest_idle + (delay_probability == 0.0)
    assert next_obs.in_transit == ((TransitBatch(0, 1, 1, 1),) if delay_probability else ())
    np.testing.assert_array_equal(initial.queues, 0.0)
    np.testing.assert_array_equal(next_obs.queues[:2], [12.5, 11.0])
    np.testing.assert_array_equal(next_obs.observed_demand, 0.0)
    assert metrics.step == 0
    assert metrics.requests_arrived == 40.0
    assert metrics.requests_served == 16.5
    assert metrics.total_queue == 23.5
    assert metrics.fulfilment_rate == 16.5 / 40.0
    assert metrics.decision_latency_ms == 1.25

    state, metrics = env.step_dispatch(DispatchAction(np.diag(next_obs.idle_vehicles)))
    assert demand.steps == [0, 1, 2]
    assert state.observation.step == 2
    assert state.observation.idle_vehicles[1] == dest_idle + 1
    assert state.observation.in_transit == ()
    assert metrics.requests_served == (16.5 if delay_probability else 18.0)


@pytest.mark.parametrize("change", [-1, 1])
def test_invalid_dispatch_raises_without_advancing(change: int) -> None:
    env = FleetEnv()
    env.reset(seed=17)
    obs = env.observation
    flows = np.diag(obs.idle_vehicles)
    flows[0, 0] += change

    with pytest.raises(ValueError, match="row sums"):
        env.step_dispatch(DispatchAction(flows))
    with pytest.raises(ValueError, match="row sums"):
        env.step(dict(zip(env.agents, flows)))

    assert env.observation is obs
    state, metrics = env.step_dispatch(DispatchAction(np.diag(obs.idle_vehicles)))
    assert state.observation.step == 1
    assert metrics.step == 0


@pytest.mark.parametrize(
    ("scenario", "drift_factors", "shock_factors"),
    [
        ("stable", [1.0] * 6, [1.0] * 6),
        ("shock", [1.0] * 6, [1.0, 1.0, 5.0, 5.0, 5.0, 5.0]),
        ("drift", [1.0, 1.0747, 1.075, 1.0753, 1.3, 1.3], [1.0] * 6),
        ("shock_in_drift", [1.0, 1.0747, 1.075, 1.0753, 1.3, 1.3], [1, 1, 5, 5, 5, 5]),
        ("false_alarm", [1.0] * 6, [1.0, 1.0, 5.0, 1.0, 1.0, 1.0]),
    ],
)
def test_poisson_scenario_rates(
    scenario: DemandScenario, drift_factors: list[float], shock_factors: list[float]
) -> None:
    base_rates = np.array([240.0, 460.0, 320.0])
    generator = PoissonDemandGenerator(
        base_rates, scenario=scenario, shock_step=250, shock_zones=(0, 2)
    )
    assert isinstance(generator, DemandGenerator)
    generator.reset(seed=123)
    reference_rng = np.random.default_rng(123)

    for step, drift, shock in zip((0, 249, 250, 251, 1_000, 1_200), drift_factors, shock_factors):
        expected = reference_rng.poisson(base_rates * drift * [shock, 1.0, shock])
        true_demand, observed_demand = generator.sample(step)
        assert true_demand.dtype == observed_demand.dtype == np.float64
        np.testing.assert_array_equal(true_demand, expected)
        np.testing.assert_array_equal(observed_demand, true_demand)


def test_observation_noise_is_clipped_and_preserves_seeded_ground_truth() -> None:
    rates = [0.0, 0.0, 5.0]
    clean = PoissonDemandGenerator(rates, seed=53)
    noisy = PoissonDemandGenerator(rates, observation_noise_std=10.0, seed=53)
    observed = []

    for step in range(10):
        expected, _ = clean.sample(step)
        true_demand, observed_demand = noisy.sample(step)
        np.testing.assert_array_equal(true_demand, expected)
        observed.append(observed_demand)

    observations = np.stack(observed)
    assert np.all(observations >= 0.0)
    assert np.any(observations[:, :2] == 0.0)
    assert np.any(observations[:, :2] > 0.0)
    noisy.reset(seed=53)
    np.testing.assert_array_equal(noisy.sample(0)[1], observations[0])


def test_pettingzoo_parallel_api() -> None:
    parallel_api_test(FleetEnv(), num_cycles=30)

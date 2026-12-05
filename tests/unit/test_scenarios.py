"""Verify the calibrated rate schedules and their closed-loop oracle benchmark."""

from __future__ import annotations

import pickle
from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray

from horizon_mcf.allocator.mcf import MinCostFlowDispatcher
from horizon_mcf.contracts import DispatchAction, Stage1Planner, TransitBatch
from horizon_mcf.runner.benchmarks import VALIDATION_SEEDS
from horizon_mcf.runner.loop import HorizonMCFController, run_episode
from horizon_mcf.simulator.baselines import ProportionalGreedyAllocator
from horizon_mcf.simulator.scenarios import (
    ClairvoyantOracle,
    ClairvoyantOraclePlanner,
    PhaseWindow,
    ScenarioSpec,
    get_benchmark_scenarios,
    verify_scenario_solvability,
)


_EPISODE_STEPS = {
    "stable": 300,
    "drift": 400,
    "shock": 400,
    "shock_in_drift": 1_000,
    "false_alarm": 300,
    "long_run": 5_000,
}
_DELAYED_SCENARIOS = ("shock_in_drift", "long_run")


@pytest.fixture(scope="module")
def catalog() -> dict[str, ScenarioSpec]:
    return get_benchmark_scenarios()


def _episode_rates(spec: ScenarioSpec) -> NDArray[np.float64]:
    return np.column_stack((spec.base_rates, spec.true_future_rates(0, spec.steps - 1)))


def test_catalog_has_exactly_six_regimes(catalog: dict[str, ScenarioSpec]) -> None:
    assert {name: spec.steps for name, spec in catalog.items()} == _EPISODE_STEPS


@pytest.mark.parametrize("name", _EPISODE_STEPS)
def test_phase_coverage_and_expected_capacity(
    catalog: dict[str, ScenarioSpec], name: str
) -> None:
    spec = catalog[name]
    assert spec.name == name
    env = spec.env_factory(seed=27)
    obs = env.observation
    obs.validate_invariants()
    assert obs.step == 0
    assert 8 <= obs.num_zones == spec.num_zones <= 10
    assert 40 <= obs.total_vehicles == spec.total_vehicles <= 60
    assert obs.capacity_c == spec.capacity_c
    assert env.max_cycles == spec.steps
    expected_delay = 0.15 if name in _DELAYED_SCENARIOS else 0.0
    assert env.transit_delay_probability == spec.transit_delay_probability == expected_delay
    assert spec.phases[0].start_step == 0
    assert spec.phases[-1].end_step == spec.steps
    assert len({phase.name for phase in spec.phases}) == len(spec.phases)
    for phase in spec.phases:
        assert 0 <= phase.start_step < phase.end_step <= spec.steps
    for prev, current in zip(spec.phases, spec.phases[1:]):
        assert prev.end_step == current.start_step

    rates = _episode_rates(spec)
    assert rates.shape == (spec.num_zones, spec.steps)
    assert rates.dtype == np.float64
    assert np.all(np.isfinite(rates))
    assert np.all(rates >= 0.0)
    audit = verify_scenario_solvability(spec)
    full_capacity = spec.total_vehicles * spec.capacity_c
    local_capacity = full_capacity / spec.num_zones
    expected_utilization = rates.sum(axis=0).max() / full_capacity
    assert audit["max_citywide_utilization"] == pytest.approx(expected_utilization)
    assert audit["max_citywide_utilization"] <= 0.93
    assert audit["peak_local_overload_ratio"] == pytest.approx(rates.max() / local_capacity)
    # A stationary whole-vehicle assignment can cover the means at every step.
    assert np.all(np.ceil(rates / spec.capacity_c).sum(axis=0) <= spec.total_vehicles)
    if spec.shock_step is not None:
        assert audit["peak_local_overload_ratio"] >= 2.5
        assert np.all(rates[list(spec.shock_zones), spec.shock_step] >= 2.5 * local_capacity)


@pytest.mark.parametrize("start,end", [(-1, 1), (1, 1), (2, 1), (False, 1), (0, 1.5)])
def test_phase_boundary_validation(start: int, end: int) -> None:
    with pytest.raises(ValueError, match="boundaries"):
        PhaseWindow("bad", start, end)


def test_stable_and_drift_have_calibrated_load(catalog: dict[str, ScenarioSpec]) -> None:
    stable, drift = catalog["stable"], catalog["drift"]
    stable_rates = _episode_rates(stable)
    expected = np.broadcast_to(stable.base_rates[:, None], stable_rates.shape)
    np.testing.assert_allclose(stable_rates, expected)
    assert verify_scenario_solvability(stable)["max_citywide_utilization"] == pytest.approx(0.60)

    rates = _episode_rates(drift)
    halfway = drift.num_zones // 2
    np.testing.assert_allclose(rates[:halfway, -1], 0.70 * drift.base_rates[:halfway])
    np.testing.assert_allclose(rates[halfway:, -1], 1.30 * drift.base_rates[halfway:])
    assert np.all(np.diff(rates[:halfway], axis=1) < 0)
    assert np.all(np.diff(rates[halfway:], axis=1) > 0)
    np.testing.assert_allclose(rates.sum(axis=0), drift.base_rates.sum())
    assert verify_scenario_solvability(drift)["max_citywide_utilization"] <= 0.85


def test_persistent_shock_requires_reallocation_with_spare_citywide_capacity(
    catalog: dict[str, ScenarioSpec],
) -> None:
    spec = catalog["shock"]
    assert spec.shock_step == 150
    assert spec.phases == (
        PhaseWindow("calm", 0, 150),
        PhaseWindow("shock_onset", 150, 165),
        PhaseWindow("shock_impact", 165, 210),
        PhaseWindow("persistent_stabilization", 210, 400),
    )
    assert 1 <= len(spec.shock_zones) <= 2
    rates = _episode_rates(spec)
    start = spec.shock_step
    pre_shock = np.broadcast_to(spec.base_rates[:, None], rates[:, :start].shape)
    np.testing.assert_allclose(rates[:, :start], pre_shock)

    shocked = spec.base_rates.copy()
    shocked[list(spec.shock_zones)] *= 5.0
    post_shock = rates[:, start:]
    np.testing.assert_allclose(post_shock, np.broadcast_to(shocked[:, None], post_shock.shape))
    capacity = spec.capacity_c * spec.total_vehicles
    post_shock_utilization = post_shock.sum(axis=0) / capacity
    assert np.all((0.80 < post_shock_utilization) & (post_shock_utilization < 0.92))
    local_capacity = capacity / spec.num_zones
    assert np.all(shocked[list(spec.shock_zones)] >= 2.5 * local_capacity)
    assert verify_scenario_solvability(spec)["max_citywide_utilization"] == pytest.approx(0.81)


def test_compound_shock_overlays_ongoing_spatial_drift(
    catalog: dict[str, ScenarioSpec],
) -> None:
    spec = catalog["shock_in_drift"]
    assert spec.shock_step == 500
    assert spec.phases == (
        PhaseWindow("calm", 0, 100),
        PhaseWindow("drift_pre", 100, 500),
        PhaseWindow("shock_impact", 500, 560),
        PhaseWindow("recovery", 560, 700),
        PhaseWindow("drift_post", 700, 1_000),
    )
    rates = _episode_rates(spec)
    for step in (99, 100, 499, 500, 530, 559, 560, 700, 999):
        drift = 0.30 * max(0, step - 100) / 899
        expected = spec.base_rates * np.array([1.0 - drift] * 4 + [1.0 + drift] * 4)
        if 500 <= step < 560:
            expected[list(spec.shock_zones)] *= 5.0
        np.testing.assert_allclose(rates[:, step], expected)


def test_false_alarm_spikes_last_one_step_each(catalog: dict[str, ScenarioSpec]) -> None:
    spec = catalog["false_alarm"]
    rates = _episode_rates(spec)
    changed_steps = np.flatnonzero(np.any(rates != spec.base_rates[:, None], axis=0))
    np.testing.assert_array_equal(changed_steps, [100, 200])
    for step in changed_steps:
        expected = spec.base_rates.copy()
        expected[list(spec.shock_zones)] *= 5.0
        np.testing.assert_array_equal(rates[:, step], expected)


def test_long_run_reverses_drift_and_shocks_both_groups(catalog: dict[str, ScenarioSpec]) -> None:
    spec = catalog["long_run"]
    rates = _episode_rates(spec)
    assert spec.shock_step == 1_400
    assert spec.shock_zones == (4,)
    # The first drift favors zones 4..7 and the reverse favors zones 0..3.
    np.testing.assert_allclose(rates[4:, 1_600], 1.30 * spec.base_rates[4:])
    np.testing.assert_allclose(rates[:4, 1_600], 0.70 * spec.base_rates[:4])
    np.testing.assert_allclose(rates[:4, 3_900], 1.30 * spec.base_rates[:4])
    np.testing.assert_allclose(rates[4:, 3_900], 0.70 * spec.base_rates[4:])
    fair_share = spec.total_vehicles * spec.capacity_c / spec.num_zones
    for start, end, zone in ((1_400, 1_600, 4), (3_700, 3_900, 0)):
        np.testing.assert_allclose(rates[zone, start:end], 5.0 * rates[zone, end])
        assert rates[zone, start] >= 2.5 * fair_share
        assert rates[zone, start - 1] < rates[zone, start]
    np.testing.assert_array_equal(rates[:, -1], rates[:, 3_900])


@pytest.mark.parametrize("name", _DELAYED_SCENARIOS)
def test_delayed_scenarios_replay_bit_for_bit(catalog: dict[str, ScenarioSpec], name: str) -> None:
    spec = catalog[name]
    env, replay = spec.env_factory(seed=42), spec.env_factory(seed=42)
    assert pickle.dumps(env.current_state) == pickle.dumps(replay.current_state)

    transit_matrix = env.observation.transit_matrix
    observed_delays: set[int] = set()
    for step in range(spec.steps):
        # Reuse each route only after its previous trip must have arrived.
        origin = step % spec.num_zones
        dest = (origin + 1) % spec.num_zones
        flows = np.diag(env.observation.idle_vehicles)
        if flows[origin, origin]:
            flows[origin, origin] -= 1
            flows[origin, dest] = 1

        action = DispatchAction(flows)
        state, metrics = env.step_dispatch(action)
        assert pickle.dumps((state, metrics)) == pickle.dumps(replay.step_dispatch(action))
        if flows[origin, dest]:
            remaining_eta = next(
                (
                    batch.eta
                    for batch in state.observation.in_transit
                    if (batch.origin, batch.dest) == (origin, dest)
                ),
                0,
            )
            nominal_eta_after_tick = int(transit_matrix[origin, dest]) - 1
            observed_delays.add(remaining_eta - nominal_eta_after_tick)

    assert observed_delays == {0, 1}
    assert not env.agents and not replay.agents


def test_env_samples_the_scheduled_rates_and_handles_terminal_snapshot(
    catalog: dict[str, ScenarioSpec],
) -> None:
    spec = catalog["shock"]
    seed = 23
    env = spec.env_factory(seed=seed)
    replay = spec.env_factory()
    replay.reset(seed=seed)
    np.testing.assert_array_equal(
        replay.observation.observed_demand, env.observation.observed_demand
    )
    # The first draw from FleetEnv's RNG is the seed passed to the demand generator.
    reference_rng = np.random.default_rng(int(np.random.default_rng(seed).integers(2**63)))
    rates = _episode_rates(spec)
    initial_state = replay.current_state
    np.testing.assert_array_equal(initial_state.true_demand, reference_rng.poisson(rates[:, 0]))

    for step in range(1, spec.steps + 1):
        state, _ = env.step_dispatch(DispatchAction(np.diag(env.observation.idle_vehicles)))
        rate = rates[:, min(step, spec.steps - 1)]
        np.testing.assert_array_equal(state.true_demand, reference_rng.poisson(rate))
    assert env.observation.step == spec.steps
    assert not env.agents
    tail = spec.true_future_rates(spec.steps - 2, 5)
    np.testing.assert_array_equal(tail, np.repeat(rates[:, -1:], 5, axis=1))
    assert spec.true_future_rates(0, 0).shape == (spec.num_zones, 0)


def test_oracle_normalizes_future_rates_and_weights_arrivals_by_eta(
    catalog: dict[str, ScenarioSpec],
) -> None:
    spec = replace(catalog["shock"], capacity_c=1.5)
    planner = ClairvoyantOraclePlanner(spec, H_max=3)
    assert isinstance(planner, Stage1Planner)
    original = spec.env_factory(seed=19).observation
    idle = original.idle_vehicles.copy()
    idle[0] -= 6
    idle[3] -= 4
    obs = replace(
        original,
        step=148,
        queues=np.arange(spec.num_zones, dtype=np.float64),
        idle_vehicles=idle,
        in_transit=(
            TransitBatch(0, 1, 2, 2),
            TransitBatch(0, 1, 3, 3),
            TransitBatch(0, 2, 1, 4),
            TransitBatch(3, 4, 4, 1),
        ),
    )
    obs.validate_invariants()
    plan = planner.plan(obs)
    fc = np.stack([snapshot.forecasts for snapshot in plan.zone_snapshots])
    expected = np.repeat(spec.base_rates[:, None], 3, axis=1)
    expected[0, 1:] *= 5.0  # The first lead is step 149, then the shock starts at 150.
    np.testing.assert_array_equal(fc, expected)
    incoming = np.zeros(spec.num_zones)
    incoming[1] = 2 * (2 / 3) + 3 * (1 / 3)  # ETA-weighted credit; the ETA-4 batch is beyond H_max=3
    incoming[4] = 4
    discounted_rate = np.average(expected, axis=1, weights=[1.0, 0.95, 0.95**2])
    target = np.maximum(0.0, (obs.queues / 3 + discounted_rate) / obs.capacity_c - incoming)
    np.testing.assert_allclose(plan.continuous_targets, target)
    assert plan.continuous_targets[1] > 0.0
    assert plan.continuous_targets[4] == 0.0
    np.testing.assert_array_equal(plan.trusted_horizons, 3)
    for snapshot, zone_target in zip(plan.zone_snapshots, target):
        assert snapshot.trusted_leads.all()
        assert snapshot.aci_buffer == 0.0
        assert snapshot.continuous_target == pytest.approx(zone_target)

    planner.reset()
    changed_noise = replace(obs, observed_demand=obs.observed_demand + 100.0)
    np.testing.assert_array_equal(
        planner.plan(changed_noise).continuous_targets, plan.continuous_targets
    )


def test_cli_oracle_binds_the_current_scenario(catalog: dict[str, ScenarioSpec]) -> None:
    oracle = ClairvoyantOracle()
    for name in ("stable", "long_run"):
        spec = catalog[name]
        env = spec.env_factory(seed=31)
        oracle.bind_env(env)
        oracle.reset()
        obs = env.observation
        action = oracle.act(obs)
        controller = HorizonMCFController(ClairvoyantOraclePlanner(spec), MinCostFlowDispatcher())
        expected = controller.act(obs)
        np.testing.assert_array_equal(action.flows, expected.flows)
        plan = oracle.last_stage1_output
        assert plan is not None
        np.testing.assert_array_equal(
            plan.zone_snapshots[0].forecasts, spec.true_future_rates(0, 5)[0]
        )


def test_oracle_recovers_and_improves_shock_fulfilment_on_validation_seeds(
    catalog: dict[str, ScenarioSpec],
) -> None:
    spec = catalog["shock"]
    assert spec.shock_step is not None
    post_shock_steps = spec.steps - spec.shock_step
    recovery_count = 0
    fulfilment_gains: list[float] = []
    for seed in VALIDATION_SEEDS:
        oracle = HorizonMCFController(ClairvoyantOraclePlanner(spec), MinCostFlowDispatcher())
        baseline = ProportionalGreedyAllocator()
        oracle_result = run_episode(
            spec.env_factory(), oracle, seed, spec.shock_step, list(spec.shock_zones)
        )
        baseline_result = run_episode(
            spec.env_factory(), baseline, seed, spec.shock_step, list(spec.shock_zones)
        )
        np.testing.assert_array_equal(
            oracle_result.steps_df["requests_arrived"], baseline_result.steps_df["requests_arrived"]
        )
        np.testing.assert_array_equal(oracle_result.steps_df["mean_trusted_horizon"], 5.0)
        recovered = oracle_result.summary["recovered"]
        recovery_steps = oracle_result.summary["recovery_steps"]
        if recovered:
            assert 0 <= recovery_steps < post_shock_steps
            recovery_count += 1
        else:
            assert np.isnan(recovery_steps)
        oracle_fulfilment = oracle_result.summary["overall_fulfilment"]
        baseline_fulfilment = baseline_result.summary["overall_fulfilment"]
        fulfilment_gains.append(oracle_fulfilment - baseline_fulfilment)
    assert recovery_count > len(VALIDATION_SEEDS) // 2
    assert np.mean(fulfilment_gains) > 0.0

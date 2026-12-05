"""Unit and closed-loop tests for the ACI newsvendor buffer and HorizonStage1Planner."""

from __future__ import annotations

import numpy as np
import pytest

from horizon_mcf.allocator.mcf import MinCostFlowDispatcher
from horizon_mcf.contracts import FleetObservation, Stage1Planner, TransitBatch
from horizon_mcf.forecasting.targets import (
    ACINewsvendorBuffer,
    HorizonStage1Planner,
    compute_eta_weighted_arrivals,
    compute_horizon_targets,
)
from horizon_mcf.runner.loop import HorizonMCFController, run_episode
from horizon_mcf.simulator.demand import PoissonDemandGenerator
from horizon_mcf.simulator.env import FleetEnv

N = 3
H = 5


def _obs(
    demand: float | np.ndarray = 10.0,
    queue: float = 0.0,
    in_transit: tuple[TransitBatch, ...] = (),
    capacity: float = 2.0,
) -> FleetObservation:
    d = np.full(N, demand, dtype=np.float64) if np.isscalar(demand) else np.asarray(demand, float)
    transit = np.full((N, N), 2, dtype=np.int64)
    np.fill_diagonal(transit, 0)
    moving = sum(b.count for b in in_transit)
    idle = np.array([10, 10, 10 - moving], dtype=np.int64)
    return FleetObservation(
        step=0,
        num_zones=N,
        total_vehicles=int(idle.sum()) + moving,
        capacity_c=capacity,
        observed_demand=d,
        queues=np.full(N, queue),
        idle_vehicles=idle,
        in_transit=in_transit,
        transit_matrix=transit,
    )


def _warm(planner: HorizonStage1Planner, steps: int = 30) -> None:
    for t in range(steps):
        planner.plan(_obs(10.0 + 3.0 * np.sin(t / 2.0)))


def test_protocol_compliance() -> None:
    assert isinstance(HorizonStage1Planner(), Stage1Planner)


def test_output_shapes_and_ranges() -> None:
    p = HorizonStage1Planner()
    for t in range(40):
        out = p.plan(_obs(10.0 + (t % 4), queue=3.0))
        assert len(out.zone_snapshots) == N
        assert out.continuous_targets.shape == (N,)
        assert out.continuous_targets.dtype == np.float64
        assert np.all(out.continuous_targets >= 0.0)
        assert out.trusted_horizons.dtype == np.int64
        assert np.all((out.trusted_horizons >= 0) & (out.trusted_horizons <= H))
        for i, s in enumerate(out.zone_snapshots):
            assert s.zone_id == i
            assert s.forecasts.shape == (H,)
            assert s.aci_buffer >= 0.0
            assert s.continuous_target == out.continuous_targets[i]


@pytest.mark.parametrize("forced", [0, 5])
def test_forced_horizon_sequence(forced: int) -> None:
    p = HorizonStage1Planner(forced_horizon=forced)
    rng = np.random.default_rng(0)
    for _ in range(25):
        out = p.plan(_obs(rng.uniform(5.0, 25.0, size=N)))
    obs = _obs(np.array([30.0, 12.0, 4.0]), queue=1.0)
    out = p.plan(obs)
    gamma = np.array([0.95**k for k in range(H)])
    for i, s in enumerate(out.zone_snapshots):
        assert s.trusted_horizon == forced
        seq = np.full(H, obs.observed_demand[i]) if forced == 0 else s.forecasts
        if forced == 0:
            assert not np.allclose(s.forecasts, obs.observed_demand[i])  # RLS would differ
        expected = max(0.0, (1.0 / H + float(gamma @ seq) / gamma.sum() + s.aci_buffer / H) / 2.0)
        assert s.continuous_target == pytest.approx(expected)


def test_forced_horizon_validation() -> None:
    for bad in (-1, 6, True):
        with pytest.raises(ValueError):
            HorizonStage1Planner(forced_horizon=bad)  # type: ignore[arg-type]


def test_arriving_vehicles_reduce_and_clamp_target() -> None:
    base_p, arr_p, big_p = (HorizonStage1Planner(forced_horizon=0) for _ in range(3))
    base = base_p.plan(_obs(10.0)).continuous_targets
    some = (TransitBatch(origin=0, dest=1, count=2, eta=3),)
    reduced = arr_p.plan(_obs(10.0, in_transit=some)).continuous_targets
    assert reduced[1] == pytest.approx(base[1] - 2.0 * 0.6)  # ETA 3 of H=5 -> credit 0.6
    assert reduced[0] == pytest.approx(base[0])
    huge = (TransitBatch(origin=0, dest=1, count=10, eta=1),)
    assert big_p.plan(_obs(10.0, in_transit=huge)).continuous_targets[1] == 0.0
    # eta beyond H_max does not count
    late = (TransitBatch(origin=0, dest=1, count=2, eta=H + 1),)
    far = HorizonStage1Planner(forced_horizon=0).plan(_obs(10.0, in_transit=late))
    assert far.continuous_targets[1] == pytest.approx(base[1])


@pytest.mark.parametrize(("eta", "credit"), [(1, 1.0), (2, 0.8), (3, 0.6), (4, 0.4), (5, 0.2), (6, 0.0)])
def test_eta_weighted_arrival_credit(eta: int, credit: float) -> None:
    obs = _obs(10.0, in_transit=(TransitBatch(origin=0, dest=1, count=3, eta=eta),))
    arr = compute_eta_weighted_arrivals(obs, H)
    assert arr.dtype == np.float64
    np.testing.assert_allclose(arr, [0.0, 3.0 * credit, 0.0], rtol=0, atol=1e-12)


def test_eta_weighted_arrivals_sum_batches() -> None:
    batches = tuple(TransitBatch(origin=0, dest=1, count=1, eta=e) for e in range(1, 7))
    arr = compute_eta_weighted_arrivals(_obs(10.0, in_transit=batches), H)
    assert arr[1] == pytest.approx(1.0 + 0.8 + 0.6 + 0.4 + 0.2, abs=1e-12)
    with pytest.raises(ValueError):
        compute_eta_weighted_arrivals(_obs(10.0), 0)


@pytest.mark.parametrize("gamma", [1.0, 0.95, 0.5, 0.01])
@pytest.mark.parametrize("mu", [0.0, 3.7, 25.0])
def test_stationary_calibration_target_is_mu_over_c(gamma: float, mu: float) -> None:
    capacity = 2.0
    obs = _obs(mu, queue=0.0, capacity=capacity)
    targets = compute_horizon_targets(
        obs,
        np.full((N, H), mu),
        np.array([0, 3, 5], dtype=np.int64),  # forecast, fallback and blended paths
        buffers=np.zeros(N),
        H_max=H,
        discount_gamma=gamma,
    )
    np.testing.assert_allclose(targets, mu / capacity, rtol=0, atol=1e-12)


def test_planner_cold_start_horizon_zero_and_warmup_exposed() -> None:
    p = HorizonStage1Planner(warmup_steps=7)
    assert p.warmup_steps == 7
    horizons = [p.plan(_obs(10.0)).trusted_horizons for _ in range(7 + H + 3)]
    np.testing.assert_array_equal(horizons[0], 0)
    np.testing.assert_array_equal(horizons[-1], H)


def test_aci_warmup_is_zero_and_buffer_nonnegative() -> None:
    aci = ACINewsvendorBuffer(tau=3)
    assert np.isnan(aci.empirical_coverage)
    for _ in range(3):
        assert aci.update(5.0, 15.0) == 0.0
    # Over-prediction -> negative residuals -> buffer clamps at 0.
    for _ in range(20):
        assert aci.update(5.0, 100.0) == 0.0


def test_aci_adapts_upward_under_underprediction() -> None:
    aci = ACINewsvendorBuffer(tau=2)
    buffers, alphas = [], []
    for t in range(80):
        buffers.append(aci.update(10.0 + (t % 3), 8.0))  # actual ~21-23 vs pred 8
        alphas.append(aci.alpha)
    assert buffers[0] == 0.0
    assert buffers[-1] > 10.0
    assert min(alphas) < aci.alpha_target  # early misses push alpha down
    assert 0.0 <= aci.empirical_coverage <= 1.0
    assert len(aci.residuals) <= 200


def test_aci_coverage_near_target_on_stationary_noise() -> None:
    rng = np.random.default_rng(1)
    aci = ACINewsvendorBuffer(tau=1)
    for _ in range(1500):
        aci.update(float(rng.normal(20.0, 3.0)), 20.0)
    assert 0.80 <= aci.empirical_coverage <= 0.97


def test_planner_exposes_coverage_and_reset() -> None:
    p = HorizonStage1Planner()
    _warm(p, 40)
    assert all(0.0 <= b.empirical_coverage <= 1.0 for b in p.aci_buffers)
    p.reset()
    assert p.aci_buffers == ()
    assert p.plan(_obs()).trusted_horizons.shape == (N,)


def test_closed_loop_shock_contracts_horizon() -> None:
    steps, shock = 150, 75
    env = FleetEnv(
        num_zones=8,
        total_vehicles=50,
        capacity_c=1.0,
        demand_generator=PoissonDemandGenerator(
            np.full(8, 0.85 * 50 / 8),
            scenario="shock",
            shock_step=shock,
            shock_zones=(0,),
            observation_noise_std=0.25,
        ),
        max_cycles=steps,
    )
    ctrl = HorizonMCFController(HorizonStage1Planner(), MinCostFlowDispatcher())
    res = run_episode(env, ctrl, seed=42, shock_step=shock, shock_zones=[0])  # validates invariants each step

    assert len(res.steps_df) == steps
    hist = res.stage1_history
    z0 = np.array([o.trusted_horizons[0] for o in hist])
    assert z0[shock : shock + 10].min() < H
    assert z0[shock : shock + 10].min() < z0[40:shock].mean()
    assert np.isfinite(res.summary["detection_delay"])
    assert all(np.all(o.continuous_targets >= 0.0) for o in hist)

"""Unit and smoke tests for Stage 1 ablation planners (FastAdaptingRLS & CUSUMReset)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from horizon_mcf.allocator.mcf import MinCostFlowDispatcher
from horizon_mcf.contracts import FleetObservation, Stage1Planner, TransitBatch
from horizon_mcf.forecasting.ablations import (
    CUSUMResetPlanner,
    FastAdaptingRLSPlanner,
    compute_horizon_targets,
)
from horizon_mcf.forecasting import targets as targets_mod
from horizon_mcf.runner.loop import HorizonMCFController, run_episode
from horizon_mcf.simulator.demand import PoissonDemandGenerator
from horizon_mcf.simulator.env import FleetEnv


def _make_obs(
    observed_demand: np.ndarray | list[float],
    *,
    step: int = 0,
    queues: np.ndarray | list[float] | None = None,
    idle: np.ndarray | list[int] | None = None,
    in_transit: tuple[TransitBatch, ...] = (),
    capacity_c: float = 2.0,
) -> FleetObservation:
    d = np.asarray(observed_demand, dtype=np.float64)
    n = d.size
    q = np.zeros(n, dtype=np.float64) if queues is None else np.asarray(queues, dtype=np.float64)
    idle_arr = (
        np.full(n, 4, dtype=np.int64) if idle is None else np.asarray(idle, dtype=np.int64)
    )
    transit = np.ones((n, n), dtype=np.int64)
    np.fill_diagonal(transit, 0)
    total_v = int(idle_arr.sum()) + sum(b.count for b in in_transit)
    return FleetObservation(
        step=step,
        num_zones=n,
        total_vehicles=total_v,
        capacity_c=capacity_c,
        observed_demand=d,
        queues=q,
        idle_vehicles=idle_arr,
        in_transit=in_transit,
        transit_matrix=transit,
    )


class TestProtocolCompliance:
    def test_ablation_planners_implement_stage1_protocol(self) -> None:
        assert isinstance(FastAdaptingRLSPlanner(), Stage1Planner)
        assert isinstance(CUSUMResetPlanner(), Stage1Planner)


class TestComputeHorizonTargets:
    def test_blends_trusted_forecasts_with_observed_fallback_and_subtracts_arrivals(self) -> None:
        # 3 zones, H_max = 4, gamma = 0.5, capacity_c = 2.0 -> denom = 8.0
        obs = _make_obs(
            observed_demand=[4.0, 4.0, 4.0],
            queues=[2.0, 0.0, 0.0],
            idle=[3, 3, 3],
            in_transit=(
                TransitBatch(origin=0, dest=1, count=1, eta=2),
                TransitBatch(origin=0, dest=2, count=9, eta=4),
            ),
            capacity_c=2.0,
        )
        forecasts = np.array(
            [
                [10.0, 10.0, 10.0, 10.0],  # zone 0: H=4 -> all forecasts
                [10.0, 10.0, 10.0, 10.0],  # zone 1: H=2 -> leads 1,2 forecast; 3,4 observed (4.0)
                [10.0, 10.0, 10.0, 10.0],  # zone 2: H=0 -> all observed (4.0), clamped at 0
            ],
            dtype=np.float64,
        )
        effective_horizons = np.array([4, 2, 0], dtype=np.int64)
        buffers = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        weights = np.array([1.0, 0.5, 0.25, 0.125])

        targets = compute_horizon_targets(
            obs,
            forecasts,
            effective_horizons,
            buffers=buffers,
            H_max=4,
            discount_gamma=0.5,
        )

        w_sum = float(weights.sum())  # 1.875
        # Rates in requests/step: queue/H, discounted demand / sum(w), buffer/H; then / c.
        # Arrivals: ETA j counts (H - j + 1) / H -> ETA 2 of H=4 = 0.75, ETA 4 = 0.25.
        expected_z0 = (2.0 / 4 + float(np.dot([10.0] * 4, weights)) / w_sum + 1.0 / 4) / 2.0
        expected_z1 = (float(np.dot([10.0, 10.0, 4.0, 4.0], weights)) / w_sum) / 2.0 - 0.75
        expected_z2 = max(0.0, (float(np.dot([4.0] * 4, weights)) / w_sum) / 2.0 - 9 * 0.25)

        assert targets.dtype == np.float64
        assert targets == pytest.approx([expected_z0, expected_z1, expected_z2])
        assert targets == pytest.approx([5.375, 3.65, 0.0])
        assert expected_z2 == 0.0

    def test_single_shared_implementation(self) -> None:
        assert compute_horizon_targets is targets_mod.compute_horizon_targets


class TestFastAdaptingRLSPlanner:
    def test_stays_ungated_and_updates_weights_faster_than_slow_rls(self) -> None:
        fast = FastAdaptingRLSPlanner(forgetting_factor=0.90, H_max=5)
        slow = FastAdaptingRLSPlanner(forgetting_factor=0.995, H_max=5)

        rng = np.random.default_rng(123)
        for step in range(40):
            val = float(rng.poisson(10.0))
            obs = _make_obs([val, 10.0], step=step)
            out_fast = fast.plan(obs)
            slow.plan(obs)

            assert np.array_equal(out_fast.trusted_horizons, np.array([5, 5], dtype=np.int64))
            assert all(snap.trusted_horizon == 5 for snap in out_fast.zone_snapshots)
            assert all(bool(snap.trusted_leads.all()) for snap in out_fast.zone_snapshots)
            assert all(
                not snap.window_frozen and snap.steps_frozen == 0
                for snap in out_fast.zone_snapshots
            )
            assert np.all(out_fast.continuous_targets >= 0.0)

        assert fast.rls is not None and slow.rls is not None
        fast_pre_w = fast.rls.zones[0].weights.copy()
        slow_pre_w = slow.rls.zones[0].weights.copy()

        # Persistent 5x step jump on zone 0: fast forgetting adapts weights far more rapidly
        # while remaining strictly ungated (trusted_horizon == H_max).
        for step in range(40, 65):
            obs = _make_obs([50.0, 10.0], step=step)
            out_fast = fast.plan(obs)
            slow.plan(obs)
            assert np.array_equal(out_fast.trusted_horizons, np.array([5, 5], dtype=np.int64))
            assert all(bool(snap.trusted_leads.all()) for snap in out_fast.zone_snapshots)

        fast_delta = float(np.linalg.norm(fast.rls.zones[0].weights - fast_pre_w))
        slow_delta = float(np.linalg.norm(slow.rls.zones[0].weights - slow_pre_w))
        assert fast_delta > slow_delta

    def test_lower_post_jump_forecast_error_from_identical_pre_jump_state(self) -> None:
        # Start both planners from an identical converged mean-reverting pre-jump state
        # so the forgetting factor (0.90 vs. 0.995) is isolated cleanly on a 5x step jump.
        fast = FastAdaptingRLSPlanner(forgetting_factor=0.90, H_max=5)
        slow = FastAdaptingRLSPlanner(forgetting_factor=0.995, H_max=5)

        for step in range(15):
            obs = _make_obs([10.0, 10.0], step=step)
            fast.plan(obs)
            slow.plan(obs)

        assert fast.rls is not None and slow.rls is not None
        mean_rev_w = np.tile(np.array([1.0, 0.0, 0.0, 0.0, 0.0]), (5, 1))
        shared_cov = np.tile(np.eye(5) * 0.1, (5, 1, 1))
        for planner in (fast, slow):
            assert planner.rls is not None
            planner.rls.zones[0].weights[:] = mean_rev_w
            planner.rls.zones[0].covs[:] = shared_cov

        fast_errors: list[float] = []
        slow_errors: list[float] = []
        for step in range(15, 30):
            obs = _make_obs([50.0, 10.0], step=step)
            out_fast = fast.plan(obs)
            out_slow = slow.plan(obs)
            if step >= 16:
                fast_errors.append(abs(50.0 - float(out_fast.zone_snapshots[0].forecasts[0])))
                slow_errors.append(abs(50.0 - float(out_slow.zone_snapshots[0].forecasts[0])))

        assert float(np.mean(fast_errors)) < float(np.mean(slow_errors))


class TestCUSUMResetPlanner:
    def test_calm_regime_stays_trusted_then_trips_resets_and_recovers_on_5x_shift(self) -> None:
        h_max = 5
        cooldown = 5
        threshold = 5.0
        planner = CUSUMResetPlanner(
            forgetting_factor=0.995,
            H_max=h_max,
            k_slack=0.5,
            cusum_threshold=threshold,
            cooldown_steps=cooldown,
            warmup_steps=20,
        )

        rng = np.random.default_rng(42)

        # Phase 1: 60 steps of calm Poisson demand (rate 10.0) across 2 zones.
        for step in range(60):
            demand = rng.poisson([10.0, 10.0]).astype(np.float64)
            out = planner.plan(_make_obs(demand, step=step))
            assert np.array_equal(out.trusted_horizons, np.array([h_max, h_max], dtype=np.int64))
            for snap in out.zone_snapshots:
                assert not snap.window_frozen
                assert snap.steps_frozen == 0
                assert np.allclose(snap.thresholds, threshold)

        assert planner.rls is not None
        # Confirm zone 0's RLS weights have actually learned away from initial [0, 1, 0, 0, 0].
        initial_weights = np.tile(np.array([0.0, 1.0, 0.0, 0.0, 0.0]), (h_max, 1))
        pre_shock_weights = planner.rls.zones[0].weights.copy()
        assert not np.allclose(pre_shock_weights, initial_weights)

        # Phase 2: Sustained 5x shift on zone 0 (10 -> 50), zone 1 remains calm (10).
        trip_step: int | None = None
        horizons_z0: list[int] = []
        frozen_z0: list[bool] = []
        steps_frozen_z0: list[int] = []

        for step in range(60, 85):
            demand = np.array([float(rng.poisson(50.0)), float(rng.poisson(10.0))])
            out = planner.plan(_make_obs(demand, step=step))
            snap0, snap1 = out.zone_snapshots[0], out.zone_snapshots[1]

            horizons_z0.append(snap0.trusted_horizon)
            frozen_z0.append(snap0.window_frozen)
            steps_frozen_z0.append(snap0.steps_frozen)

            # Unshocked zone 1 remains unaffected and trusted.
            assert snap1.trusted_horizon == h_max
            assert not snap1.window_frozen

            if trip_step is None and snap0.trusted_horizon == 0:
                trip_step = step
                # Immediately on trip, zone 0's RLS weights were reset back to initial persistence.
                assert np.allclose(planner.rls.zones[0].weights, initial_weights)
                assert np.allclose(
                    planner.rls.zones[0].covs,
                    np.tile(np.eye(5) * 0.1, (h_max, 1, 1)),
                )

        assert trip_step is not None
        assert trip_step <= 62  # Prompt detection on a 5x shift

        offset = trip_step - 60
        # Exactly `cooldown` consecutive steps held at trusted_horizon == 0 with countdown.
        assert horizons_z0[offset : offset + cooldown] == [0] * cooldown
        assert frozen_z0[offset : offset + cooldown] == [True] * cooldown
        assert steps_frozen_z0[offset : offset + cooldown] == list(range(cooldown, 0, -1))

        # Immediately after cooldown completes, trusted_horizon recovers to H_max.
        assert horizons_z0[offset + cooldown] == h_max
        assert frozen_z0[offset + cooldown] is False
        assert steps_frozen_z0[offset + cooldown] == 0


class TestACIParity:
    @pytest.mark.parametrize("factory", [FastAdaptingRLSPlanner, CUSUMResetPlanner])
    def test_use_aci_default_exposes_coverage_and_buffers(self, factory: type) -> None:
        planner = factory()
        assert planner.use_aci is True
        assert np.isnan(planner.empirical_coverage)
        rng = np.random.default_rng(5)
        for step in range(40):
            out = planner.plan(_make_obs(rng.poisson([10.0, 10.0]).astype(np.float64), step=step))
            assert all(s.aci_buffer >= 0.0 for s in out.zone_snapshots)
            assert np.all(out.continuous_targets >= 0.0)
        assert 0.0 <= planner.empirical_coverage <= 1.0
        assert len(planner._aci) == 2
        assert all(isinstance(b, targets_mod.ACINewsvendorBuffer) for b in planner._aci)
        planner.reset()
        assert np.isnan(planner.empirical_coverage)

    @pytest.mark.parametrize("factory", [FastAdaptingRLSPlanner, CUSUMResetPlanner])
    def test_aci_buffer_enters_target_and_can_be_disabled(self, factory: type) -> None:
        def obs_at(d: np.ndarray, step: int) -> FleetObservation:
            # Travel time 3 -> tau = 3, so the ACI window covers unobserved future demand.
            transit = np.full((2, 2), 3, dtype=np.int64)
            np.fill_diagonal(transit, 0)
            return replace(_make_obs(d, step=step), transit_matrix=transit)

        on, off = factory(), factory(use_aci=False)
        rng = np.random.default_rng(11)
        for step in range(60):
            obs = obs_at(rng.poisson([20.0, 20.0]).astype(np.float64), step)
            out_on = on.plan(obs)
            out_off = off.plan(obs)
            assert all(s.aci_buffer == 0.0 for s in out_off.zone_snapshots)
        assert np.isnan(off.empirical_coverage)
        assert [b.tau for b in on._aci] == [3, 3]
        buf = np.array([s.aci_buffer for s in out_on.zone_snapshots])
        assert np.all(buf > 0.0)
        fc = np.stack([s.forecasts for s in out_on.zone_snapshots])
        expected = compute_horizon_targets(obs, fc, out_on.trusted_horizons, buf, H_max=5)
        np.testing.assert_allclose(out_on.continuous_targets, expected, rtol=1e-12)


class TestClosedLoopAblationSmoke:
    @pytest.mark.parametrize(
        ("planner_factory", "expect_detection"),
        [
            (FastAdaptingRLSPlanner, False),
            (CUSUMResetPlanner, True),
        ],
    )
    def test_120_step_fleet_env_shock_smoke(
        self,
        planner_factory: type[FastAdaptingRLSPlanner] | type[CUSUMResetPlanner],
        expect_detection: bool,
    ) -> None:
        num_zones = 8
        total_vehicles = 50
        base_rates = np.full(num_zones, 0.85 * total_vehicles / num_zones)
        demand_gen = PoissonDemandGenerator(
            base_rates,
            scenario="shock",
            shock_step=60,
            shock_zones=(0,),
            observation_noise_std=0.2,
        )
        env = FleetEnv(
            num_zones=num_zones,
            total_vehicles=total_vehicles,
            capacity_c=1.0,
            demand_generator=demand_gen,
            max_cycles=120,
        )
        controller = HorizonMCFController(planner_factory(), MinCostFlowDispatcher())

        result = run_episode(
            env,
            controller,
            seed=7,
            shock_step=60,
            shock_zones=[0],
        )

        assert len(result.steps_df) == 120
        assert 0.0 <= result.summary["overall_fulfilment"] <= 1.0
        assert 0.0 < result.summary["jains_index"] <= 1.0
        assert result.summary["p95_latency_ms"] < 20.0

        if expect_detection:
            assert np.isfinite(result.summary["detection_delay"])
            assert 0.0 <= result.summary["detection_delay"] <= 5.0
        else:
            assert np.allclose(result.steps_df["mean_trusted_horizon"].to_numpy(), 5.0)
            assert result.summary["false_alarm_rate"] == pytest.approx(0.0)
            assert np.isnan(result.summary["detection_delay"])

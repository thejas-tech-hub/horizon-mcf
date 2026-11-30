"""End-to-end integration smoke tests and metric edge-case verification."""

from __future__ import annotations

import math

import numpy as np
import pytest

from horizon_mcf.allocator.mcf import MinCostFlowDispatcher
from horizon_mcf.contracts import (
    BaseAllocator,
    Stage1Output,
    Stage1Planner,
    ZoneGateSnapshot,
)
from horizon_mcf.runner.loop import (
    HorizonMCFController,
    StubStage1Planner,
    compute_gate_diagnostics,
    compute_jains_index,
    compute_queue_drift_slope,
    compute_recovery_steps,
    run_episode,
)
from horizon_mcf.simulator.demand import DemandScenario, PoissonDemandGenerator
from horizon_mcf.simulator.env import FleetEnv


def _make_env(
    scenario: DemandScenario,
    *,
    steps: int = 200,
    shock_step: int = 100,
    shock_zones: tuple[int, ...] = (0,),
) -> FleetEnv:
    num_zones = 8
    total_vehicles = 50
    capacity_c = 1.0
    base_rates = np.full(num_zones, 0.85 * capacity_c * total_vehicles / num_zones)
    demand_gen = PoissonDemandGenerator(
        base_rates,
        scenario=scenario,
        shock_step=shock_step,
        shock_zones=shock_zones,
        observation_noise_std=0.25,
    )
    return FleetEnv(
        num_zones=num_zones,
        total_vehicles=total_vehicles,
        capacity_c=capacity_c,
        demand_generator=demand_gen,
        max_cycles=steps,
    )


def _make_stage1_output(horizons: list[int], h_max: int = 5) -> Stage1Output:
    snaps = []
    for z, h in enumerate(horizons):
        leads = np.array([k < h for k in range(h_max)], dtype=np.bool_)
        snaps.append(
            ZoneGateSnapshot(
                zone_id=z,
                forecasts=np.ones(h_max, dtype=np.float64),
                trusted_leads=leads,
                trusted_horizon=h,
                window_frozen=h < h_max,
                steps_frozen=1 if h < h_max else 0,
                normalized_errors=np.zeros(h_max, dtype=np.float64),
                thresholds=np.ones(h_max, dtype=np.float64),
                aci_buffer=0.0,
                continuous_target=1.0,
            )
        )
    return Stage1Output(
        zone_snapshots=tuple(snaps),
        continuous_targets=np.ones(len(horizons), dtype=np.float64),
        trusted_horizons=np.array(horizons, dtype=np.int64),
    )


class TestProtocolCompliance:
    def test_stub_and_controller_protocols(self) -> None:
        stub = StubStage1Planner()
        ctrl = HorizonMCFController(stub, MinCostFlowDispatcher())
        assert isinstance(stub, Stage1Planner)
        assert isinstance(ctrl, BaseAllocator)


class TestEndToEndSmoke:
    @pytest.mark.parametrize("scenario", ["stable", "shock"])
    def test_200_step_episode_metrics_and_conservation(self, scenario: DemandScenario) -> None:
        shock_step = 100 if scenario == "shock" else None
        shock_zones = [0] if scenario == "shock" else None

        env = _make_env(scenario, steps=200, shock_step=100, shock_zones=(0,))
        controller = HorizonMCFController(StubStage1Planner(), MinCostFlowDispatcher())

        result = run_episode(
            env,
            controller,
            seed=42,
            shock_step=shock_step,
            shock_zones=shock_zones,
        )

        df = result.steps_df
        assert len(df) == 200
        assert list(df.columns) == [
            "step",
            "requests_arrived",
            "requests_served",
            "fulfilment_rate",
            "total_queue",
            "jains_index",
            "mean_trusted_horizon",
            "decision_latency_ms",
        ]
        assert df["step"].tolist() == list(range(200))
        assert (df["requests_arrived"] >= 0.0).all()
        assert (df["requests_served"] >= 0.0).all()
        assert ((df["fulfilment_rate"] >= 0.0) & (df["fulfilment_rate"] <= 1.0)).all()
        assert (df["total_queue"] >= 0.0).all()
        assert ((df["jains_index"] > 0.0) & (df["jains_index"] <= 1.0)).all()
        assert np.allclose(df["mean_trusted_horizon"].to_numpy(), 5.0)
        assert (df["decision_latency_ms"] >= 0.0).all()
        assert len(result.stage1_history) == 200

        summary = result.summary
        assert 0.0 <= summary["overall_fulfilment"] <= 1.0
        assert 0.0 < summary["jains_index"] <= 1.0
        assert np.isfinite(summary["queue_drift_slope"])
        assert 0.0 <= summary["p50_latency_ms"] <= summary["p95_latency_ms"]
        assert summary["p95_latency_ms"] < 20.0
        assert isinstance(summary["git_commit"], str) and len(summary["git_commit"]) > 0
        assert summary["false_alarm_rate"] == pytest.approx(0.0)
        assert math.isnan(summary["detection_delay"])

        if scenario == "stable":
            assert math.isnan(summary["recovery_steps"])
        else:
            assert np.isfinite(summary["recovery_steps"])
            assert 0.0 <= summary["recovery_steps"] <= 100.0

    def test_deterministic_replay_same_seed(self) -> None:
        env1 = _make_env("shock", steps=200, shock_step=100, shock_zones=(0,))
        env2 = _make_env("shock", steps=200, shock_step=100, shock_zones=(0,))
        ctrl1 = HorizonMCFController(StubStage1Planner(), MinCostFlowDispatcher())
        ctrl2 = HorizonMCFController(StubStage1Planner(), MinCostFlowDispatcher())

        res1 = run_episode(env1, ctrl1, seed=7, shock_step=100, shock_zones=[0])
        res2 = run_episode(env2, ctrl2, seed=7, shock_step=100, shock_zones=[0])

        deterministic_cols = [
            "step",
            "requests_arrived",
            "requests_served",
            "fulfilment_rate",
            "total_queue",
            "jains_index",
            "mean_trusted_horizon",
        ]
        np.testing.assert_allclose(
            res1.steps_df[deterministic_cols].to_numpy(),
            res2.steps_df[deterministic_cols].to_numpy(),
        )
        assert res1.summary["overall_fulfilment"] == pytest.approx(
            res2.summary["overall_fulfilment"]
        )
        assert res1.summary["recovery_steps"] == pytest.approx(res2.summary["recovery_steps"])
        assert res1.summary["jains_index"] == pytest.approx(res2.summary["jains_index"])
        assert res1.summary["queue_drift_slope"] == pytest.approx(
            res2.summary["queue_drift_slope"]
        )


class TestMetricHelpers:
    def test_jains_index_edge_cases(self) -> None:
        assert compute_jains_index(np.array([0.0, 0.0, 0.0])) == pytest.approx(1.0)
        assert compute_jains_index(np.array([0.8, 0.8, 0.8])) == pytest.approx(1.0)
        assert compute_jains_index(np.array([1.0, 0.0, 0.0, 0.0])) == pytest.approx(0.25)

    def test_queue_drift_slope_exact_line(self) -> None:
        queues = np.array([1.0, 3.5, 6.0, 8.5, 11.0])
        assert compute_queue_drift_slope(queues) == pytest.approx(2.5)
        assert compute_queue_drift_slope(np.array([4.0])) == pytest.approx(0.0)

    def test_recovery_steps_exact_cases(self) -> None:
        # No shock -> NaN
        assert math.isnan(compute_recovery_steps(np.ones(50), shock_step=None))

        # Immediate recovery (no drop below baseline - 0.02) -> 0
        assert compute_recovery_steps(np.full(60, 0.95), shock_step=30) == pytest.approx(0.0)

        # Drops for 5 steps, has a 2-step false blip, drops again for 1 step, then recovers
        pre = [0.95] * 30
        post = [0.60, 0.70, 0.80, 0.94, 0.94, 0.85, 0.94, 0.95, 0.96, 0.95]
        # Indices after shock_step=30:
        # 0:0.60, 1:0.70, 2:0.80, 3:0.94, 4:0.94 (only 2 consecutive), 5:0.85,
        # 6:0.94, 7:0.95, 8:0.96 (3 consecutive starting at offset 6!)
        assert compute_recovery_steps(np.array(pre + post), shock_step=30) == pytest.approx(6.0)

        # Never recovers -> len - shock_step
        unrecovered = np.array([0.95] * 25 + [0.50] * 15)
        assert compute_recovery_steps(unrecovered, shock_step=25) == pytest.approx(15.0)

    def test_gate_diagnostics_false_alarm_and_detection_delay(self) -> None:
        # 10 steps, 3 zones, H_max = 5, shock at step 5 on zone 1.
        # Pre-shock steps 0..4 (5 steps * 3 zones = 15 zone-steps):
        # 3 alarms in pre-shock -> false_alarm_rate = 3 / 15 = 0.2
        history = [
            _make_stage1_output([5, 5, 5]),  # step 0: 0 alarms
            _make_stage1_output([3, 5, 5]),  # step 1: 1 alarm
            _make_stage1_output([5, 4, 2]),  # step 2: 2 alarms
            _make_stage1_output([5, 5, 5]),  # step 3: 0 alarms
            _make_stage1_output([5, 5, 5]),  # step 4: 0 alarms
            _make_stage1_output([5, 5, 5]),  # step 5 (shock): none dropped
            _make_stage1_output([2, 5, 5]),  # step 6: non-shocked zone 0 drops (ignore)
            _make_stage1_output([5, 1, 5]),  # step 7: shocked zone 1 drops -> delay = 2
            _make_stage1_output([5, 1, 5]),  # step 8
        ]
        diag = compute_gate_diagnostics(history, shock_step=5, shock_zones=[1])
        assert diag["false_alarm_rate"] == pytest.approx(3.0 / 15.0)
        assert diag["detection_delay"] == pytest.approx(2.0)

        # No shock -> detection_delay is NaN, false_alarm_rate covers all 9*3=27 zone-steps (6 drops)
        diag_stable = compute_gate_diagnostics(history, shock_step=None, shock_zones=None)
        assert diag_stable["false_alarm_rate"] == pytest.approx(6.0 / 27.0)
        assert math.isnan(diag_stable["detection_delay"])

        # Empty history -> both NaN
        diag_empty = compute_gate_diagnostics([], shock_step=5, shock_zones=[1])
        assert math.isnan(diag_empty["false_alarm_rate"])
        assert math.isnan(diag_empty["detection_delay"])

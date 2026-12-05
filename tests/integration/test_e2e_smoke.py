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
from horizon_mcf.forecasting.targets import HorizonStage1Planner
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
        assert summary["false_alarm_rate_max_zone"] == pytest.approx(0.0)
        assert summary["any_false_alarm_episode"] == pytest.approx(0.0)
        assert math.isnan(summary["detection_delay"])
        assert math.isnan(summary["detection_delay_first_zone"])
        assert math.isnan(summary["aci_empirical_coverage"])

        if scenario == "stable":
            assert math.isnan(summary["recovered"])
            assert math.isnan(summary["recovery_steps"])
            assert math.isnan(summary["shocked_zones_detected_frac"])
        else:
            assert isinstance(summary["recovered"], bool)
            assert summary["shocked_zones_detected_frac"] == pytest.approx(0.0)
            if summary["recovered"]:
                assert 0.0 <= summary["recovery_steps"] <= 100.0
            else:
                assert math.isnan(summary["recovery_steps"])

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
        assert res1.summary["recovered"] == res2.summary["recovered"]
        if res1.summary["recovered"]:
            assert res1.summary["recovery_steps"] == pytest.approx(
                res2.summary["recovery_steps"]
            )
        else:
            assert math.isnan(res1.summary["recovery_steps"])
            assert math.isnan(res2.summary["recovery_steps"])
        assert res1.summary["jains_index"] == pytest.approx(res2.summary["jains_index"])
        assert res1.summary["queue_drift_slope"] == pytest.approx(
            res2.summary["queue_drift_slope"]
        )

    def test_fixed_h_gate_diagnostics_are_nan_and_horizon_exports_aci_coverage(self) -> None:
        env_fixed = _make_env("shock", steps=80, shock_step=40, shock_zones=(0,))
        fixed_ctrl = HorizonMCFController(
            HorizonStage1Planner(forced_horizon=0), MinCostFlowDispatcher()
        )
        fixed_res = run_episode(env_fixed, fixed_ctrl, seed=3, shock_step=40, shock_zones=[0])
        for key in (
            "false_alarm_rate",
            "false_alarm_rate_max_zone",
            "any_false_alarm_episode",
            "detection_delay",
            "detection_delay_first_zone",
            "shocked_zones_detected_frac",
        ):
            assert math.isnan(fixed_res.summary[key]), f"Expected NaN for Fixed-H0 {key}"
        assert 0.0 <= fixed_res.summary["aci_empirical_coverage"] <= 1.0

        env_hmcf = _make_env("shock", steps=80, shock_step=40, shock_zones=(0,))
        hmcf_ctrl = HorizonMCFController(HorizonStage1Planner(), MinCostFlowDispatcher())
        hmcf_res = run_episode(env_hmcf, hmcf_ctrl, seed=3, shock_step=40, shock_zones=[0])
        assert np.isfinite(hmcf_res.summary["false_alarm_rate"])
        assert np.isfinite(hmcf_res.summary["false_alarm_rate_max_zone"])
        assert hmcf_res.summary["any_false_alarm_episode"] in (0.0, 1.0)
        assert 0.0 <= hmcf_res.summary["aci_empirical_coverage"] <= 1.0

    def test_run_episode_masks_warmup_plus_h_max_in_false_alarm_diagnostics(self) -> None:
        class _ColdStartMockPlanner:
            """Emits H < H_max strictly on steps 0..24 (warmup_steps=20 + H_max=5), then H=5."""

            H_max = 5
            warmup_steps = 20

            def __init__(self) -> None:
                self._t = 0

            def reset(self) -> None:
                self._t = 0

            def plan(self, obs) -> Stage1Output:
                h = 0 if self._t < 20 else (self._t - 20 if self._t < 25 else 5)
                self._t += 1
                return _make_stage1_output([h] * obs.num_zones, h_max=self.H_max)

        env = _make_env("stable", steps=60)
        ctrl = HorizonMCFController(_ColdStartMockPlanner(), MinCostFlowDispatcher())
        res = run_episode(env, ctrl, seed=11)

        # Steps 0..24 (including lead-5 calibration steps 20..24) must be masked out.
        assert res.summary["false_alarm_rate"] == pytest.approx(0.0)
        assert res.summary["false_alarm_rate_max_zone"] == pytest.approx(0.0)
        assert res.summary["any_false_alarm_episode"] == pytest.approx(0.0)

        # Verify real HorizonStage1Planner on a calm episode also avoids false alarms on steps 20..24.
        env_real = _make_env("stable", steps=60)
        real_ctrl = HorizonMCFController(HorizonStage1Planner(), MinCostFlowDispatcher())
        real_res = run_episode(env_real, real_ctrl, seed=11)
        assert real_res.summary["false_alarm_rate"] == pytest.approx(0.0)


class TestMetricHelpers:
    def test_jains_index_edge_cases(self) -> None:
        assert compute_jains_index(np.array([0.0, 0.0, 0.0])) == pytest.approx(1.0)
        assert compute_jains_index(np.array([0.8, 0.8, 0.8])) == pytest.approx(1.0)
        assert compute_jains_index(np.array([1.0, 0.0, 0.0, 0.0])) == pytest.approx(0.25)

    def test_queue_drift_slope_exact_line(self) -> None:
        queues = np.array([1.0, 3.5, 6.0, 8.5, 11.0])
        assert compute_queue_drift_slope(queues) == pytest.approx(2.5)
        assert compute_queue_drift_slope(np.array([4.0])) == pytest.approx(0.0)

    def test_recovery_steps_censored_and_exact_cases(self) -> None:
        # No shock -> (NaN, False)
        steps_none, rec_none = compute_recovery_steps(np.ones(50), shock_step=None)
        assert math.isnan(steps_none) and rec_none is False

        # Immediate recovery (no drop below baseline - 0.02) -> (0.0, True)
        steps_imm, rec_imm = compute_recovery_steps(np.full(60, 0.95), shock_step=30)
        assert steps_imm == pytest.approx(0.0) and rec_imm is True

        # Drops, has a 2-step false blip, drops again, then 3 consecutive steps >= baseline - 0.02
        pre = [0.95] * 30
        post = [0.60, 0.70, 0.80, 0.94, 0.94, 0.85, 0.94, 0.95, 0.96, 0.95]
        steps_rec, rec_flag = compute_recovery_steps(np.array(pre + post), shock_step=30)
        assert steps_rec == pytest.approx(6.0) and rec_flag is True

        # Censored: never recovers before episode end -> (NaN, False), NOT len - shock_step
        unrecovered = np.array([0.95] * 25 + [0.50] * 15)
        steps_cens, rec_cens = compute_recovery_steps(unrecovered, shock_step=25)
        assert math.isnan(steps_cens) and rec_cens is False

    def test_gate_diagnostics_warmup_per_zone_and_multi_zone_detection(self) -> None:
        # 10 steps, 3 zones, H_max = 5, shock at step 5 on zones [1, 2].
        # Step 0 has warmup noise on zone 0; steps 1..4 are post-warmup pre-shock (4 * 3 = 12 zone-steps):
        #   zone 0: 1 alarm / 4 steps = 0.25
        #   zone 1: 2 alarms / 4 steps = 0.50  (max zone)
        #   zone 2: 0 alarms / 4 steps = 0.00
        # Total pre-shock post-warmup alarms = 3 / 12 = 0.25.
        # Post-shock (step >= 5):
        #   step 6: zone 0 drops (non-shocked -> ignored)
        #   step 7: zone 1 drops -> delay = 2
        #   step 9: zone 2 drops -> delay = 4
        #   mean detection_delay = 3.0, first = 2.0, detected_frac = 1.0.
        history = [
            _make_stage1_output([0, 0, 0]),  # step 0 (warmup -> excluded when warmup_steps=1)
            _make_stage1_output([3, 5, 5]),  # step 1: z0 alarm
            _make_stage1_output([5, 4, 5]),  # step 2: z1 alarm
            _make_stage1_output([5, 4, 5]),  # step 3: z1 alarm
            _make_stage1_output([5, 5, 5]),  # step 4: calm
            _make_stage1_output([5, 5, 5]),  # step 5 (shock): none dropped
            _make_stage1_output([2, 5, 5]),  # step 6: non-shocked z0 drops
            _make_stage1_output([5, 1, 5]),  # step 7: shocked z1 drops (delay=2)
            _make_stage1_output([5, 1, 5]),  # step 8
            _make_stage1_output([5, 1, 2]),  # step 9: shocked z2 drops (delay=4)
        ]
        diag = compute_gate_diagnostics(history, shock_step=5, shock_zones=[1, 2], warmup_steps=1)
        assert diag["false_alarm_rate"] == pytest.approx(3.0 / 12.0)
        assert diag["false_alarm_rate_max_zone"] == pytest.approx(0.50)
        assert diag["any_false_alarm_episode"] == pytest.approx(1.0)
        assert diag["detection_delay"] == pytest.approx(3.0)
        assert diag["detection_delay_first_zone"] == pytest.approx(2.0)
        assert diag["shocked_zones_detected_frac"] == pytest.approx(1.0)

        # Partial detection: truncate before step 9 so only zone 1 of [1, 2] triggers.
        diag_partial = compute_gate_diagnostics(
            history[:9], shock_step=5, shock_zones=[1, 2], warmup_steps=1
        )
        assert diag_partial["detection_delay"] == pytest.approx(2.0)
        assert diag_partial["detection_delay_first_zone"] == pytest.approx(2.0)
        assert diag_partial["shocked_zones_detected_frac"] == pytest.approx(0.5)

        # No shock -> detection fields NaN
        diag_stable = compute_gate_diagnostics(history, shock_step=None, shock_zones=None, warmup_steps=1)
        assert np.isfinite(diag_stable["false_alarm_rate"])
        assert math.isnan(diag_stable["detection_delay"])
        assert math.isnan(diag_stable["detection_delay_first_zone"])
        assert math.isnan(diag_stable["shocked_zones_detected_frac"])

        # Empty history -> all NaN
        diag_empty = compute_gate_diagnostics([], shock_step=5, shock_zones=[1])
        assert all(math.isnan(v) for v in diag_empty.values())

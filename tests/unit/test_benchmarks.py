"""Unit and smoke tests for benchmark seed splits, phase attribution, paired stats, and plots."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from horizon_mcf.allocator.mcf import MinCostFlowDispatcher
from horizon_mcf.runner.benchmarks import (
    TEST_SEEDS,
    VALIDATION_SEEDS,
    BenchmarkScenario,
    PhaseWindow,
    compute_oracle_capture_ratio,
    compute_paired_comparison,
    compute_phase_metrics,
    generate_benchmark_plots,
    run_benchmark_suite,
)
from horizon_mcf.runner.loop import HorizonMCFController, StubStage1Planner
from horizon_mcf.simulator.baselines import ProportionalGreedyAllocator
from horizon_mcf.simulator.demand import DemandScenario, PoissonDemandGenerator
from horizon_mcf.simulator.env import FleetEnv


class TestSeedRegistries:
    def test_validation_and_test_seeds_are_disjoint(self) -> None:
        assert VALIDATION_SEEDS == tuple(range(0, 10))
        assert TEST_SEEDS == tuple(range(1000, 1030))
        assert len(VALIDATION_SEEDS) == 10
        assert len(TEST_SEEDS) == 30
        assert set(VALIDATION_SEEDS).isdisjoint(TEST_SEEDS)


class TestPairedComparison:
    def test_known_diffs_student_t_ci_wilcoxon_and_win_rate(self) -> None:
        seeds = [0, 1, 2, 3, 4, 5]
        base = np.array([0.80, 0.82, 0.78, 0.85, 0.79, 0.81], dtype=np.float64)
        diffs = np.array([0.04, 0.06, 0.02, 0.08, 0.05, 0.05], dtype=np.float64)
        target = base + diffs

        rows = []
        for s, b_val, t_val in zip(seeds, base, target):
            rows.append(
                {
                    "scenario": "shock",
                    "controller": "Base",
                    "seed": s,
                    "overall_fulfilment": b_val,
                    "recovery_steps": 30.0,
                }
            )
            rows.append(
                {
                    "scenario": "shock",
                    "controller": "Target",
                    "seed": s,
                    "overall_fulfilment": t_val,
                    "recovery_steps": 20.0,
                }
            )
        # Deliberately shuffle rows so alignment by seed is genuinely tested.
        raw_df = pd.DataFrame(rows).iloc[::-1].reset_index(drop=True)

        comp = compute_paired_comparison(
            raw_df,
            target_controller="Target",
            baseline_controller="Base",
            metric="overall_fulfilment",
            scenario="shock",
        )

        expected_mean = float(np.mean(diffs))
        expected_median = float(np.median(diffs))
        expected_se = float(np.std(diffs, ddof=1) / np.sqrt(len(diffs)))
        t_crit = float(stats.t.ppf(0.975, df=len(diffs) - 1))
        expected_half = t_crit * expected_se
        expected_p = float(stats.wilcoxon(diffs, zero_method="wilcox", alternative="two-sided").pvalue)

        assert comp["mean_diff"] == pytest.approx(expected_mean)
        assert comp["median_diff"] == pytest.approx(expected_median)
        assert comp["ci95_low"] == pytest.approx(expected_mean - expected_half)
        assert comp["ci95_high"] == pytest.approx(expected_mean + expected_half)
        # Verify exact Student-t CI is strictly wider than normal 1.96 approximation for n=6.
        assert expected_half > 1.96 * expected_se
        assert comp["wilcoxon_pvalue"] == pytest.approx(expected_p)
        assert comp["win_rate"] == pytest.approx(1.0)

        # Lower-is-better metric: Target (20) < Base (30) should give win_rate == 1.0.
        rec_comp = compute_paired_comparison(
            raw_df,
            target_controller="Target",
            baseline_controller="Base",
            metric="recovery_steps",
            scenario="shock",
        )
        assert rec_comp["mean_diff"] == pytest.approx(-10.0)
        assert rec_comp["win_rate"] == pytest.approx(1.0)

    def test_all_zero_diffs_handled_safely(self) -> None:
        rows = []
        for s in range(5):
            rows.append(
                {"scenario": "stable", "controller": "A", "seed": s, "overall_fulfilment": 0.9}
            )
            rows.append(
                {"scenario": "stable", "controller": "B", "seed": s, "overall_fulfilment": 0.9}
            )
        raw_df = pd.DataFrame(rows)
        comp = compute_paired_comparison(raw_df, "A", "B", "overall_fulfilment", "stable")

        assert comp["mean_diff"] == pytest.approx(0.0)
        assert comp["median_diff"] == pytest.approx(0.0)
        assert comp["ci95_low"] == pytest.approx(0.0)
        assert comp["ci95_high"] == pytest.approx(0.0)
        assert comp["wilcoxon_pvalue"] == pytest.approx(1.0)
        assert comp["win_rate"] == pytest.approx(0.0)

    def test_mismatched_or_duplicate_seeds_raise_value_error(self) -> None:
        mismatched = pd.DataFrame(
            [
                {"scenario": "shock", "controller": "A", "seed": 0, "overall_fulfilment": 0.9},
                {"scenario": "shock", "controller": "A", "seed": 1, "overall_fulfilment": 0.9},
                {"scenario": "shock", "controller": "B", "seed": 0, "overall_fulfilment": 0.8},
                {"scenario": "shock", "controller": "B", "seed": 2, "overall_fulfilment": 0.8},
            ]
        )
        with pytest.raises(ValueError, match="pair 1-to-1"):
            compute_paired_comparison(mismatched, "A", "B", "overall_fulfilment", "shock")

        duplicated = pd.DataFrame(
            [
                {"scenario": "shock", "controller": "A", "seed": 0, "overall_fulfilment": 0.9},
                {"scenario": "shock", "controller": "A", "seed": 0, "overall_fulfilment": 0.95},
                {"scenario": "shock", "controller": "B", "seed": 0, "overall_fulfilment": 0.8},
            ]
        )
        with pytest.raises(ValueError, match="Duplicate seeds"):
            compute_paired_comparison(duplicated, "A", "B", "overall_fulfilment", "shock")


class TestOracleCaptureRatio:
    def test_normal_and_degenerate_cases(self) -> None:
        assert compute_oracle_capture_ratio(0.90, 0.80, 1.00) == pytest.approx(0.5)
        assert compute_oracle_capture_ratio(1.00, 0.80, 1.00) == pytest.approx(1.0)
        assert compute_oracle_capture_ratio(0.75, 0.80, 1.00) == pytest.approx(-0.25)

        assert math.isnan(compute_oracle_capture_ratio(0.85, 0.85, 0.85))
        assert math.isnan(compute_oracle_capture_ratio(0.85, 0.90, 0.80))
        assert math.isnan(compute_oracle_capture_ratio(float("nan"), 0.80, 0.95))


class TestPhaseMetrics:
    def test_exact_half_open_step_slicing_and_flow_fulfilment(self) -> None:
        steps = np.arange(35)
        # Phase [0, 10): arrived=10/step (sum 100), served=9/step (sum 90) -> flow=0.90
        # Phase [10, 20): arrived=20/step (sum 200), served=12/step (sum 120) -> flow=0.60
        #   (deliberately set fulfilment_rate=0.30 to verify flow ratio, not backlog ratio, is used)
        # Phase [20, 30): arrived=10/step (sum 100), served=8/step (sum 80) -> flow=0.80
        # Phase [30, 35): arrived=0/step (sum 0), served=0/step -> flow=1.0
        arrived = np.where(steps < 10, 10.0, np.where(steps < 20, 20.0, np.where(steps < 30, 10.0, 0.0)))
        served = np.where(steps < 10, 9.0, np.where(steps < 20, 12.0, np.where(steps < 30, 8.0, 0.0)))
        step_ratio = np.where(steps < 10, 0.9, np.where(steps < 20, 0.3, np.where(steps < 30, 0.7, 1.0)))

        step_df = pd.DataFrame(
            {
                "step": steps,
                "requests_arrived": arrived,
                "requests_served": served,
                "fulfilment_rate": step_ratio,
                "jains_index": np.where(steps < 10, 0.95, np.where(steps < 20, 0.75, 0.85)),
                "total_queue": np.where(steps < 10, 1.0, np.where(steps < 20, 12.0, 4.0)),
                "mean_trusted_horizon": np.where(steps < 10, 5.0, np.where(steps < 20, 1.0, 3.0)),
            }
        )
        phases = (
            PhaseWindow("pre", 0, 10),
            PhaseWindow("shock", 10, 20),
            PhaseWindow("recovery", 20, 30),
            PhaseWindow("quiet", 30, 35),
            PhaseWindow("out_of_range", 35, 45),
        )
        metrics = compute_phase_metrics(step_df, phases)

        assert metrics["pre"] == pytest.approx(
            {
                "fulfilment": 0.9,
                "jains_index": 0.95,
                "mean_queue": 1.0,
                "mean_trusted_horizon": 5.0,
                "mean_step_service_ratio": 0.9,
            }
        )
        assert metrics["shock"] == pytest.approx(
            {
                "fulfilment": 0.6,
                "jains_index": 0.75,
                "mean_queue": 12.0,
                "mean_trusted_horizon": 1.0,
                "mean_step_service_ratio": 0.3,
            }
        )
        assert metrics["recovery"] == pytest.approx(
            {
                "fulfilment": 0.8,
                "jains_index": 0.85,
                "mean_queue": 4.0,
                "mean_trusted_horizon": 3.0,
                "mean_step_service_ratio": 0.7,
            }
        )
        assert metrics["quiet"]["fulfilment"] == pytest.approx(1.0)
        assert all(math.isnan(v) for v in metrics["out_of_range"].values())


class TestBenchmarkSuiteAndPlotsSmoke:
    def test_end_to_end_suite_and_plot_generation(self, tmp_path: Path) -> None:
        def _env_factory(scenario: DemandScenario):
            def _make() -> FleetEnv:
                base_rates = np.full(8, 0.85 * 50.0 / 8.0)
                gen = PoissonDemandGenerator(
                    base_rates,
                    scenario=scenario,
                    shock_step=30,
                    shock_zones=(0,),
                    observation_noise_std=0.2,
                )
                return FleetEnv(
                    num_zones=8,
                    total_vehicles=50,
                    capacity_c=1.0,
                    demand_generator=gen,
                    max_cycles=60,
                )

            return _make

        scenarios = {
            "stable": BenchmarkScenario(
                name="stable",
                env_factory=_env_factory("stable"),
                phases=(PhaseWindow("early", 0, 30), PhaseWindow("late", 30, 60)),
            ),
            "shock": BenchmarkScenario(
                name="shock",
                env_factory=_env_factory("shock"),
                phases=(PhaseWindow("pre_shock", 0, 30), PhaseWindow("post_shock", 30, 60)),
                shock_step=30,
                shock_zones=(0,),
            ),
        }
        controllers = {
            "ProportionalGreedy": ProportionalGreedyAllocator,
            "StubStage1": lambda: HorizonMCFController(
                StubStage1Planner(), MinCostFlowDispatcher()
            ),
        }

        out_dir = tmp_path / "bench_out"
        raw_df, phase_df = run_benchmark_suite(
            scenarios, controllers, seeds=[0, 1], output_dir=out_dir
        )

        # 2 scenarios * 2 controllers * 2 seeds = 8 episodes; 2 phases each = 16 phase rows
        assert len(raw_df) == 8
        assert len(phase_df) == 16
        assert set(raw_df["split"]) == {"validation"}
        assert {"git_commit", "overall_fulfilment", "jains_index", "p95_latency_ms"}.issubset(
            raw_df.columns
        )

        raw_csv = out_dir / "raw_episodes.csv"
        phase_csv = out_dir / "phase_metrics.csv"
        summary_md = out_dir / "summary_table.md"
        assert raw_csv.is_file() and raw_csv.stat().st_size > 0
        assert phase_csv.is_file() and phase_csv.stat().st_size > 0
        assert summary_md.is_file() and "StubStage1" in summary_md.read_text(encoding="utf-8")

        # Synthetic shock trace showing trusted horizon collapse and lag-by-lag recovery.
        steps = np.arange(60)
        horizons = np.full(60, 5.0)
        horizons[30:35] = 0.0
        horizons[35:38] = 1.0
        horizons[38:41] = 2.0
        horizons[41:44] = 3.0
        horizons[44:47] = 4.0
        trace_df = pd.DataFrame(
            {
                "step": steps,
                "zone_demand": np.where(steps >= 30, 25.0, 5.0),
                "zone_queue": np.where(steps >= 30, np.maximum(0.0, 15.0 - 0.4 * (steps - 30)), 0.5),
                "trusted_horizon": horizons,
            }
        )
        trace_df.attrs["shock_step"] = 30

        plot_dir = out_dir / "plots"
        plot_paths = generate_benchmark_plots(raw_df, phase_df, trace_df, plot_dir)
        expected_names = {
            "fulfilment_by_scenario.png",
            "phase_dominance_heatmap.png",
            "horizon_shock_response.png",
        }
        assert {p.name for p in plot_paths} == expected_names
        for path in plot_paths:
            assert path.is_file()
            header = path.read_bytes()[:8]
            assert header == b"\x89PNG\r\n\x1a\n"

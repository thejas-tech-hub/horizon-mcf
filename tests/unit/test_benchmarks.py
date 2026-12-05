"""Unit and smoke tests for benchmark seed splits, phase attribution, paired stats, and plots."""

from __future__ import annotations

import math
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from horizon_mcf.allocator.mcf import MinCostFlowDispatcher
from horizon_mcf.contracts import Stage1Output, ZoneGateSnapshot
from horizon_mcf.forecasting.targets import HorizonStage1Planner
from horizon_mcf.runner.benchmarks import (
    TEST_SEEDS,
    VALIDATION_SEEDS,
    BenchmarkScenario,
    PhaseWindow,
    _render_summary_markdown,
    compute_oracle_capture_ratio,
    compute_paired_comparison,
    compute_phase_metrics,
    evaluate_central_claim,
    generate_benchmark_plots,
    plot_per_lead_gate_trace,
    run_benchmark_suite,
    select_best_fixed_h_per_phase,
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
        assert expected_half > 1.96 * expected_se
        assert comp["wilcoxon_pvalue"] == pytest.approx(expected_p)
        assert comp["win_rate"] == pytest.approx(1.0)

        rec_comp = compute_paired_comparison(
            raw_df,
            target_controller="Target",
            baseline_controller="Base",
            metric="recovery_steps",
            scenario="shock",
        )
        assert rec_comp["mean_diff"] == pytest.approx(-10.0)
        assert rec_comp["win_rate"] == pytest.approx(1.0)

    def test_small_n_untied_wilcoxon_runs_without_normal_approx_warning(self) -> None:
        # Small sample (n = 6, no ties, plus one exact zero diff) must use exact Wilcoxon
        # without emitting SciPy's "Sample size too small for normal approximation" warning.
        rows = []
        base = [0.80, 0.81, 0.82, 0.79, 0.83, 0.80, 0.84]
        deltas = [0.0, 0.04, 0.06, 0.02, 0.08, 0.05, 0.03]
        for seed, (b, d) in enumerate(zip(base, deltas)):
            rows.append(
                {"scenario": "shock", "controller": "Base", "seed": seed, "overall_fulfilment": b}
            )
            rows.append(
                {
                    "scenario": "shock",
                    "controller": "Target",
                    "seed": seed,
                    "overall_fulfilment": b + d,
                }
            )
        raw_df = pd.DataFrame(rows)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            comp = compute_paired_comparison(
                raw_df, "Target", "Base", "overall_fulfilment", "shock"
            )
        normal_approx_warnings = [
            w for w in caught if "normal approximation" in str(w.message).lower()
        ]
        assert not normal_approx_warnings
        expected_p = float(
            stats.wilcoxon(
                np.array([0.04, 0.06, 0.02, 0.08, 0.05, 0.03]),
                zero_method="wilcox",
                alternative="two-sided",
                method="exact",
            ).pvalue
        )
        assert comp["wilcoxon_pvalue"] == pytest.approx(expected_p)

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
    def test_bounded_backlog_aware_phase_fulfilment_never_exceeds_one(self) -> None:
        # 35-step synthetic trajectory with physically exact queue conservation:
        #   Phase "shock"    [0, 10):  arrived=20/step (200), served=12/step (120) -> Q_end=80.0
        #                              Q_start=0 -> F_phase = 120 / (0 + 200) = 0.60
        #   Phase "recovery" [10, 20): arrived=10/step (100), served=15/step (150, draining 50 backlog!)
        #                              Naive served/arrived = 150/100 = 1.50 (>100%!),
        #                              Bounded backlog-aware F_phase = 150 / (80 + 100) = 150/180 = 5/6 <= 1.0!
        #                              Q_end = 80 + 100 - 150 = 30.0
        #   Phase "drain"    [20, 30): arrived=0/step (0), served=3/step (30) -> Q_end=0.0
        #                              Q_start=30 -> F_phase = 30 / (30 + 0) = 1.0
        #   Phase "quiet"    [30, 35): arrived=0, served=0, Q_start=0 -> denom=0 -> F_phase=1.0
        steps = np.arange(35)
        arrived = np.where(steps < 10, 20.0, np.where(steps < 20, 10.0, 0.0))
        served = np.where(steps < 10, 12.0, np.where(steps < 20, 15.0, np.where(steps < 30, 3.0, 0.0)))
        queues = np.cumsum(arrived - served)
        assert queues[9] == pytest.approx(80.0)
        assert queues[19] == pytest.approx(30.0)
        assert queues[29] == pytest.approx(0.0)

        step_ratio = np.where(steps < 10, 0.3, np.where(steps < 20, 0.5, 1.0))
        step_df = pd.DataFrame(
            {
                "step": steps,
                "requests_arrived": arrived,
                "requests_served": served,
                "fulfilment_rate": step_ratio,
                "jains_index": np.full(35, 0.9),
                "total_queue": queues,
                "mean_trusted_horizon": np.full(35, 4.0),
            }
        )
        phases = (
            PhaseWindow("shock", 0, 10),
            PhaseWindow("recovery", 10, 20),
            PhaseWindow("drain", 20, 30),
            PhaseWindow("quiet", 30, 35),
            PhaseWindow("out_of_range", 35, 45),
        )
        metrics = compute_phase_metrics(step_df, phases)

        assert metrics["shock"]["fulfilment"] == pytest.approx(120.0 / 200.0)
        assert metrics["shock"]["mean_step_service_ratio"] == pytest.approx(0.3)

        assert metrics["recovery"]["fulfilment"] == pytest.approx(150.0 / 180.0)
        assert 0.0 <= metrics["recovery"]["fulfilment"] <= 1.0
        assert metrics["recovery"]["mean_step_service_ratio"] == pytest.approx(0.5)

        assert metrics["drain"]["fulfilment"] == pytest.approx(1.0)
        assert metrics["quiet"]["fulfilment"] == pytest.approx(1.0)
        assert all(math.isnan(v) for v in metrics["out_of_range"].values())


class TestCentralClaimEvaluation:
    def test_select_best_fixed_h_and_evaluate_non_inferiority_verdicts(self) -> None:
        # Build synthetic validation phase table for selecting best Fixed-H per phase.
        val_rows = []
        for seed in range(6):
            # Phase A ("calm"): Fixed-H5 wins among Fixed-H (0.92 vs Fixed-H0 0.85)
            # Phase B ("shock"): Fixed-H0 wins among Fixed-H (0.88 vs Fixed-H5 0.78)
            # Phase C ("drift"): Fixed-H3 wins among Fixed-H (0.90 vs Fixed-H0 0.80)
            for phase, scores in (
                ("calm", {"Fixed-H0": 0.85, "Fixed-H3": 0.89, "Fixed-H5": 0.92, "HORIZON-MCF": 0.99}),
                ("shock", {"Fixed-H0": 0.88, "Fixed-H3": 0.82, "Fixed-H5": 0.78, "ProportionalGreedy": 0.99}),
                ("drift", {"Fixed-H0": 0.80, "Fixed-H3": 0.90, "Fixed-H5": 0.84, "ClairvoyantOracle": 1.00}),
            ):
                for ctrl, val in scores.items():
                    val_rows.append(
                        {
                            "scenario": "shock_in_drift",
                            "phase": phase,
                            "controller": ctrl,
                            "seed": seed,
                            "fulfilment": val,
                        }
                    )
        val_df = pd.DataFrame(val_rows)
        best_fixed = select_best_fixed_h_per_phase(val_df)
        assert best_fixed == {
            ("shock_in_drift", "calm"): "Fixed-H5",
            ("shock_in_drift", "shock"): "Fixed-H0",
            ("shock_in_drift", "drift"): "Fixed-H3",
        }

        # Held-out test phase table covering all three verdict outcomes:
        #   calm:  HORIZON-MCF beats Fixed-H5 by +0.030 ± tiny -> non_inferior=True, beats=True
        #   shock: HORIZON-MCF trails Fixed-H0 by -0.005 ± tiny -> non_inferior=True (within 2pp), beats=False
        #   drift: HORIZON-MCF trails Fixed-H3 by -0.050 ± tiny -> non_inferior=False, beats=False
        jitter = np.array([-0.002, -0.001, 0.0, 0.0, 0.001, 0.002])
        test_rows = []
        for idx, seed in enumerate(range(1000, 1006)):
            for phase, fixed_ctrl, base_val, delta in (
                ("calm", "Fixed-H5", 0.90, +0.030),
                ("shock", "Fixed-H0", 0.86, -0.005),
                ("drift", "Fixed-H3", 0.90, -0.050),
            ):
                test_rows.append(
                    {
                        "scenario": "shock_in_drift",
                        "phase": phase,
                        "controller": fixed_ctrl,
                        "seed": seed,
                        "fulfilment": base_val,
                    }
                )
                test_rows.append(
                    {
                        "scenario": "shock_in_drift",
                        "phase": phase,
                        "controller": "HORIZON-MCF",
                        "seed": seed,
                        "fulfilment": base_val + delta + jitter[idx],
                    }
                )
        test_df = pd.DataFrame(test_rows)
        report = evaluate_central_claim(
            test_df, best_fixed, target_controller="HORIZON-MCF", margin=0.02
        ).set_index("phase")

        assert report.loc["calm", "best_fixed_h"] == "Fixed-H5"
        assert bool(report.loc["calm", "non_inferior_2pp"]) is True
        assert bool(report.loc["calm", "beats_best_fixed"]) is True

        assert report.loc["shock", "best_fixed_h"] == "Fixed-H0"
        assert bool(report.loc["shock", "non_inferior_2pp"]) is True
        assert bool(report.loc["shock", "beats_best_fixed"]) is False

        assert report.loc["drift", "best_fixed_h"] == "Fixed-H3"
        assert bool(report.loc["drift", "non_inferior_2pp"]) is False
        assert bool(report.loc["drift", "beats_best_fixed"]) is False


class TestSummaryMarkdownAndOracleCapture:
    def test_censored_recovery_aci_and_oracle_capture_markdown(self) -> None:
        rows = []
        for seed in (0, 1):
            for ctrl, fulf, rec, rec_steps, aci in (
                ("ProportionalGreedy", 0.80, False, float("nan"), float("nan")),
                ("ProportionalMCF", 0.85, True, 20.0 + seed, float("nan")),
                ("HORIZON-MCF", 0.925, True, 12.0 + seed, 0.90),
                ("ClairvoyantOracle", 0.95, True, 8.0 + seed, float("nan")),
            ):
                rows.append(
                    {
                        "scenario": "shock",
                        "controller": ctrl,
                        "seed": seed,
                        "overall_fulfilment": fulf,
                        "recovered": rec,
                        "recovery_steps": rec_steps,
                        "jains_index": 0.95,
                        "false_alarm_rate": 0.0,
                        "detection_delay": 1.0,
                        "aci_empirical_coverage": aci,
                        "queue_drift_slope": 0.1,
                        "p95_latency_ms": 2.0,
                        "git_commit": "abc1234",
                    }
                )
        raw_df = pd.DataFrame(rows)
        md = _render_summary_markdown(raw_df, split="validation", num_seeds=2)

        assert "Recovery Steps (among recovered)" in md
        assert "conditional on recovered episodes only" in md
        assert "N/A (0% rec)" in md
        assert "(100% rec)" in md
        assert "ACI Cov." in md
        assert "0.9000" in md
        assert "## Oracle Capture Ratios" in md
        assert "unbuffered expected-rate stochastic reference" in md
        assert "oracle_capture_vs_greedy" in md
        assert "oracle_capture_vs_propmcf" in md
        # HORIZON-MCF vs Greedy: (0.925 - 0.80) / (0.95 - 0.80) = 0.8333
        assert "0.8333" in md
        # HORIZON-MCF vs PropMCF: (0.925 - 0.85) / (0.95 - 0.85) = 0.7500
        assert "0.7500" in md


class TestBenchmarkSuiteAndPlotsSmoke:
    def test_end_to_end_suite_central_claim_and_four_plots(self, tmp_path: Path) -> None:
        def _env_factory(scenario: DemandScenario):
            def _make() -> FleetEnv:
                base_rates = np.full(8, 0.60 * 50.0 / 8.0)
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
            "Fixed-H0": lambda: HorizonMCFController(
                HorizonStage1Planner(forced_horizon=0), MinCostFlowDispatcher()
            ),
            "Fixed-H5": lambda: HorizonMCFController(
                HorizonStage1Planner(forced_horizon=5), MinCostFlowDispatcher()
            ),
            "HORIZON-MCF": lambda: HorizonMCFController(
                HorizonStage1Planner(), MinCostFlowDispatcher()
            ),
            "StubStage1": lambda: HorizonMCFController(
                StubStage1Planner(), MinCostFlowDispatcher()
            ),
        }

        out_dir = tmp_path / "bench_out"
        raw_df, phase_df = run_benchmark_suite(
            scenarios, controllers, seeds=[0, 1], output_dir=out_dir
        )

        # 2 scenarios * 5 controllers * 2 seeds = 20 episodes; 2 phases each = 40 phase rows
        assert len(raw_df) == 20
        assert len(phase_df) == 40
        assert set(raw_df["split"]) == {"validation"}
        assert ((phase_df["fulfilment"] >= 0.0) & (phase_df["fulfilment"] <= 1.0)).all()
        assert {
            "git_commit",
            "overall_fulfilment",
            "recovered",
            "recovery_steps",
            "aci_empirical_coverage",
            "false_alarm_rate_max_zone",
            "any_false_alarm_episode",
            "detection_delay_first_zone",
            "shocked_zones_detected_frac",
        }.issubset(raw_df.columns)

        # Fixed-H controllers must have NaN gate diagnostics in raw_episodes.csv
        fixed_rows = raw_df.loc[raw_df["controller"].isin(["Fixed-H0", "Fixed-H5"])]
        assert fixed_rows["false_alarm_rate"].isna().all()
        assert fixed_rows["detection_delay"].isna().all()

        raw_csv = out_dir / "raw_episodes.csv"
        phase_csv = out_dir / "phase_metrics.csv"
        claim_csv = out_dir / "central_claim_report.csv"
        summary_md = out_dir / "summary_table.md"
        assert raw_csv.is_file() and raw_csv.stat().st_size > 0
        assert phase_csv.is_file() and phase_csv.stat().st_size > 0
        assert claim_csv.is_file() and claim_csv.stat().st_size > 0
        summary_text = summary_md.read_text(encoding="utf-8")
        assert "Central Claim: Phase-Level Non-Inferiority" in summary_text
        assert "ACI Cov." in summary_text

        # Synthetic shock trace + Stage1Output history for all 4 diagnostic plots.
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

        stage1_history: list[Stage1Output] = []
        for t in range(60):
            h_cur = int(horizons[t])
            is_frozen = 30 <= t < 44
            errs = np.full(5, 0.4, dtype=np.float64)
            if 30 <= t < 36:
                errs[:] = 6.0
            snap = ZoneGateSnapshot(
                zone_id=0,
                forecasts=np.full(5, 5.0),
                trusted_leads=np.array([k < h_cur for k in range(5)], dtype=np.bool_),
                trusted_horizon=h_cur,
                window_frozen=is_frozen,
                steps_frozen=(t - 29) if is_frozen else 0,
                normalized_errors=errs,
                thresholds=np.full(5, 2.0),
                aci_buffer=0.5,
                continuous_target=4.0,
            )
            stage1_history.append(
                Stage1Output(
                    zone_snapshots=(snap,),
                    continuous_targets=np.array([4.0]),
                    trusted_horizons=np.array([h_cur], dtype=np.int64),
                )
            )

        plot_dir = out_dir / "plots"
        plot_paths = generate_benchmark_plots(
            raw_df,
            phase_df,
            trace_df,
            plot_dir,
            sample_stage1_history=stage1_history,
            trace_zone_id=0,
            trace_shock_step=30,
        )
        expected_names = {
            "fulfilment_by_scenario.png",
            "phase_dominance_heatmap.png",
            "horizon_shock_response.png",
            "per_lead_gate_trace.png",
        }
        assert {p.name for p in plot_paths} == expected_names
        for path in plot_paths:
            assert path.is_file()
            assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        # Also test standalone plot_per_lead_gate_trace directly.
        direct_png = plot_per_lead_gate_trace(
            stage1_history, zone_id=0, shock_step=30, output_path=tmp_path / "direct_gate.png"
        )
        assert direct_png.is_file() and direct_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

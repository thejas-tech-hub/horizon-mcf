"""CLI entrypoint for held-out multi-seed benchmarking, paired stats, and plotting."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

# Allow direct invocation via `python scripts/run_benchmarks.py` without editable install.
_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from horizon_mcf.allocator.mcf import MinCostFlowDispatcher
from horizon_mcf.contracts import BaseAllocator, Stage1Output
from horizon_mcf.runner.benchmarks import (
    TEST_SEEDS,
    VALIDATION_SEEDS,
    BenchmarkScenario,
    PhaseWindow,
    compute_paired_comparison,
    generate_benchmark_plots,
    run_benchmark_suite,
    select_best_fixed_h_per_phase,
)
from horizon_mcf.runner.loop import HorizonMCFController, StubStage1Planner, run_episode
from horizon_mcf.simulator.demand import DemandScenario, PoissonDemandGenerator
from horizon_mcf.simulator.env import FleetEnv


def _discover_scenarios(steps: int) -> tuple[dict[str, Any], bool]:
    """Load calibrated scenarios from ``simulator/scenarios.py`` if merged, else build fallbacks.

    Returns ``(scenarios_dict, using_calibrated_scenarios)``.
    """
    try:
        from horizon_mcf.simulator import scenarios as scen_mod

        for attr in (
            "get_benchmark_scenarios",
            "build_scenarios",
            "get_scenarios",
            "make_scenarios",
        ):
            builder = getattr(scen_mod, attr, None)
            if callable(builder):
                loaded = builder()
                if isinstance(loaded, dict) and loaded:
                    return loaded, True
                if isinstance(loaded, (list, tuple)) and loaded:
                    return (
                        {str(getattr(s, "name", f"scenario_{i}")): s for i, s in enumerate(loaded)},
                        True,
                    )
        for attr in ("SCENARIOS", "SCENARIO_REGISTRY"):
            registry = getattr(scen_mod, attr, None)
            if isinstance(registry, dict) and registry:
                return dict(registry), True
    except ImportError:
        pass

    return _build_fallback_scenarios(steps=steps), False


def _build_fallback_scenarios(*, steps: int = 300) -> dict[str, BenchmarkScenario]:
    """Build 5 baseline scenarios using existing ``FleetEnv`` + ``PoissonDemandGenerator``."""
    num_zones = 8
    total_vehicles = 50
    capacity_c = 1.0
    base_rates = np.full(num_zones, 0.85 * capacity_c * total_vehicles / num_zones)
    shock_step = steps // 2
    shock_zones = (0,)

    def _make_factory(scenario_key: DemandScenario) -> Callable[[], FleetEnv]:
        def _factory() -> FleetEnv:
            gen = PoissonDemandGenerator(
                base_rates,
                scenario=scenario_key,
                shock_step=shock_step,
                shock_zones=shock_zones,
                observation_noise_std=0.25,
            )
            return FleetEnv(
                num_zones=num_zones,
                total_vehicles=total_vehicles,
                capacity_c=capacity_c,
                demand_generator=gen,
                max_cycles=steps,
            )

        return _factory

    t1 = max(1, steps // 3)
    t2 = max(t1 + 1, (2 * steps) // 3)
    post_shock_mid = min(steps, shock_step + max(1, (steps - shock_step) // 3))

    return {
        "stable": BenchmarkScenario(
            name="stable",
            env_factory=_make_factory("stable"),
            phases=(
                PhaseWindow("early", 0, t1),
                PhaseWindow("mid", t1, t2),
                PhaseWindow("late", t2, steps),
            ),
        ),
        "shock": BenchmarkScenario(
            name="shock",
            env_factory=_make_factory("shock"),
            phases=(
                PhaseWindow("pre_shock", 0, shock_step),
                PhaseWindow("shock_impact", shock_step, post_shock_mid),
                PhaseWindow("post_shock", post_shock_mid, steps),
            ),
            shock_step=shock_step,
            shock_zones=shock_zones,
        ),
        "drift": BenchmarkScenario(
            name="drift",
            env_factory=_make_factory("drift"),
            phases=(
                PhaseWindow("early_drift", 0, t1),
                PhaseWindow("mid_drift", t1, t2),
                PhaseWindow("late_drift", t2, steps),
            ),
        ),
        "shock_in_drift": BenchmarkScenario(
            name="shock_in_drift",
            env_factory=_make_factory("shock_in_drift"),
            phases=(
                PhaseWindow("pre_shock_drift", 0, shock_step),
                PhaseWindow("shock_impact", shock_step, post_shock_mid),
                PhaseWindow("post_shock_drift", post_shock_mid, steps),
            ),
            shock_step=shock_step,
            shock_zones=shock_zones,
        ),
        "false_alarm": BenchmarkScenario(
            name="false_alarm",
            env_factory=_make_factory("false_alarm"),
            phases=(
                PhaseWindow("pre_spike", 0, shock_step),
                PhaseWindow("spike_window", shock_step, min(steps, shock_step + 15)),
                PhaseWindow("post_spike", min(steps - 1, shock_step + 15), steps),
            ),
            shock_step=shock_step,
            shock_zones=shock_zones,
        ),
    }


def _discover_controllers(
    *, include_oracle: bool = True
) -> dict[str, Callable[[], BaseAllocator]]:
    """Auto-detect all merged baselines, Stage 1 planners, ablations, and oracle."""
    controllers: dict[str, Callable[[], BaseAllocator]] = {}

    # 1. Rule-based baselines (simulator/baselines.py)
    try:
        from horizon_mcf.simulator import baselines as baselines_mod

        for name, attr in (
            ("ProportionalGreedy", "ProportionalGreedyAllocator"),
            ("ProportionalMCF", "ProportionalMCFAllocator"),
            ("MaxMinFairShare", "MaxMinFairShareAllocator"),
        ):
            cls = getattr(baselines_mod, attr, None)
            if cls is not None:
                controllers[name] = cls
    except ImportError:
        pass

    # 2. Real Stage 1 + Fixed-H0..Fixed-H5 ablations (forecasting/targets.py)
    has_real_stage1 = False
    try:
        from horizon_mcf.forecasting.targets import HorizonStage1Planner

        has_real_stage1 = True
        controllers["HORIZON-MCF"] = lambda cls=HorizonStage1Planner: HorizonMCFController(
            cls(), MinCostFlowDispatcher()
        )
        for h in range(6):
            controllers[f"Fixed-H{h}"] = (
                lambda cls=HorizonStage1Planner, horizon=h: HorizonMCFController(
                    cls(forced_horizon=horizon), MinCostFlowDispatcher()
                )
            )
    except ImportError:
        pass

    # 3. Stage 1 ablation planners (forecasting/ablations.py)
    try:
        from horizon_mcf.forecasting.ablations import (
            CUSUMResetPlanner,
            FastAdaptingRLSPlanner,
        )

        controllers["FastRLS"] = lambda cls=FastAdaptingRLSPlanner: HorizonMCFController(
            cls(), MinCostFlowDispatcher()
        )
        controllers["CUSUMReset"] = lambda cls=CUSUMResetPlanner: HorizonMCFController(
            cls(), MinCostFlowDispatcher()
        )
    except ImportError:
        pass

    # 4. StubStage1 fallback (only if real Stage 1 is not yet available)
    if not has_real_stage1:
        controllers["StubStage1"] = lambda: HorizonMCFController(
            StubStage1Planner(), MinCostFlowDispatcher()
        )

    # 5. Clairvoyant Oracle (only compatible with calibrated ScenarioSpec environments)
    if include_oracle:
        for mod_path in (
            "horizon_mcf.simulator.scenarios",
            "horizon_mcf.simulator.oracle",
            "horizon_mcf.simulator.baselines",
        ):
            try:
                mod = __import__(mod_path, fromlist=["ClairvoyantOracle"])
                oracle_cls = getattr(mod, "ClairvoyantOracle", None)
                if oracle_cls is not None:
                    controllers["ClairvoyantOracle"] = oracle_cls
                    break
            except ImportError:
                continue

    return controllers


def _build_sample_shock_trace(
    scenarios: dict[str, Any],
    controllers: dict[str, Callable[[], BaseAllocator]],
    seed: int,
) -> tuple[pd.DataFrame | None, tuple[Stage1Output, ...], int, int | None]:
    """Run one illustrative shock rollout for dual-panel and per-lead gate plots."""
    shock_key = next(
        (name for name in scenarios if "shock" in name.lower()),
        None,
    )
    if shock_key is None:
        return None, (), 0, None

    target_ctrl_name = (
        "HORIZON-MCF"
        if "HORIZON-MCF" in controllers
        else ("StubStage1" if "StubStage1" in controllers else next(iter(controllers)))
    )
    spec = scenarios[shock_key]
    env_factory = (
        spec.env_factory
        if isinstance(spec, BenchmarkScenario)
        else getattr(spec, "env_factory", getattr(spec, "build_env", None))
    )
    if not callable(env_factory):
        return None, (), 0, None

    shock_step = getattr(spec, "shock_step", None)
    shock_zones = getattr(spec, "shock_zones", None)
    z0 = int(shock_zones[0]) if shock_zones else 0
    env = env_factory()
    ctrl = controllers[target_ctrl_name]()
    bind_env = getattr(ctrl, "bind_env", None)
    if callable(bind_env):
        bind_env(env)

    result = run_episode(
        env,
        ctrl,
        seed=seed,
        shock_step=shock_step,
        shock_zones=list(shock_zones) if shock_zones else None,
    )
    trace_df = result.steps_df.copy()
    if result.stage1_history and shock_zones:
        trace_df["trusted_horizon"] = [
            float(out.trusted_horizons[z0]) for out in result.stage1_history
        ]
    if shock_step is not None:
        trace_df.attrs["shock_step"] = shock_step
    return trace_df, result.stage1_history, z0, shock_step


def _print_test_split_warning() -> None:
    banner = "=" * 78
    print(f"\n{banner}")
    print("  WARNING: RUNNING ON HELD-OUT TEST_SEEDS (1000..1029)!")
    print("  Do NOT tune hyperparameters, thresholds, or features after viewing")
    print("  test-split numbers. Use --split validation for all development checks.")
    print(f"{banner}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run held-out multi-seed HORIZON-MCF benchmarks and plots."
    )
    parser.add_argument(
        "--split",
        choices=("validation", "test"),
        default="validation",
        help="Seed split to evaluate ('validation': 0..9, 'test': 1000..1029).",
    )
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=None,
        help="Optional cap on the number of seeds drawn from the chosen split.",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help="Optional subset of scenario names to run.",
    )
    parser.add_argument(
        "--controllers",
        nargs="+",
        default=None,
        help="Optional subset of controller names to run.",
    )
    parser.add_argument(
        "--val-phase-csv",
        type=Path,
        default=None,
        help="Optional validation phase_metrics.csv used to pre-select best Fixed-H per phase.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=300,
        help="Episode length when using fallback scenarios (default: 300).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory for CSVs, Markdown summary, and plots.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating PNG plots.",
    )
    args = parser.parse_args(argv)

    if args.split == "test":
        _print_test_split_warning()
        all_seeds = TEST_SEEDS
    else:
        all_seeds = VALIDATION_SEEDS

    if args.num_seeds is not None:
        if args.num_seeds < 1 or args.num_seeds > len(all_seeds):
            parser.error(
                f"--num-seeds must be between 1 and {len(all_seeds)} for split {args.split!r}"
            )
        seeds = all_seeds[: args.num_seeds]
    else:
        seeds = all_seeds

    all_scenarios, using_calibrated = _discover_scenarios(steps=args.steps)
    if args.scenarios:
        unknown = [s for s in args.scenarios if s not in all_scenarios]
        if unknown:
            parser.error(
                f"Unknown scenario(s): {unknown}. Available: {list(all_scenarios.keys())}"
            )
        scenarios = {name: all_scenarios[name] for name in args.scenarios}
    else:
        scenarios = all_scenarios

    all_controllers = _discover_controllers(include_oracle=using_calibrated)
    if args.controllers:
        unknown_ctrl = [c for c in args.controllers if c not in all_controllers]
        if unknown_ctrl:
            parser.error(
                f"Unknown controller(s): {unknown_ctrl}. "
                f"Available: {list(all_controllers.keys())}"
            )
        controllers = {name: all_controllers[name] for name in args.controllers}
    else:
        controllers = all_controllers

    best_fixed_by_phase: dict[tuple[str, str], str] | None = None
    if args.val_phase_csv is not None:
        val_phase_df = pd.read_csv(args.val_phase_csv)
        best_fixed_by_phase = select_best_fixed_h_per_phase(val_phase_df)

    output_dir = (
        args.output
        if args.output is not None
        else _ROOT / "experiments" / "results" / f"benchmarks_{args.split}"
    )

    print(f"Split:       {args.split} ({len(seeds)} seeds: {seeds[0]}..{seeds[-1]})")
    print(f"Scenarios:   {list(scenarios.keys())}")
    print(f"Controllers: {list(controllers.keys())}")
    print(f"Output dir:  {output_dir}\n")

    raw_df, phase_df = run_benchmark_suite(
        scenarios,
        controllers,
        seeds,
        output_dir,
        split=args.split,
        best_fixed_by_phase=best_fixed_by_phase,
    )

    summary_text = (output_dir / "summary_table.md").read_text(encoding="utf-8")
    print(summary_text)

    target_name = (
        "HORIZON-MCF"
        if "HORIZON-MCF" in controllers
        else ("StubStage1" if "StubStage1" in controllers else None)
    )
    if target_name and "ProportionalGreedy" in controllers and len(seeds) >= 2:
        print(f"Paired Fulfilment Comparison ({target_name} vs. ProportionalGreedy):")
        for scen in scenarios:
            comp = compute_paired_comparison(
                raw_df,
                target_controller=target_name,
                baseline_controller="ProportionalGreedy",
                metric="overall_fulfilment",
                scenario=scen,
            )
            print(
                f"  - {scen}: diff={comp['mean_diff']:+.4f} "
                f"95% CI [{comp['ci95_low']:+.4f}, {comp['ci95_high']:+.4f}], "
                f"p={comp['wilcoxon_pvalue']:.4g}, win_rate={comp['win_rate']:.2%}"
            )
        print()

    if not args.no_plots:
        trace_df, stage1_hist, trace_z0, trace_shock = _build_sample_shock_trace(
            scenarios, controllers, seed=seeds[0]
        )
        plot_paths = generate_benchmark_plots(
            raw_df,
            phase_df,
            trace_df,
            output_dir / "plots",
            sample_stage1_history=stage1_hist or None,
            trace_zone_id=trace_z0,
            trace_shock_step=trace_shock,
        )
        print("Generated plots:")
        for p in plot_paths:
            print(f"  - {p}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

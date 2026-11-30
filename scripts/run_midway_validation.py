"""Midway validation harness for paired-seed evaluation across available controllers."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

# Allow running directly as `python scripts/run_midway_validation.py` without editable install.
_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from horizon_mcf.allocator.mcf import MinCostFlowDispatcher
from horizon_mcf.contracts import BaseAllocator
from horizon_mcf.runner.loop import HorizonMCFController, StubStage1Planner, run_episode
from horizon_mcf.simulator.demand import DemandScenario, PoissonDemandGenerator
from horizon_mcf.simulator.env import FleetEnv


def _discover_controllers() -> list[tuple[str, Callable[[], BaseAllocator]]]:
    """Auto-detect merged baselines and Stage 1 planner with clean fallbacks."""
    controllers: list[tuple[str, Callable[[], BaseAllocator]]] = []

    # Optional rule-based baselines (merged separately in simulator/baselines.py).
    try:
        from horizon_mcf.simulator.baselines import ProportionalGreedyAllocator

        controllers.append(("ProportionalGreedy", ProportionalGreedyAllocator))
    except ImportError:
        pass

    try:
        from horizon_mcf.simulator.baselines import MaxMinFairShareAllocator

        controllers.append(("MaxMinFairShare", MaxMinFairShareAllocator))
    except ImportError:
        pass

    # Optional Stage 1 planner (merged separately in forecasting/targets.py).
    try:
        from horizon_mcf.forecasting.targets import HorizonStage1Planner

        controllers.append(
            (
                "HORIZON-MCF",
                lambda: HorizonMCFController(
                    HorizonStage1Planner(), MinCostFlowDispatcher()
                ),
            )
        )
    except ImportError:
        controllers.append(
            (
                "HORIZON-MCF (StubStage1)",
                lambda: HorizonMCFController(
                    StubStage1Planner(), MinCostFlowDispatcher()
                ),
            )
        )

    return controllers


def _build_env(
    scenario: DemandScenario,
    *,
    num_zones: int,
    total_vehicles: int,
    capacity_c: float,
    steps: int,
    shock_step: int,
    shock_zones: tuple[int, ...],
) -> FleetEnv:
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


def _format_mean_ci(values: pd.Series, *, decimals: int = 3) -> str:
    clean = values.dropna().to_numpy(dtype=np.float64)
    n = clean.size
    if n == 0:
        return "N/A"
    mean = float(np.mean(clean))
    if n == 1:
        ci95 = 0.0
    else:
        ci95 = float(1.96 * np.std(clean, ddof=1) / np.sqrt(n))
    return f"{mean:.{decimals}f} ± {ci95:.{decimals}f}"


def _render_markdown_summary(results_df: pd.DataFrame) -> str:
    header = (
        "| Scenario | Controller | Fulfilment | Recovery Steps | Jain's Index "
        "| False Alarm | Detection Delay | Queue Slope | p95 Latency (ms) |"
    )
    sep = (
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header, sep]

    for (scenario, controller), grp in results_df.groupby(
        ["scenario", "controller"], sort=False
    ):
        lines.append(
            "| {scenario} | {controller} | {fulf} | {rec} | {jain} | {far} | {delay} | {slope} | {p95} |".format(
                scenario=scenario,
                controller=controller,
                fulf=_format_mean_ci(grp["overall_fulfilment"], decimals=4),
                rec=_format_mean_ci(grp["recovery_steps"], decimals=1),
                jain=_format_mean_ci(grp["jains_index"], decimals=4),
                far=_format_mean_ci(grp["false_alarm_rate"], decimals=4),
                delay=_format_mean_ci(grp["detection_delay"], decimals=1),
                slope=_format_mean_ci(grp["queue_drift_slope"], decimals=4),
                p95=_format_mean_ci(grp["p95_latency_ms"], decimals=2),
            )
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run paired-seed midway validation across stable and shock scenarios."
    )
    parser.add_argument("--seeds", type=int, default=10, help="Number of paired random seeds.")
    parser.add_argument("--steps", type=int, default=300, help="Steps per episode.")
    parser.add_argument("--zones", type=int, default=8, help="Number of zones (8..10).")
    parser.add_argument("--vehicles", type=int, default=50, help="Total fleet size (40..60).")
    parser.add_argument(
        "--capacity", type=float, default=1.0, help="Requests served per vehicle per step."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_ROOT / "experiments" / "results" / "midway_validation.csv",
        help="Destination CSV path for raw per-episode rows.",
    )
    args = parser.parse_args(argv)

    controllers = _discover_controllers()
    shock_step_val = args.steps // 2
    shock_zones_val = (0,)
    scenarios: list[tuple[DemandScenario, int | None, list[int] | None]] = [
        ("stable", None, None),
        ("shock", shock_step_val, list(shock_zones_val)),
    ]

    rows: list[dict[str, Any]] = []
    for scenario, s_step, s_zones in scenarios:
        for ctrl_name, ctrl_factory in controllers:
            for seed in range(args.seeds):
                env = _build_env(
                    scenario,
                    num_zones=args.zones,
                    total_vehicles=args.vehicles,
                    capacity_c=args.capacity,
                    steps=args.steps,
                    shock_step=shock_step_val,
                    shock_zones=shock_zones_val,
                )
                result = run_episode(
                    env,
                    ctrl_factory(),
                    seed=seed,
                    shock_step=s_step,
                    shock_zones=s_zones,
                )
                row: dict[str, Any] = {
                    "scenario": scenario,
                    "controller": ctrl_name,
                    "seed": seed,
                    "steps": args.steps,
                    **result.summary,
                }
                rows.append(row)

    results_df = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(args.output, index=False)

    print(
        f"Midway Validation Summary (seeds={args.seeds}, steps={args.steps}, "
        f"zones={args.zones}, vehicles={args.vehicles}, means ± 95% CI)\n"
    )
    print(_render_markdown_summary(results_df))
    print(f"\nSaved {len(results_df)} raw episode rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

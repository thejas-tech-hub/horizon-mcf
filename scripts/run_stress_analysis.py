"""Run supplementary stale-forecast and spatial-inversion stress episodes."""

from __future__ import annotations

import argparse
import sys
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from horizon_mcf.allocator.mcf import MinCostFlowDispatcher
from horizon_mcf.contracts import BaseAllocator, DemandGenerator, FleetObservation, Stage1Planner
from horizon_mcf.forecasting.ablations import CUSUMResetPlanner, FastAdaptingRLSPlanner
from horizon_mcf.forecasting.rls import MultiZoneRLSForecaster, RLSStep
from horizon_mcf.forecasting.targets import HorizonStage1Planner
from horizon_mcf.runner.benchmarks import compute_paired_comparison, compute_phase_metrics
from horizon_mcf.runner.loop import EpisodeResult, HorizonMCFController, run_episode
from horizon_mcf.simulator.baselines import ProportionalGreedyAllocator, ProportionalMCFAllocator
from horizon_mcf.simulator.demand import PoissonDemandGenerator
from horizon_mcf.simulator.env import FleetEnv
from horizon_mcf.simulator.scenarios import PhaseWindow, get_benchmark_scenarios


STRESS_SEEDS = tuple(range(2000, 2015))
_LABEL = "Supplementary Stress Analysis"
_SCOPE = "Seeds 2000..2014, separate from the six locked Round 1 benchmarks (TEST_SEEDS 1000..1029)"
_STRESS_A = "stale_forecaster_shock"
_STRESS_B = "tight_spatial_inversion"
_METRICS = (
    ("overall_fulfilment", "Fulfilment", True),
    ("post_shock_fulfilment", "Post-shock fulfilment", True),
    ("queue_drift_slope", "Queue slope", False),
    ("jains_index", "Jain’s index", True),
    ("recovered", "Recovery rate", True),
)


class _StaleRLSForecaster(MultiZoneRLSForecaster):
    """Repeat the last pre-shock forecast while preserving each lead’s issue time."""

    def __init__(self, num_zones: int, *, freeze_step: int, h_max: int, lam: float) -> None:
        super().__init__(num_zones, h_max=h_max, lam=lam)
        self._freeze_step = freeze_step
        self._step = 0
        self._issued: deque[np.ndarray] = deque(maxlen=h_max)

    def reset(self) -> None:
        super().reset()
        self._issued.clear()
        self._step = 0

    def update(self, observed_demand: np.ndarray) -> list[RLSStep]:
        if self._step < self._freeze_step:
            results = super().update(observed_demand)
            forecasts = np.stack([result.forecasts for result in results])
        else:
            forecasts = self._issued[-1]
            matured = np.full_like(forecasts, np.nan)
            for lead_idx, issued in enumerate(reversed(self._issued)):
                matured[:, lead_idx] = issued[:, lead_idx]
            results = [RLSStep(fc, past) for fc, past in zip(forecasts, matured)]
        self._issued.append(forecasts)
        self._step += 1
        return results


class _StaleForecastPlanner(HorizonStage1Planner):
    """Keep the frozen core trust gate, ACI buffer, and vehicle target equation."""

    def __init__(self, freeze_step: int, forced_horizon: int | None = None) -> None:
        super().__init__(forced_horizon=forced_horizon)
        self._freeze_step = freeze_step

    def _build(self, obs: FleetObservation) -> None:
        super()._build(obs)
        self._forecaster = _StaleRLSForecaster(
            obs.num_zones,
            freeze_step=self._freeze_step,
            h_max=self.H_max,
            lam=self.forgetting_factor,
        )


class _SpatialInversionDemand(DemandGenerator):
    """Swap four high-rate and four low-rate zones with constant citywide mean."""

    def __init__(self, shock_step: int) -> None:
        self._shock_step = shock_step
        self._before = np.array([8.1] * 4 + [2.7] * 4)
        self._after = np.roll(self._before, 4)

    def reset(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self._noise_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0,)))

    def sample(self, step: int) -> tuple[np.ndarray, np.ndarray]:
        rates = self._before if step < self._shock_step else self._after
        demand = self._rng.poisson(rates).astype(np.float64)
        noise = self._noise_rng.normal(scale=0.25, size=rates.shape)
        return demand, np.maximum(demand + noise, 0.0)


@dataclass(frozen=True)
class _StressCase:
    name: str
    env_factory: Callable[[], FleetEnv]
    shock_zones: tuple[int, ...]
    controllers: dict[str, Callable[[], BaseAllocator]]


def _with_mcf(planner: Stage1Planner) -> HorizonMCFController:
    return HorizonMCFController(planner, MinCostFlowDispatcher())


def _stress_cases(steps: int, shock_step: int) -> tuple[_StressCase, ...]:
    shock_spec = get_benchmark_scenarios()["shock"]

    def stale_env() -> FleetEnv:
        return FleetEnv(
            num_zones=shock_spec.num_zones,
            total_vehicles=shock_spec.total_vehicles,
            capacity_c=shock_spec.capacity_c,
            max_cycles=steps,
            demand_generator=PoissonDemandGenerator(
                shock_spec.base_rates,
                scenario="shock",
                shock_step=shock_step,
                shock_zones=shock_spec.shock_zones,
                observation_noise_std=0.25,
            ),
        )

    def inversion_env() -> FleetEnv:
        return FleetEnv(
            num_zones=8,
            total_vehicles=48,
            capacity_c=1.0,
            max_cycles=steps,
            transit_delay_probability=0.15,
            demand_generator=_SpatialInversionDemand(shock_step),
        )

    return (
        _StressCase(
            _STRESS_A,
            stale_env,
            shock_spec.shock_zones,
            {
                "HORIZON-MCF": lambda: _with_mcf(_StaleForecastPlanner(shock_step)),
                "Fixed-H5": lambda: _with_mcf(_StaleForecastPlanner(shock_step, forced_horizon=5)),
                "Fixed-H0": lambda: _with_mcf(_StaleForecastPlanner(shock_step, forced_horizon=0)),
                "ProportionalMCF": ProportionalMCFAllocator,
            },
        ),
        _StressCase(
            _STRESS_B,
            inversion_env,
            tuple(range(8)),
            {
                "HORIZON-MCF": lambda: _with_mcf(HorizonStage1Planner()),
                "Fixed-H0": lambda: _with_mcf(HorizonStage1Planner(forced_horizon=0)),
                "Fixed-H5": lambda: _with_mcf(HorizonStage1Planner(forced_horizon=5)),
                "FastRLS": lambda: _with_mcf(FastAdaptingRLSPlanner()),
                "CUSUMReset": lambda: _with_mcf(CUSUMResetPlanner()),
                "ProportionalMCF": ProportionalMCFAllocator,
                "ProportionalGreedy": ProportionalGreedyAllocator,
            },
        ),
    )


def _first_zero_horizon(
    result: EpisodeResult, shock_step: int, shock_zones: tuple[int, ...]
) -> float:
    for delay, plan in enumerate(result.stage1_history[shock_step:]):
        if np.any(plan.trusted_horizons[list(shock_zones)] == 0):
            return float(delay)
    return float("nan")


def _run_cases(steps: int, shock_step: int, seeds: Sequence[int]) -> pd.DataFrame:
    rows = []
    post_phase = PhaseWindow("post_shock", shock_step, steps)
    for case in _stress_cases(steps, shock_step):
        print(f"{case.name} · {len(case.controllers)} controllers × {len(seeds)} seeds", flush=True)
        for seed in seeds:
            reference_arrivals: np.ndarray | None = None
            for name, make_controller in case.controllers.items():
                env = case.env_factory()
                # run_episode validates observations, state and integer dispatch actions each step.
                result = run_episode(env, make_controller(), seed, shock_step, list(case.shock_zones))
                if len(result.steps_df) != steps or env.agents:
                    raise RuntimeError(f"Incomplete episode for {case.name}, {name}, seed {seed}")
                arrivals = result.steps_df["requests_arrived"].to_numpy()
                if reference_arrivals is None:
                    reference_arrivals = arrivals
                elif not np.array_equal(arrivals, reference_arrivals):
                    raise RuntimeError(f"Paired demand diverged for {case.name}, {name}, seed {seed}")
                phase_metrics = compute_phase_metrics(result.steps_df, (post_phase,))
                rows.append(
                    {
                        "analysis": _LABEL,
                        "seed_scope": _SCOPE,
                        "split": "supplementary_stress",
                        "scenario": case.name,
                        "controller": name,
                        "seed": seed,
                        "steps": steps,
                        "shock_step": shock_step,
                        "num_zones": env.num_zones,
                        "total_vehicles": env.total_vehicles,
                        "transit_delay_probability": env.transit_delay_probability,
                        "post_shock_fulfilment": phase_metrics["post_shock"]["fulfilment"],
                        "first_shocked_zone_h0_delay": _first_zero_horizon(
                            result, shock_step, case.shock_zones
                        ),
                        "invariant_violations": 0,
                        **result.summary,
                    }
                )
    return pd.DataFrame(rows)


def _render_summary(results: pd.DataFrame, seeds: Sequence[int], steps: int, shock_step: int) -> str:
    lines = [
        f"# {_LABEL}",
        "",
        f"**{_SCOPE}.**",
        "",
        f"This run used {len(seeds)} seeds ({seeds[0]}..{seeds[-1]}), {steps} steps per episode, "
        f"and a regime change at step {shock_step}. All {len(results)} episodes completed "
        "with zero fleet, observation, or dispatch invariant violations.",
        "",
        f"- **{_STRESS_A}** repeats the last pre-shock RLS forecasts after the persistent "
        "5× jump. The adaptive and fixed-horizon policies share the upstream failure, "
        "the ACI method, and the MCF dispatcher.",
        f"- **{_STRESS_B}** swaps rates of 8.1 and 2.7 requests per step between the two "
        "four-zone groups. Mean citywide load is 43.2 requests per step for 48 vehicles "
        "with unit capacity. Each relocation batch has a 15% chance of one extra step.",
        "",
        "Post-shock fulfilment includes the queue entering the shock. Queue slope is "
        "the whole-episode slope of backlog in requests per step. Recovery rate is the "
        "share of seeds meeting the runner’s recovery rule before the episode ends.",
        "",
        "| Scenario | Controller | Fulfilment | Post-shock fulfilment | Queue slope "
        "| Jain’s index | Recovered |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for (scenario, name), group in results.groupby(["scenario", "controller"], sort=False):
        lines.append(
            f"| {scenario} | {name} | {group['overall_fulfilment'].mean():.4%} "
            f"| {group['post_shock_fulfilment'].mean():.4%} "
            f"| {group['queue_drift_slope'].mean():.6f} | {group['jains_index'].mean():.6f} "
            f"| {int(group['recovered'].sum())}/{len(group)} ({group['recovered'].mean():.1%}) |"
        )

    gate = results.loc[
        (results["scenario"] == _STRESS_A) & (results["controller"] == "HORIZON-MCF"),
        "first_shocked_zone_h0_delay",
    ]
    lines.extend(
        [
            "",
            f"In Stress A, the shocked zone’s trusted horizon reached zero during the first "
            f"10 post-shock steps on {int(gate.lt(10).sum())}/{len(gate)} seeds.",
            "",
            "## Paired comparisons against HORIZON-MCF",
            "",
            "Differences are HORIZON-MCF minus the named controller on the same seed. "
            "The intervals are Student-t 95% CIs for the mean paired difference. "
            "Wilcoxon signed-rank p-values are two-sided and unadjusted. Fulfilment and "
            "recovery differences use proportions.",
            "",
            "| Scenario | Comparison controller | Metric | Pairs | Mean difference "
            "| Paired 95% CI | Wilcoxon p |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for scenario, group in results.groupby("scenario", sort=False):
        for baseline in group["controller"].unique():
            if baseline == "HORIZON-MCF":
                continue
            for metric, label, higher_is_better in _METRICS:
                stats = compute_paired_comparison(
                    group, "HORIZON-MCF", baseline, metric, scenario,
                    higher_is_better=higher_is_better,
                )
                low, high = stats["ci95_low"], stats["ci95_high"]
                interval = f"[{low:+.6f}, {high:+.6f}]" if np.isfinite(low) else "—"
                p = stats["wilcoxon_pvalue"]
                p_value = f"{p:.6g}" if np.isfinite(p) else "—"
                lines.append(
                    f"| {scenario} | {baseline} | {label} | {int(stats['n_pairs'])} "
                    f"| {stats['mean_diff']:+.6f} | {interval} | {p_value} |"
                )
    return "\n".join(lines) + "\n"


def _plot_comparison(results: pd.DataFrame, path: Path, num_seeds: int) -> None:
    figure = Figure(figsize=(13, 7.8), layout="constrained")
    FigureCanvasAgg(figure)
    figure.suptitle(f"{_LABEL} · {num_seeds} seeds per controller\n{_SCOPE}", fontsize=14)
    groups = figure.subfigures(2, 1)
    titles = (_STRESS_A, _STRESS_B)
    plot_metrics = (
        ("post_shock_fulfilment", "Post-shock fulfilment"),
        ("queue_drift_slope", "Queue slope (requests/step)"),
        ("recovered", "Recovery rate"),
    )
    for subfigure, scenario in zip(groups, titles):
        group = results.loc[results["scenario"] == scenario]
        means = group.groupby("controller", sort=False).mean(numeric_only=True)
        positions = np.arange(len(means))
        colors = ["#1764a3" if name == "HORIZON-MCF" else "#8193a3" for name in means.index]
        subfigure.suptitle(scenario, fontsize=12, fontweight="bold")
        axes = subfigure.subplots(1, 3, sharey=True)
        for axis, (metric, label) in zip(axes, plot_metrics):
            bars = axis.barh(positions, means[metric], color=colors)
            is_rate = metric != "queue_drift_slope"
            if is_rate:
                axis.set(xlim=(0, 1.16), xticks=np.linspace(0, 1, 6))
                axis.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            else:
                axis.margins(x=0.22)
            labels = [f"{value:.1%}" if is_rate else f"{value:.3f}" for value in means[metric]]
            axis.bar_label(bars, labels=labels, padding=3, fontsize=8)
            axis.set_title(label, fontsize=10)
            axis.grid(axis="x", alpha=0.2)
            axis.set_axisbelow(True)
        axes[0].set_yticks(positions, means.index)
        axes[0].invert_yaxis()
    figure.savefig(path, dpi=300, metadata={"Title": f"{_LABEL} ({_SCOPE})"})


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"{_LABEL} ({_SCOPE}).")
    parser.add_argument("--output", type=Path, default=_ROOT / "experiments/results/stress_analysis")
    parser.add_argument("--num-seeds", type=int, default=len(STRESS_SEEDS))
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--shock-step", type=int, default=None, help="Default is 150 in a full run")
    args = parser.parse_args(argv)
    shock_step = args.shock_step if args.shock_step is not None else min(150, args.steps // 2)
    if not 1 <= args.num_seeds <= len(STRESS_SEEDS):
        parser.error(f"num-seeds must be between 1 and {len(STRESS_SEEDS)}")
    if not 0 < shock_step < args.steps:
        parser.error("require 0 < shock-step < steps")

    seeds = STRESS_SEEDS[: args.num_seeds]
    print(f"{_LABEL} ({_SCOPE})", flush=True)
    results = _run_cases(args.steps, shock_step, seeds)
    args.output.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output / "stress_results.csv", index=False)
    summary = _render_summary(results, seeds, args.steps, shock_step)
    (args.output / "stress_summary.md").write_text(summary, encoding="utf-8")
    _plot_comparison(results, args.output / "stress_comparison.png", len(seeds))
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

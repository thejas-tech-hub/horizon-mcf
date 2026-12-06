"""Measure Stage 1 and Stage 2 latency on synthetic fleet observations."""

from __future__ import annotations

import argparse
import csv
import platform
import sys
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from horizon_mcf.allocator.mcf import MinCostFlowDispatcher
from horizon_mcf.contracts import FleetObservation, TransitBatch
from horizon_mcf.forecasting.targets import HorizonStage1Planner


DEFAULT_ZONES = (8, 15, 30, 50, 100)
_VEHICLES_PER_ZONE = 6


@dataclass(frozen=True)
class ScalabilityResult:
    num_zones: int
    total_vehicles: int
    seed: int
    warmup_steps: int
    timed_steps: int
    stage1_p50_ms: float
    stage1_p95_ms: float
    stage2_p50_ms: float
    stage2_p95_ms: float
    total_p50_ms: float
    total_p95_ms: float
    conservation_violations: int


def _synthetic_observations(
    num_zones: int, steps: int, seed: int
) -> Iterator[FleetObservation]:
    """Generate a dense travel graph and a seeded workload with variable idle supply."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, num_zones]))
    fleet_size = _VEHICLES_PER_ZONE * num_zones
    zones = np.arange(num_zones)
    transit = rng.integers(1, 5, size=(num_zones, num_zones))
    np.fill_diagonal(transit, 0)
    transit.setflags(write=False)
    base_rates = rng.uniform(2.5, 6.0, size=num_zones)
    idle_probabilities = np.full(num_zones, 1.0 / num_zones)

    for step in range(steps):
        in_transit = ()
        if num_zones > 1:
            destinations = (zones + rng.integers(1, num_zones, size=num_zones)) % num_zones
            etas = rng.integers(1, transit[zones, destinations] + 1)
            in_transit = tuple(
                TransitBatch(origin, dest, 1, eta)
                for origin, dest, eta in zip(zones, destinations, etas)
            )
        yield FleetObservation(
            step=step,
            num_zones=num_zones,
            total_vehicles=fleet_size,
            capacity_c=1.0,
            observed_demand=rng.poisson(base_rates),
            queues=rng.poisson(2.0, size=num_zones),
            idle_vehicles=rng.multinomial(fleet_size - len(in_transit), idle_probabilities),
            in_transit=in_transit,
            transit_matrix=transit,
        )


def _measure_city(
    num_zones: int, warmup_steps: int, timed_steps: int, seed: int
) -> ScalabilityResult:
    planner = HorizonStage1Planner()
    dispatcher = MinCostFlowDispatcher()
    samples_ms = np.empty((timed_steps, 3), dtype=np.float64)
    violations = 0

    for obs in _synthetic_observations(num_zones, warmup_steps + timed_steps, seed):
        obs.validate_invariants()
        start = time.perf_counter()
        plan = planner.plan(obs)
        planned = time.perf_counter()
        action = dispatcher.dispatch(obs, plan.continuous_targets)
        dispatched = time.perf_counter()

        if obs.step >= warmup_steps:
            samples_ms[obs.step - warmup_steps] = (
                (planned - start) * 1_000,
                (dispatched - planned) * 1_000,
                (dispatched - start) * 1_000,
            )
        action.validate_against(obs)
        moving = sum(batch.count for batch in obs.in_transit)
        violations += int(int(action.flows.sum()) + moving != obs.total_vehicles)

    p50, p95 = np.percentile(samples_ms, [50, 95], axis=0)
    return ScalabilityResult(
        num_zones=num_zones,
        total_vehicles=_VEHICLES_PER_ZONE * num_zones,
        seed=seed,
        warmup_steps=warmup_steps,
        timed_steps=timed_steps,
        stage1_p50_ms=float(p50[0]),
        stage1_p95_ms=float(p95[0]),
        stage2_p50_ms=float(p50[1]),
        stage2_p95_ms=float(p95[1]),
        total_p50_ms=float(p50[2]),
        total_p95_ms=float(p95[2]),
        conservation_violations=violations,
    )


def _render_summary(results: Sequence[ScalabilityResult]) -> str:
    first = results[0]
    lines = [
        "# Isolated scalability benchmark",
        "",
        f"Python {platform.python_version()} on {platform.system()} {platform.machine()}. "
        f"Seed {first.seed}, {first.warmup_steps} warm-up and {first.timed_steps} timed "
        "decisions per city size.",
        "",
        "Each city uses a fresh planner and a seeded stream of valid observations on a "
        "dense directed graph. Timings use wall-clock milliseconds. Observation "
        "generation, benchmark-side invariant checks, and artifact writing are outside "
        "the measured interval. Total percentiles come from the per-decision totals. "
        "Conservation checks cover warm-up and timed decisions.",
        "",
        "| Zones | Fleet | Stage 1 p50 | Stage 1 p95 | Stage 2 p50 | Stage 2 p95 "
        "| Total p50 | Total p95 | Conservation violations |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        lines.append(
            f"| {row.num_zones} | {row.total_vehicles} | {row.stage1_p50_ms:.3f} "
            f"| {row.stage1_p95_ms:.3f} | {row.stage2_p50_ms:.3f} | {row.stage2_p95_ms:.3f} "
            f"| {row.total_p50_ms:.3f} | {row.total_p95_ms:.3f} | {row.conservation_violations} |"
        )
    return "\n".join(lines) + "\n"


def _plot_latency(results: Sequence[ScalabilityResult], path: Path) -> None:
    figure = Figure(figsize=(10, 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2, sharey=True)
    figure.suptitle("Fleet decision latency by city size", fontsize=15, fontweight="bold")
    zones = [row.num_zones for row in results]
    series = (
        ("Stage 1 planner", "stage1", "#1764a3"),
        ("Stage 2 dispatcher", "stage2", "#bd521e"),
        ("Total decision", "total", "#233644"),
    )
    for axis, percentile in zip(axes, ("p50", "p95")):
        for label, field, color in series:
            axis.plot(
                zones,
                [getattr(row, f"{field}_{percentile}_ms") for row in results],
                label=label,
                marker="o",
                color=color,
            )
        axis.set(title=percentile, xlabel="Zones", xticks=zones, ylim=(0, None))
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Latency (ms)")
    axes[0].legend(frameon=False)
    figure.savefig(path, dpi=300)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=_ROOT / "experiments/results/scalability")
    parser.add_argument("--zones", type=int, nargs="+", default=DEFAULT_ZONES)
    parser.add_argument("--warmup", type=int, default=30, help="Warm-up decisions per city")
    parser.add_argument("--steps", type=int, default=100, help="Timed decisions per city")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.steps < 1 or args.warmup < 0 or args.seed < 0:
        parser.error("require steps >= 1, warmup >= 0 and seed >= 0")
    if min(args.zones) < 1 or len(set(args.zones)) != len(args.zones):
        parser.error("zones must be distinct positive integers")

    results = [
        _measure_city(zones, args.warmup, args.steps, args.seed) for zones in sorted(args.zones)
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    rows = [asdict(result) for result in results]
    with (args.output / "scalability_results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = _render_summary(results)
    (args.output / "scalability_summary.md").write_text(summary, encoding="utf-8")
    _plot_latency(results, args.output / "scalability_latency.png")
    print(summary)
    return int(any(result.conservation_violations for result in results))


if __name__ == "__main__":
    raise SystemExit(main())

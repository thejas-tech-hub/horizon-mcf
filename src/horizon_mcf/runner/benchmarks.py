"""Held-out multi-seed benchmark engine, phase attribution, paired stats, and plotting."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

from horizon_mcf.contracts import BaseAllocator
from horizon_mcf.runner.loop import EpisodeResult, run_episode
from horizon_mcf.simulator.env import FleetEnv

# Optional import so PhaseWindow stays 100% compatible once simulator/scenarios.py merges.
try:
    from horizon_mcf.simulator.scenarios import PhaseWindow as _ImportedPhaseWindow

    PhaseWindow = _ImportedPhaseWindow
except ImportError:

    @dataclass(frozen=True, slots=True)
    class PhaseWindow:  # type: ignore[no-redef]
        """Half-open step interval ``[start_step, end_step)`` defining an evaluation phase."""

        name: str
        start_step: int
        end_step: int

        def __post_init__(self) -> None:
            if not self.name:
                raise ValueError("PhaseWindow.name must be non-empty")
            if self.start_step < 0 or self.end_step <= self.start_step:
                raise ValueError(
                    f"PhaseWindow requires 0 <= start_step < end_step, "
                    f"got [{self.start_step}, {self.end_step})"
                )


__all__ = [
    "VALIDATION_SEEDS",
    "TEST_SEEDS",
    "PhaseWindow",
    "BenchmarkScenario",
    "compute_phase_metrics",
    "compute_paired_comparison",
    "compute_oracle_capture_ratio",
    "run_benchmark_suite",
    "generate_benchmark_plots",
]

# Strictly disjoint seed registries to prevent tuning leakage into Finals test results.
VALIDATION_SEEDS: tuple[int, ...] = tuple(range(0, 10))
TEST_SEEDS: tuple[int, ...] = tuple(range(1000, 1030))

_LOWER_IS_BETTER_METRICS: frozenset[str] = frozenset(
    {
        "recovery_steps",
        "false_alarm_rate",
        "detection_delay",
        "queue_drift_slope",
        "mean_queue",
        "total_queue",
        "p50_latency_ms",
        "p95_latency_ms",
        "decision_latency_ms",
    }
)


@dataclass(frozen=True)
class BenchmarkScenario:
    """Self-contained scenario configuration for benchmark runs."""

    name: str
    env_factory: Callable[[], FleetEnv]
    phases: tuple[PhaseWindow, ...] = ()
    shock_step: int | None = None
    shock_zones: tuple[int, ...] | None = None


def _resolve_scenario(
    scenario_name: str, spec: Any
) -> tuple[Callable[[], FleetEnv], tuple[PhaseWindow, ...], int | None, list[int] | None]:
    """Normalize a scenario entry (BenchmarkScenario, ScenarioSpec, dict, callable, or FleetEnv)."""
    if isinstance(spec, BenchmarkScenario):
        shock_zones = list(spec.shock_zones) if spec.shock_zones is not None else None
        return spec.env_factory, tuple(spec.phases), spec.shock_step, shock_zones

    if isinstance(spec, Mapping):
        if "env_factory" in spec and callable(spec["env_factory"]):
            env_factory = spec["env_factory"]
        elif "build_env" in spec and callable(spec["build_env"]):
            env_factory = spec["build_env"]
        elif "make_env" in spec and callable(spec["make_env"]):
            env_factory = spec["make_env"]
        elif "env" in spec and isinstance(spec["env"], FleetEnv):
            env_obj = spec["env"]
            env_factory = lambda _e=env_obj: _e  # noqa: E731
        else:
            raise ValueError(
                f"Scenario {scenario_name!r} mapping must provide 'env_factory', "
                "'build_env', 'make_env', or 'env'"
            )
        phases = tuple(spec.get("phases", ()))
        shock_step = spec.get("shock_step", None)
        raw_zones = spec.get("shock_zones", None)
        shock_zones = list(raw_zones) if raw_zones is not None else None
        return env_factory, phases, shock_step, shock_zones

    if isinstance(spec, FleetEnv):
        return (lambda _e=spec: _e), (), None, None  # noqa: E731

    if callable(spec):
        return spec, (), None, None

    # Duck-typed external ScenarioSpec (e.g., from simulator/scenarios.py).
    env_factory = None
    for attr in ("env_factory", "build_env", "make_env"):
        candidate = getattr(spec, attr, None)
        if callable(candidate):
            env_factory = candidate
            break
    if env_factory is None:
        env_attr = getattr(spec, "env", None)
        if isinstance(env_attr, FleetEnv):
            env_factory = lambda _e=env_attr: _e  # noqa: E731
    if env_factory is None:
        raise TypeError(
            f"Unsupported scenario spec for {scenario_name!r}: {type(spec).__name__}"
        )

    phases = tuple(getattr(spec, "phases", ()) or ())
    shock_step = getattr(spec, "shock_step", None)
    raw_zones = getattr(spec, "shock_zones", None)
    shock_zones = list(raw_zones) if raw_zones is not None else None
    return env_factory, phases, shock_step, shock_zones


def compute_phase_metrics(
    step_df: pd.DataFrame, phases: Sequence[PhaseWindow]
) -> dict[str, dict[str, float]]:
    """Slice ``step_df`` by half-open ``[start_step, end_step)`` intervals per phase.

    Computes per-phase flow ``fulfilment`` (``requests_served.sum() / requests_arrived.sum()``,
    returning ``1.0`` when ``requests_arrived.sum() == 0``), ``jains_index``,
    ``mean_queue``, ``mean_trusted_horizon``, and ``mean_step_service_ratio``
    (mean of per-step ``fulfilment_rate`` when present). Empty intervals return
    ``np.nan`` for each metric.
    """
    required_cols = {
        "step",
        "requests_arrived",
        "requests_served",
        "jains_index",
        "total_queue",
        "mean_trusted_horizon",
    }
    missing = required_cols.difference(step_df.columns)
    if missing:
        raise ValueError(f"step_df is missing required columns: {sorted(missing)}")

    has_step_ratio = "fulfilment_rate" in step_df.columns
    results: dict[str, dict[str, float]] = {}
    steps = step_df["step"]
    for phase in phases:
        mask = (steps >= phase.start_step) & (steps < phase.end_step)
        sub = step_df.loc[mask]
        if sub.empty:
            results[phase.name] = {
                "fulfilment": float(np.nan),
                "jains_index": float(np.nan),
                "mean_queue": float(np.nan),
                "mean_trusted_horizon": float(np.nan),
                "mean_step_service_ratio": float(np.nan),
            }
        else:
            arrived_sum = float(sub["requests_arrived"].sum())
            served_sum = float(sub["requests_served"].sum())
            flow_fulfilment = served_sum / arrived_sum if arrived_sum > 0.0 else 1.0
            results[phase.name] = {
                "fulfilment": float(flow_fulfilment),
                "jains_index": float(sub["jains_index"].mean()),
                "mean_queue": float(sub["total_queue"].mean()),
                "mean_trusted_horizon": float(sub["mean_trusted_horizon"].mean()),
                "mean_step_service_ratio": (
                    float(sub["fulfilment_rate"].mean()) if has_step_ratio else float(np.nan)
                ),
            }
    return results


def _student_t_ci95_half_width(values: np.ndarray) -> float:
    """Return exact Student-t 95% CI half-width for finite 1-D values."""
    clean = values[np.isfinite(values)]
    n = clean.size
    if n < 2:
        return float(np.nan)
    se = float(np.std(clean, ddof=1) / np.sqrt(n))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return t_crit * se


def compute_paired_comparison(
    raw_df: pd.DataFrame,
    target_controller: str,
    baseline_controller: str,
    metric: str,
    scenario: str,
    *,
    higher_is_better: bool | None = None,
) -> dict[str, float]:
    """Compute paired-seed statistical comparison of ``target_controller`` vs. ``baseline_controller``.

    Aligns episodes strictly 1-to-1 by ``seed`` within ``scenario`` and raises
    ``ValueError`` on missing controllers, duplicate seeds, or non-matching seed sets.
    Differences are always ``target - baseline``. Confidence intervals use the exact
    Student-t critical value ``scipy.stats.t.ppf(0.975, df=n-1)``.
    """
    required_cols = {"scenario", "controller", "seed", metric}
    missing = required_cols.difference(raw_df.columns)
    if missing:
        raise ValueError(f"raw_df is missing required columns: {sorted(missing)}")

    scen_df = raw_df.loc[raw_df["scenario"] == scenario]
    target_df = scen_df.loc[scen_df["controller"] == target_controller]
    base_df = scen_df.loc[scen_df["controller"] == baseline_controller]

    if target_df.empty:
        raise ValueError(
            f"No rows found for target controller {target_controller!r} in scenario {scenario!r}"
        )
    if base_df.empty:
        raise ValueError(
            f"No rows found for baseline controller {baseline_controller!r} in scenario {scenario!r}"
        )

    if target_df["seed"].duplicated().any():
        raise ValueError(
            f"Duplicate seeds found for controller {target_controller!r} in scenario {scenario!r}"
        )
    if base_df["seed"].duplicated().any():
        raise ValueError(
            f"Duplicate seeds found for controller {baseline_controller!r} in scenario {scenario!r}"
        )

    target_seeds = set(target_df["seed"].tolist())
    base_seeds = set(base_df["seed"].tolist())
    if target_seeds != base_seeds:
        only_target = sorted(target_seeds - base_seeds)
        only_base = sorted(base_seeds - target_seeds)
        raise ValueError(
            f"Seeds do not pair 1-to-1 between {target_controller!r} and "
            f"{baseline_controller!r} in scenario {scenario!r} "
            f"(only_target={only_target}, only_baseline={only_base})"
        )

    t_vals = target_df.sort_values("seed")[metric].to_numpy(dtype=np.float64)
    b_vals = base_df.sort_values("seed")[metric].to_numpy(dtype=np.float64)
    diffs = t_vals - b_vals

    valid = np.isfinite(diffs)
    diffs = diffs[valid]
    n = int(diffs.size)
    if n == 0:
        return {
            "n_pairs": 0.0,
            "mean_diff": float(np.nan),
            "median_diff": float(np.nan),
            "ci95_low": float(np.nan),
            "ci95_high": float(np.nan),
            "wilcoxon_pvalue": float(np.nan),
            "win_rate": float(np.nan),
        }

    mean_diff = float(np.mean(diffs))
    median_diff = float(np.median(diffs))

    if n >= 2:
        half_width = _student_t_ci95_half_width(diffs)
        ci95_low = mean_diff - half_width
        ci95_high = mean_diff + half_width
    else:
        ci95_low = float(np.nan)
        ci95_high = float(np.nan)

    if np.all(diffs == 0.0):
        wilcoxon_pvalue = 1.0
    elif n < 2:
        wilcoxon_pvalue = float(np.nan)
    else:
        res = stats.wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
        wilcoxon_pvalue = float(res.pvalue)

    is_higher_better = (
        (metric not in _LOWER_IS_BETTER_METRICS)
        if higher_is_better is None
        else bool(higher_is_better)
    )
    wins = (diffs > 0.0) if is_higher_better else (diffs < 0.0)
    win_rate = float(np.mean(wins))

    return {
        "n_pairs": float(n),
        "mean_diff": mean_diff,
        "median_diff": median_diff,
        "ci95_low": ci95_low,
        "ci95_high": ci95_high,
        "wilcoxon_pvalue": wilcoxon_pvalue,
        "win_rate": win_rate,
    }


def compute_oracle_capture_ratio(
    target_val: float, baseline_val: float, oracle_val: float
) -> float:
    """Return ``(target - baseline) / (oracle - baseline)``, or ``np.nan`` if ``oracle <= baseline``."""
    if not (np.isfinite(target_val) and np.isfinite(baseline_val) and np.isfinite(oracle_val)):
        return float(np.nan)
    denom = float(oracle_val - baseline_val)
    if denom <= 0.0:
        return float(np.nan)
    return float((target_val - baseline_val) / denom)


def _infer_split_name(seeds: Sequence[int]) -> str:
    seed_set = set(seeds)
    if seed_set and seed_set.issubset(VALIDATION_SEEDS):
        return "validation"
    if seed_set and seed_set.issubset(TEST_SEEDS):
        return "test"
    return "custom"


def _format_mean_t_ci(series: pd.Series, *, decimals: int = 4) -> str:
    clean = series.dropna().to_numpy(dtype=np.float64)
    clean = clean[np.isfinite(clean)]
    n = clean.size
    if n == 0:
        return "N/A"
    mean = float(np.mean(clean))
    if n < 2:
        return f"{mean:.{decimals}f} ± N/A"
    half_width = _student_t_ci95_half_width(clean)
    return f"{mean:.{decimals}f} ± {half_width:.{decimals}f}"


def _render_summary_markdown(
    raw_df: pd.DataFrame, *, split: str, num_seeds: int
) -> str:
    git_commit = (
        str(raw_df["git_commit"].iloc[0])
        if not raw_df.empty and "git_commit" in raw_df.columns
        else "unknown"
    )
    lines = [
        f"# Benchmark Summary (`split={split}`, `n_seeds={num_seeds}`, `git={git_commit}`)",
        "",
        "All intervals are **means ± exact Student-t 95% CIs** (`t.ppf(0.975, df=n-1) * s / sqrt(n)`).",
        "",
        "| Scenario | Controller | Fulfilment | Recovery Steps | Jain's Index "
        "| False Alarm | Detection Delay | Queue Slope | p95 Latency (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    if not raw_df.empty:
        for (scenario, controller), grp in raw_df.groupby(
            ["scenario", "controller"], sort=False
        ):
            lines.append(
                "| {scenario} | {controller} | {fulf} | {rec} | {jain} | {far} | {delay} | {slope} | {p95} |".format(
                    scenario=scenario,
                    controller=controller,
                    fulf=_format_mean_t_ci(grp["overall_fulfilment"], decimals=4),
                    rec=_format_mean_t_ci(grp["recovery_steps"], decimals=1),
                    jain=_format_mean_t_ci(grp["jains_index"], decimals=4),
                    far=_format_mean_t_ci(grp["false_alarm_rate"], decimals=4),
                    delay=_format_mean_t_ci(grp["detection_delay"], decimals=1),
                    slope=_format_mean_t_ci(grp["queue_drift_slope"], decimals=4),
                    p95=_format_mean_t_ci(grp["p95_latency_ms"], decimals=2),
                )
            )
    return "\n".join(lines) + "\n"


def run_benchmark_suite(
    scenarios: Mapping[str, Any],
    controller_factories: Mapping[str, Callable[[], BaseAllocator]],
    seeds: Sequence[int],
    output_dir: Path,
    *,
    split: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all ``(scenario, controller, seed)`` episodes and persist CSVs and Markdown summary.

    Saves into ``output_dir``:
    - ``raw_episodes.csv`` (episode-level metrics + ``git_commit`` + ``split``)
    - ``phase_metrics.csv`` (episode × phase breakdown)
    - ``summary_table.md`` (means ± exact Student-t 95% CIs)
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_list = [int(s) for s in seeds]
    split_name = split if split is not None else _infer_split_name(seed_list)

    raw_rows: list[dict[str, Any]] = []
    phase_rows: list[dict[str, Any]] = []

    for scenario_name, scenario_spec in scenarios.items():
        env_factory, configured_phases, shock_step, shock_zones = _resolve_scenario(
            scenario_name, scenario_spec
        )

        for controller_name, factory in controller_factories.items():
            for seed in seed_list:
                env = env_factory()
                controller = factory()
                bind_env = getattr(controller, "bind_env", None)
                if callable(bind_env):
                    bind_env(env)

                result: EpisodeResult = run_episode(
                    env,
                    controller,
                    seed=seed,
                    shock_step=shock_step,
                    shock_zones=shock_zones,
                )

                raw_rows.append(
                    {
                        "split": split_name,
                        "scenario": scenario_name,
                        "controller": controller_name,
                        "seed": seed,
                        "steps": int(len(result.steps_df)),
                        **result.summary,
                    }
                )

                phases = (
                    configured_phases
                    if configured_phases
                    else (PhaseWindow("full", 0, max(1, int(len(result.steps_df)))),)
                )
                phase_stats = compute_phase_metrics(result.steps_df, phases)
                for phase in phases:
                    phase_rows.append(
                        {
                            "split": split_name,
                            "scenario": scenario_name,
                            "controller": controller_name,
                            "seed": seed,
                            "phase": phase.name,
                            "start_step": phase.start_step,
                            "end_step": phase.end_step,
                            **phase_stats[phase.name],
                        }
                    )

    raw_df = pd.DataFrame(raw_rows)
    phase_df = pd.DataFrame(phase_rows)

    raw_df.to_csv(out_dir / "raw_episodes.csv", index=False)
    phase_df.to_csv(out_dir / "phase_metrics.csv", index=False)

    summary_md = _render_summary_markdown(raw_df, split=split_name, num_seeds=len(seed_list))
    (out_dir / "summary_table.md").write_text(summary_md, encoding="utf-8")

    return raw_df, phase_df


def _plot_fulfilment_by_scenario(raw_df: pd.DataFrame, dest: Path) -> Path:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scenarios = list(dict.fromkeys(raw_df["scenario"].tolist()))
    controllers = list(dict.fromkeys(raw_df["controller"].tolist()))

    n_scen = len(scenarios)
    n_ctrl = len(controllers)
    x = np.arange(n_scen, dtype=np.float64)
    total_width = 0.8
    bar_width = total_width / max(1, n_ctrl)

    fig, ax = plt.subplots(figsize=(max(7.0, 1.8 * n_scen + 2.0), 4.8))
    cmap = plt.get_cmap("tab10")

    for idx, ctrl in enumerate(controllers):
        means = []
        errs = []
        for scen in scenarios:
            sub = raw_df.loc[
                (raw_df["scenario"] == scen) & (raw_df["controller"] == ctrl),
                "overall_fulfilment",
            ].dropna().to_numpy(dtype=np.float64)
            if sub.size == 0:
                means.append(0.0)
                errs.append(0.0)
            else:
                means.append(float(np.mean(sub)))
                hw = _student_t_ci95_half_width(sub)
                errs.append(0.0 if not np.isfinite(hw) else hw)

        means_arr = np.asarray(means, dtype=np.float64)
        errs_arr = np.asarray(errs, dtype=np.float64)
        lower_err = np.minimum(errs_arr, np.maximum(0.0, means_arr))
        upper_err = np.minimum(errs_arr, np.maximum(0.0, 1.0 - means_arr))
        clamped_yerr = np.vstack([lower_err, upper_err])

        offset = (idx - (n_ctrl - 1) / 2.0) * bar_width
        ax.bar(
            x + offset,
            means_arr,
            width=bar_width * 0.92,
            yerr=clamped_yerr,
            capsize=3,
            label=ctrl,
            color=cmap(idx % 10),
            edgecolor="black",
            linewidth=0.5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=15, ha="right")
    ax.set_ylabel("Overall Fulfilment Rate")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Fulfilment Rate by Scenario (Mean ± 95% Student-t CI)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=True, fontsize=8)

    fig.tight_layout()
    fig.savefig(dest, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return dest


def _plot_phase_dominance_heatmap(phase_df: pd.DataFrame, dest: Path) -> Path:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = phase_df.copy()
    multi_scenario = df["scenario"].nunique() > 1 if "scenario" in df.columns else False
    if multi_scenario:
        df["phase_col"] = df["scenario"].astype(str) + ":\n" + df["phase"].astype(str)
    else:
        df["phase_col"] = df["phase"].astype(str)

    controllers = list(dict.fromkeys(df["controller"].tolist()))
    phase_cols = list(dict.fromkeys(df["phase_col"].tolist()))

    pivot = (
        df.groupby(["controller", "phase_col"], sort=False)["fulfilment"]
        .mean()
        .unstack("phase_col")
        .reindex(index=controllers, columns=phase_cols)
    )
    matrix = pivot.to_numpy(dtype=np.float64)

    fig_w = max(6.5, 1.15 * len(phase_cols) + 2.2)
    fig_h = max(3.8, 0.65 * len(controllers) + 1.8)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    finite_vals = matrix[np.isfinite(matrix)]
    vmin = float(np.min(finite_vals)) if finite_vals.size else 0.0
    vmax = float(np.max(finite_vals)) if finite_vals.size else 1.0
    if vmax - vmin < 1e-6:
        vmin = max(0.0, vmin - 0.05)
        vmax = min(1.0, vmax + 0.05)

    im = ax.imshow(matrix, aspect="auto", cmap="YlGnBu", vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Mean Phase Fulfilment")

    ax.set_xticks(np.arange(len(phase_cols)))
    ax.set_xticklabels(phase_cols, rotation=25, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(controllers)))
    ax.set_yticklabels(controllers, fontsize=9)
    ax.set_title("Phase Dominance Heatmap (Mean Fulfilment; * = Phase Best)")

    # Annotate each cell and mark the column winner.
    mid = 0.5 * (vmin + vmax)
    for col_idx in range(matrix.shape[1]):
        col_vals = matrix[:, col_idx]
        col_max = float(np.nanmax(col_vals)) if np.any(np.isfinite(col_vals)) else np.nan
        for row_idx in range(matrix.shape[0]):
            val = matrix[row_idx, col_idx]
            if not np.isfinite(val):
                label = "N/A"
                color = "black"
                weight = "normal"
            else:
                is_best = np.isfinite(col_max) and np.isclose(val, col_max, atol=1e-9)
                label = f"{val:.3f}*" if is_best else f"{val:.3f}"
                color = "white" if val > mid else "black"
                weight = "bold" if is_best else "normal"
            ax.text(
                col_idx,
                row_idx,
                label,
                ha="center",
                va="center",
                color=color,
                fontweight=weight,
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(dest, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return dest


def _plot_horizon_shock_response(sample_trace_df: pd.DataFrame, dest: Path) -> Path:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = sample_trace_df["step"].to_numpy(dtype=np.float64)

    demand_col = next(
        (
            c
            for c in ("zone_demand", "observed_demand", "requests_arrived")
            if c in sample_trace_df.columns
        ),
        None,
    )
    queue_col = next(
        (c for c in ("zone_queue", "total_queue") if c in sample_trace_df.columns),
        None,
    )
    horizon_col = next(
        (c for c in ("trusted_horizon", "mean_trusted_horizon") if c in sample_trace_df.columns),
        None,
    )
    if demand_col is None or queue_col is None or horizon_col is None:
        raise ValueError(
            "sample_trace_df must include step, a demand column "
            "(zone_demand/observed_demand/requests_arrived), a queue column "
            "(zone_queue/total_queue), and a horizon column "
            "(trusted_horizon/mean_trusted_horizon)"
        )

    shock_step = sample_trace_df.attrs.get("shock_step")
    if shock_step is None and "shock_step" in sample_trace_df.columns:
        non_null = sample_trace_df["shock_step"].dropna()
        if not non_null.empty:
            shock_step = float(non_null.iloc[0])

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(9.0, 5.6), sharex=True, gridspec_kw={"height_ratios": [1.15, 1.0]}
    )

    demand_vals = sample_trace_df[demand_col].to_numpy(dtype=np.float64)
    queue_vals = sample_trace_df[queue_col].to_numpy(dtype=np.float64)
    horizon_vals = sample_trace_df[horizon_col].to_numpy(dtype=np.float64)

    l1 = ax_top.plot(steps, demand_vals, color="#1f77b4", linewidth=1.3, label=f"Demand ({demand_col})")
    ax_top.set_ylabel("Demand (requests / step)", color="#1f77b4")
    ax_top.tick_params(axis="y", labelcolor="#1f77b4")
    ax_top.grid(True, linestyle="--", alpha=0.35)

    ax_top_r = ax_top.twinx()
    l2 = ax_top_r.plot(
        steps, queue_vals, color="#d62728", linewidth=1.3, alpha=0.85, label=f"Queue ({queue_col})"
    )
    ax_top_r.set_ylabel("Backlog Queue (requests)", color="#d62728")
    ax_top_r.tick_params(axis="y", labelcolor="#d62728")

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    if shock_step is not None:
        s_line = ax_top.axvline(
            shock_step, color="black", linestyle="--", linewidth=1.1, label="Shock onset"
        )
        lines.append(s_line)
        labels.append("Shock onset")
        ax_bot.axvline(shock_step, color="black", linestyle="--", linewidth=1.1)

    ax_top.legend(lines, labels, loc="upper left", frameon=True, fontsize=8)
    ax_top.set_title("HORIZON-MCF Shock Response: Demand, Queue & Trusted Horizon")

    ax_bot.step(
        steps,
        horizon_vals,
        where="post",
        color="#2ca02c",
        linewidth=1.8,
        label=f"Trusted Horizon ({horizon_col})",
    )
    h_max_plot = max(5.0, float(np.nanmax(horizon_vals)) if horizon_vals.size else 5.0)
    ax_bot.set_ylim(-0.25, h_max_plot + 0.5)
    ax_bot.set_yticks(np.arange(0, int(np.ceil(h_max_plot)) + 1))
    ax_bot.set_xlabel("Simulation Step (t)")
    ax_bot.set_ylabel("Trusted Horizon H_i(t)")
    ax_bot.grid(True, linestyle="--", alpha=0.35)
    ax_bot.legend(loc="lower right", frameon=True, fontsize=8)

    fig.tight_layout()
    fig.savefig(dest, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return dest


def generate_benchmark_plots(
    raw_df: pd.DataFrame,
    phase_df: pd.DataFrame,
    sample_trace_df: pd.DataFrame | None,
    plot_dir: Path,
) -> list[Path]:
    """Generate 300-DPI headless matplotlib PNGs for benchmark results.

    Creates:
    1. ``fulfilment_by_scenario.png`` (grouped bars with exact Student-t 95% CI error bars)
    2. ``phase_dominance_heatmap.png`` (controllers × phases mean fulfilment matrix)
    3. ``horizon_shock_response.png`` (when ``sample_trace_df`` is provided and non-empty)
    """
    out_dir = Path(plot_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    if not raw_df.empty:
        generated.append(
            _plot_fulfilment_by_scenario(raw_df, out_dir / "fulfilment_by_scenario.png")
        )
    if not phase_df.empty:
        generated.append(
            _plot_phase_dominance_heatmap(phase_df, out_dir / "phase_dominance_heatmap.png")
        )
    if sample_trace_df is not None and not sample_trace_df.empty:
        generated.append(
            _plot_horizon_shock_response(sample_trace_df, out_dir / "horizon_shock_response.png")
        )
    return generated

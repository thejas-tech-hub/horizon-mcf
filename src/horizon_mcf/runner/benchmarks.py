"""Held-out multi-seed benchmark engine, phase attribution, paired stats, and plotting."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

from horizon_mcf.contracts import BaseAllocator, Stage1Output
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
    "select_best_fixed_h_per_phase",
    "evaluate_central_claim",
    "run_benchmark_suite",
    "plot_per_lead_gate_trace",
    "generate_benchmark_plots",
]

# Strictly disjoint seed registries to prevent tuning leakage into Finals test results.
VALIDATION_SEEDS: tuple[int, ...] = tuple(range(0, 10))
TEST_SEEDS: tuple[int, ...] = tuple(range(1000, 1030))

_FIXED_H_PATTERN = re.compile(r"^Fixed-H[0-5]$")

_LOWER_IS_BETTER_METRICS: frozenset[str] = frozenset(
    {
        "recovery_steps",
        "false_alarm_rate",
        "false_alarm_rate_max_zone",
        "any_false_alarm_episode",
        "detection_delay",
        "detection_delay_first_zone",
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

    Computes bounded backlog-aware phase fulfilment:
        ``F_phase = sum(requests_served in [s, e)) / (Q_start + sum(requests_arrived in [s, e)))``
    where ``Q_start`` is the queue entering step ``s`` (``0.0`` when ``s == 0``,
    otherwise ``total_queue`` recorded at step ``s - 1``). Returns ``1.0`` when the
    denominator is ``0.0``, and is guaranteed strictly within ``[0.0, 1.0]``.

    Also reports ``jains_index``, ``mean_queue``, ``mean_trusted_horizon``, and
    secondary ``mean_step_service_ratio`` (mean of per-step ``fulfilment_rate``
    when present). Empty intervals return ``np.nan`` for each metric.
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
            if phase.start_step == 0:
                q_start = 0.0
            else:
                prev_rows = step_df.loc[steps == (phase.start_step - 1), "total_queue"]
                q_start = float(prev_rows.iloc[-1]) if not prev_rows.empty else 0.0

            arrived_sum = float(sub["requests_arrived"].sum())
            served_sum = float(sub["requests_served"].sum())
            denom = q_start + arrived_sum
            bounded_fulfilment = (
                float(np.clip(served_sum / denom, 0.0, 1.0)) if denom > 0.0 else 1.0
            )
            results[phase.name] = {
                "fulfilment": bounded_fulfilment,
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


def _paired_stats_on_slice(
    slice_df: pd.DataFrame,
    target_controller: str,
    baseline_controller: str,
    metric: str,
    context_label: str,
    *,
    higher_is_better: bool | None = None,
) -> dict[str, float]:
    """Core 1-to-1 seed-aligned paired statistics helper."""
    target_df = slice_df.loc[slice_df["controller"] == target_controller]
    base_df = slice_df.loc[slice_df["controller"] == baseline_controller]

    if target_df.empty:
        raise ValueError(
            f"No rows found for target controller {target_controller!r} in {context_label}"
        )
    if base_df.empty:
        raise ValueError(
            f"No rows found for baseline controller {baseline_controller!r} in {context_label}"
        )

    if target_df["seed"].duplicated().any():
        raise ValueError(
            f"Duplicate seeds found for controller {target_controller!r} in {context_label}"
        )
    if base_df["seed"].duplicated().any():
        raise ValueError(
            f"Duplicate seeds found for controller {baseline_controller!r} in {context_label}"
        )

    target_seeds = set(target_df["seed"].tolist())
    base_seeds = set(base_df["seed"].tolist())
    if target_seeds != base_seeds:
        only_target = sorted(target_seeds - base_seeds)
        only_base = sorted(base_seeds - target_seeds)
        raise ValueError(
            f"Seeds do not pair 1-to-1 between {target_controller!r} and "
            f"{baseline_controller!r} in {context_label} "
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

    nonzero_diffs = diffs[diffs != 0.0]
    n_nonzero = int(nonzero_diffs.size)
    if n_nonzero == 0:
        wilcoxon_pvalue = 1.0
    elif n < 2:
        wilcoxon_pvalue = float(np.nan)
    else:
        has_ties = np.unique(np.abs(nonzero_diffs)).size < n_nonzero
        if n_nonzero <= 25 and not has_ties:
            res = stats.wilcoxon(
                nonzero_diffs, zero_method="wilcox", alternative="two-sided", method="exact"
            )
        else:
            res = stats.wilcoxon(nonzero_diffs, zero_method="wilcox", alternative="two-sided")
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
    return _paired_stats_on_slice(
        scen_df,
        target_controller,
        baseline_controller,
        metric,
        f"scenario {scenario!r}",
        higher_is_better=higher_is_better,
    )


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


def select_best_fixed_h_per_phase(val_phase_df: pd.DataFrame) -> dict[tuple[str, str], str]:
    """Select the highest-mean-fulfilment ``Fixed-H0..Fixed-H5`` per ``(scenario, phase)``.

    Intended to be called strictly on validation runs so held-out test evaluations
    avoid post-hoc winner-selection bias. Ties break deterministically by controller name.
    """
    required_cols = {"scenario", "phase", "controller", "fulfilment"}
    missing = required_cols.difference(val_phase_df.columns)
    if missing:
        raise ValueError(f"val_phase_df is missing required columns: {sorted(missing)}")

    fixed_mask = val_phase_df["controller"].astype(str).apply(
        lambda c: bool(_FIXED_H_PATTERN.match(c))
    )
    fixed_df = val_phase_df.loc[fixed_mask]
    if fixed_df.empty:
        return {}

    best_by_phase: dict[tuple[str, str], str] = {}
    for (scenario, phase), grp in fixed_df.groupby(["scenario", "phase"], sort=False):
        means = grp.groupby("controller", sort=False)["fulfilment"].mean().dropna()
        if means.empty:
            continue
        best_ctrl = min(means.items(), key=lambda item: (-float(item[1]), str(item[0])))[0]
        best_by_phase[(str(scenario), str(phase))] = str(best_ctrl)
    return best_by_phase


def evaluate_central_claim(
    phase_df: pd.DataFrame,
    best_fixed_by_phase: Mapping[tuple[str, str], str],
    target_controller: str = "HORIZON-MCF",
    margin: float = 0.02,
) -> pd.DataFrame:
    """Evaluate phase-level paired non-inferiority of ``target_controller`` vs. best Fixed-H.

    For each ``(scenario, phase)`` in ``best_fixed_by_phase`` that appears in
    ``phase_df``, pairs ``target_controller`` against the pre-selected ``best_fixed_h``
    on matching seeds and computes:
    - ``mean_diff = target - best_fixed_h`` and ``median_diff``
    - exact Student-t 95% CI ``[ci95_low, ci95_high]``
    - two-sided Wilcoxon p-value and ``win_rate``
    - ``non_inferior_2pp``: ``ci95_low >= -margin`` (statistically within ``margin`` or better)
    - ``beats_best_fixed``: ``ci95_low > 0.0``
    """
    required_cols = {"scenario", "phase", "controller", "seed", "fulfilment"}
    missing = required_cols.difference(phase_df.columns)
    if missing:
        raise ValueError(f"phase_df is missing required columns: {sorted(missing)}")
    if not np.isfinite(margin) or margin < 0.0:
        raise ValueError(f"margin must be finite and >= 0, got {margin!r}")

    columns = [
        "scenario",
        "phase",
        "target_controller",
        "best_fixed_h",
        "n_pairs",
        "target_mean",
        "best_fixed_mean",
        "mean_diff",
        "median_diff",
        "ci95_low",
        "ci95_high",
        "wilcoxon_pvalue",
        "win_rate",
        "margin",
        "non_inferior_2pp",
        "beats_best_fixed",
    ]
    rows: list[dict[str, Any]] = []

    for (scenario, phase), best_fixed in best_fixed_by_phase.items():
        sub = phase_df.loc[
            (phase_df["scenario"] == scenario) & (phase_df["phase"] == phase)
        ]
        if sub.empty:
            continue
        present = set(sub["controller"].astype(str).unique())
        if target_controller not in present or best_fixed not in present:
            continue

        comp = _paired_stats_on_slice(
            sub,
            target_controller=target_controller,
            baseline_controller=best_fixed,
            metric="fulfilment",
            context_label=f"phase ({scenario!r}, {phase!r})",
            higher_is_better=True,
        )
        t_mean = float(sub.loc[sub["controller"] == target_controller, "fulfilment"].mean())
        b_mean = float(sub.loc[sub["controller"] == best_fixed, "fulfilment"].mean())
        ci_low = comp["ci95_low"]

        rows.append(
            {
                "scenario": scenario,
                "phase": phase,
                "target_controller": target_controller,
                "best_fixed_h": best_fixed,
                "n_pairs": int(comp["n_pairs"]),
                "target_mean": t_mean,
                "best_fixed_mean": b_mean,
                "mean_diff": comp["mean_diff"],
                "median_diff": comp["median_diff"],
                "ci95_low": ci_low,
                "ci95_high": comp["ci95_high"],
                "wilcoxon_pvalue": comp["wilcoxon_pvalue"],
                "win_rate": comp["win_rate"],
                "margin": float(margin),
                "non_inferior_2pp": bool(np.isfinite(ci_low) and ci_low >= -margin),
                "beats_best_fixed": bool(np.isfinite(ci_low) and ci_low > 0.0),
            }
        )

    return pd.DataFrame(rows, columns=columns)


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


def _format_censored_recovery(grp: pd.DataFrame) -> str:
    """Format right-censored recovery steps with explicit recovery percentage."""
    if "recovered" not in grp.columns:
        return _format_mean_t_ci(grp["recovery_steps"], decimals=1)

    rec_series = grp["recovered"].dropna()
    if rec_series.empty:
        return "N/A"

    rec_bools = rec_series.astype(bool).to_numpy()
    rec_pct = 100.0 * float(np.mean(rec_bools))
    steps_str = _format_mean_t_ci(grp["recovery_steps"], decimals=1)
    return f"{steps_str} ({rec_pct:.0f}% rec)"


def _render_oracle_capture_section(raw_df: pd.DataFrame) -> list[str]:
    if raw_df.empty or "ClairvoyantOracle" not in set(raw_df["controller"].astype(str)):
        return []

    controllers_present = set(raw_df["controller"].astype(str))
    has_greedy = "ProportionalGreedy" in controllers_present
    has_propmcf = "ProportionalMCF" in controllers_present
    if not has_greedy and not has_propmcf:
        return []

    cols = ["Scenario", "Controller", "Fulfilment"]
    aligns = ["---", "---", "---:"]
    if has_greedy:
        cols.append("oracle_capture_vs_greedy")
        aligns.append("---:")
    if has_propmcf:
        cols.append("oracle_capture_vs_propmcf")
        aligns.append("---:")

    lines = [
        "",
        "## Oracle Capture Ratios",
        "",
        "*ClairvoyantOracle is an unbuffered expected-rate stochastic reference (using true "
        "Poisson means without ACI); values greater than 1.0 occur when ACI-buffered planners "
        "serve slightly more realized orders on finite samples.*",
        "",
        "| " + " | ".join(cols) + " |",
        "|" + "|".join(aligns) + "|",
    ]

    for scenario, scen_grp in raw_df.groupby("scenario", sort=False):
        ctrl_means = scen_grp.groupby("controller", sort=False)["overall_fulfilment"].mean()
        if "ClairvoyantOracle" not in ctrl_means.index:
            continue
        oracle_val = float(ctrl_means["ClairvoyantOracle"])
        greedy_val = float(ctrl_means["ProportionalGreedy"]) if has_greedy and "ProportionalGreedy" in ctrl_means.index else float(np.nan)
        propmcf_val = float(ctrl_means["ProportionalMCF"]) if has_propmcf and "ProportionalMCF" in ctrl_means.index else float(np.nan)

        for controller, val in ctrl_means.items():
            fval = float(val)
            row_cells = [str(scenario), str(controller), f"{fval:.4f}"]
            if has_greedy:
                cap_g = compute_oracle_capture_ratio(fval, greedy_val, oracle_val)
                row_cells.append(f"{cap_g:.4f}" if np.isfinite(cap_g) else "N/A")
            if has_propmcf:
                cap_p = compute_oracle_capture_ratio(fval, propmcf_val, oracle_val)
                row_cells.append(f"{cap_p:.4f}" if np.isfinite(cap_p) else "N/A")
            lines.append("| " + " | ".join(row_cells) + " |")

    return lines


def _render_central_claim_section(
    central_claim_df: pd.DataFrame | None, *, selection_note: str | None = None
) -> list[str]:
    if central_claim_df is None or central_claim_df.empty:
        return []

    lines = [
        "",
        "## Central Claim: Phase-Level Non-Inferiority vs. Best Fixed-H",
        "",
    ]
    if selection_note:
        lines.extend([selection_note, ""])

    lines.extend(
        [
            "| Scenario | Phase | Target | Best Fixed-H | Target Mean | Fixed Mean "
            "| Mean Diff | 95% Student-t CI | Wilcoxon p | Win Rate | Non-Inf (2pp) | Beats Fixed |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|",
        ]
    )

    for _, row in central_claim_df.iterrows():
        ci_str = (
            f"[{row['ci95_low']:+.4f}, {row['ci95_high']:+.4f}]"
            if np.isfinite(row["ci95_low"]) and np.isfinite(row["ci95_high"])
            else "N/A"
        )
        p_str = f"{row['wilcoxon_pvalue']:.4g}" if np.isfinite(row["wilcoxon_pvalue"]) else "N/A"
        win_str = f"{100.0 * row['win_rate']:.1f}%" if np.isfinite(row["win_rate"]) else "N/A"
        lines.append(
            f"| {row['scenario']} | {row['phase']} | {row['target_controller']} | "
            f"{row['best_fixed_h']} | {row['target_mean']:.4f} | {row['best_fixed_mean']:.4f} | "
            f"{row['mean_diff']:+.4f} | {ci_str} | {p_str} | {win_str} | "
            f"{'PASS' if row['non_inferior_2pp'] else 'FAIL'} | "
            f"{'YES' if row['beats_best_fixed'] else 'NO'} |"
        )
    return lines


def _render_summary_markdown(
    raw_df: pd.DataFrame,
    *,
    split: str,
    num_seeds: int,
    central_claim_df: pd.DataFrame | None = None,
    selection_note: str | None = None,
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
        "*Right-censored: mean ± Student-t 95% CI is conditional on recovered episodes only, alongside `% rec`.*",
        "",
        "| Scenario | Controller | Fulfilment | Recovery Steps (among recovered) | Jain's Index "
        "| False Alarm | Detection Delay | ACI Cov. | Queue Slope | p95 Latency (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    if not raw_df.empty:
        for (scenario, controller), grp in raw_df.groupby(
            ["scenario", "controller"], sort=False
        ):
            aci_str = (
                _format_mean_t_ci(grp["aci_empirical_coverage"], decimals=4)
                if "aci_empirical_coverage" in grp.columns
                else "N/A"
            )
            lines.append(
                "| {scenario} | {controller} | {fulf} | {rec} | {jain} | {far} | {delay} | {aci} | {slope} | {p95} |".format(
                    scenario=scenario,
                    controller=controller,
                    fulf=_format_mean_t_ci(grp["overall_fulfilment"], decimals=4),
                    rec=_format_censored_recovery(grp),
                    jain=_format_mean_t_ci(grp["jains_index"], decimals=4),
                    far=_format_mean_t_ci(grp["false_alarm_rate"], decimals=4),
                    delay=_format_mean_t_ci(grp["detection_delay"], decimals=1),
                    aci=aci_str,
                    slope=_format_mean_t_ci(grp["queue_drift_slope"], decimals=4),
                    p95=_format_mean_t_ci(grp["p95_latency_ms"], decimals=2),
                )
            )

    lines.extend(_render_oracle_capture_section(raw_df))
    lines.extend(_render_central_claim_section(central_claim_df, selection_note=selection_note))
    return "\n".join(lines) + "\n"


def run_benchmark_suite(
    scenarios: Mapping[str, Any],
    controller_factories: Mapping[str, Callable[[], BaseAllocator]],
    seeds: Sequence[int],
    output_dir: Path,
    *,
    split: str | None = None,
    best_fixed_by_phase: Mapping[tuple[str, str], str] | None = None,
    target_controller: str = "HORIZON-MCF",
    non_inferiority_margin: float = 0.02,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all ``(scenario, controller, seed)`` episodes and persist CSVs and Markdown summary.

    Saves into ``output_dir``:
    - ``raw_episodes.csv`` (episode-level metrics + ``git_commit`` + ``split``)
    - ``phase_metrics.csv`` (episode × phase breakdown with bounded backlog-aware fulfilment)
    - ``central_claim_report.csv`` (when Fixed-H and ``target_controller`` are present)
    - ``summary_table.md`` (means ± exact Student-t 95% CIs, censored recovery, ACI coverage,
      oracle capture ratios, and phase-level non-inferiority table)
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_list = [int(s) for s in seeds]
    split_name = split if split is not None else _infer_split_name(seed_list)

    raw_rows: list[dict[str, Any]] = []
    phase_rows: list[dict[str, Any]] = []
    total_runs = len(scenarios) * len(controller_factories) * len(seed_list)
    done_runs = 0

    for scenario_name, scenario_spec in scenarios.items():
        env_factory, configured_phases, shock_step, shock_zones = _resolve_scenario(
            scenario_name, scenario_spec
        )

        for controller_name, factory in controller_factories.items():
            for seed in seed_list:
                done_runs += 1
                print(
                    f"[{done_runs}/{total_runs}] {scenario_name} | {controller_name} (seed {seed})",
                    flush=True,
                )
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

    central_claim_df: pd.DataFrame | None = None
    selection_note: str | None = None
    if not phase_df.empty and target_controller in set(phase_df["controller"].astype(str)):
        if best_fixed_by_phase is not None:
            selected = dict(best_fixed_by_phase)
            selection_note = (
                "Best `Fixed-H` per phase was pre-selected on an external validation split."
            )
        else:
            selected = select_best_fixed_h_per_phase(phase_df)
            if selected:
                selection_note = (
                    "Best `Fixed-H` per phase was selected on this split."
                    if split_name != "test"
                    else "WARNING: Best `Fixed-H` per phase was selected on `test`; pass "
                    "`--val-phase-csv` from validation for strict leak-free selection."
                )
        if selected:
            central_claim_df = evaluate_central_claim(
                phase_df,
                selected,
                target_controller=target_controller,
                margin=non_inferiority_margin,
            )
            if not central_claim_df.empty:
                central_claim_df.to_csv(out_dir / "central_claim_report.csv", index=False)

    summary_md = _render_summary_markdown(
        raw_df,
        split=split_name,
        num_seeds=len(seed_list),
        central_claim_df=central_claim_df,
        selection_note=selection_note,
    )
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
    cbar.set_label("Mean Bounded Phase Fulfilment")

    ax.set_xticks(np.arange(len(phase_cols)))
    ax.set_xticklabels(phase_cols, rotation=25, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(controllers)))
    ax.set_yticklabels(controllers, fontsize=9)
    ax.set_title("Phase Dominance Heatmap (Mean Fulfilment; * = Phase Best)")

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


def _frozen_spans(frozen: np.ndarray) -> list[tuple[int, int]]:
    """Return contiguous ``(start, end)`` index spans where ``frozen`` is True."""
    spans: list[tuple[int, int]] = []
    start: int | None = None
    for idx, flag in enumerate(frozen):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            spans.append((start, idx))
            start = None
    if start is not None:
        spans.append((start, len(frozen)))
    return spans


def plot_per_lead_gate_trace(
    snapshots_history: Sequence[Stage1Output],
    zone_id: int,
    shock_step: int | None,
    output_path: Path,
) -> Path:
    """Plot per-lead normalized errors vs. P99 thresholds, freeze spans, and ``H_i(t)``.

    Saves a 300-DPI headless matplotlib PNG at ``output_path`` showing each lead
    ``h = 1..H_max`` in its own subplot (normalized error vs. rolling P99 threshold
    with shaded ``window_frozen`` spans) plus the resulting trusted horizon step
    curve ``H_i(t)`` at the bottom.
    """
    if not snapshots_history:
        raise ValueError("snapshots_history must be non-empty")

    zone_snaps = []
    for step_idx, out in enumerate(snapshots_history):
        match = next((s for s in out.zone_snapshots if s.zone_id == zone_id), None)
        if match is None:
            raise ValueError(f"zone_id={zone_id} not found in Stage1Output at step {step_idx}")
        zone_snaps.append(match)

    n_steps = len(zone_snaps)
    h_max = int(zone_snaps[0].forecasts.shape[0])
    steps = np.arange(n_steps, dtype=np.float64)

    errors = np.vstack([s.normalized_errors for s in zone_snaps])
    thresholds = np.vstack([s.thresholds for s in zone_snaps])
    frozen = np.array([bool(s.window_frozen) for s in zone_snaps], dtype=np.bool_)
    horizons = np.array([int(s.trusted_horizon) for s in zone_snaps], dtype=np.float64)
    spans = _frozen_spans(frozen)

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        h_max + 1,
        1,
        figsize=(10.0, max(6.5, 1.65 * (h_max + 1))),
        sharex=True,
    )
    cmap = plt.get_cmap("tab10")

    for h in range(h_max):
        ax = axes[h]
        for s_idx, (sp_start, sp_end) in enumerate(spans):
            ax.axvspan(
                sp_start,
                sp_end,
                color="#f4a6a6",
                alpha=0.35,
                label="Window frozen" if s_idx == 0 else None,
            )
        ax.plot(
            steps,
            errors[:, h],
            color=cmap(h % 10),
            linewidth=1.15,
            label=f"Lead h={h + 1} norm. error",
        )
        ax.plot(
            steps,
            thresholds[:, h],
            color="#d62728",
            linestyle="--",
            linewidth=1.15,
            label="P99 threshold",
        )
        if shock_step is not None:
            ax.axvline(
                shock_step,
                color="black",
                linestyle=":",
                linewidth=1.1,
                label="Shock onset" if h == 0 else None,
            )
        ax.set_ylabel(f"Lead h={h + 1}")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(loc="upper right", frameon=True, fontsize=7.5, ncol=2)

    ax_h = axes[h_max]
    for s_idx, (sp_start, sp_end) in enumerate(spans):
        ax_h.axvspan(
            sp_start,
            sp_end,
            color="#f4a6a6",
            alpha=0.35,
            label="Window frozen" if s_idx == 0 else None,
        )
    ax_h.step(
        steps,
        horizons,
        where="post",
        color="#2ca02c",
        linewidth=1.8,
        label=f"Trusted Horizon H_{zone_id}(t)",
    )
    if shock_step is not None:
        ax_h.axvline(shock_step, color="black", linestyle=":", linewidth=1.1, label="Shock onset")
    ax_h.set_ylim(-0.25, h_max + 0.5)
    ax_h.set_yticks(np.arange(0, h_max + 1))
    ax_h.set_ylabel(f"H_{zone_id}(t)")
    ax_h.set_xlabel("Simulation Step (t)")
    ax_h.grid(True, linestyle="--", alpha=0.3)
    ax_h.legend(loc="lower right", frameon=True, fontsize=8)

    fig.suptitle(f"Per-Lead Trust Gate Diagnostic Trace — Zone {zone_id}", y=0.995, fontsize=11)
    fig.tight_layout()
    fig.savefig(dest, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return dest


def generate_benchmark_plots(
    raw_df: pd.DataFrame,
    phase_df: pd.DataFrame,
    sample_trace_df: pd.DataFrame | None,
    plot_dir: Path,
    *,
    sample_stage1_history: Sequence[Stage1Output] | None = None,
    trace_zone_id: int = 0,
    trace_shock_step: int | None = None,
) -> list[Path]:
    """Generate 300-DPI headless matplotlib PNGs for benchmark results.

    Creates:
    1. ``fulfilment_by_scenario.png`` (grouped bars with clamped Student-t 95% CI error bars)
    2. ``phase_dominance_heatmap.png`` (controllers × phases mean fulfilment matrix)
    3. ``horizon_shock_response.png`` (when ``sample_trace_df`` is provided and non-empty)
    4. ``per_lead_gate_trace.png`` (when ``sample_stage1_history`` is provided and non-empty)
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
    if sample_stage1_history:
        generated.append(
            plot_per_lead_gate_trace(
                sample_stage1_history,
                zone_id=trace_zone_id,
                shock_step=trace_shock_step,
                output_path=out_dir / "per_lead_gate_trace.png",
            )
        )
    return generated

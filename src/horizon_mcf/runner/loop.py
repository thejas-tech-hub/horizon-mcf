"""End-to-end closed-loop runner, controller wrapper, and evaluation metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
import subprocess
import time
from typing import Any

import numpy as np
import pandas as pd

from horizon_mcf.allocator.mcf import MinCostFlowDispatcher
from horizon_mcf.contracts import (
    BaseAllocator,
    DispatchAction,
    FleetObservation,
    Stage1Output,
    Stage1Planner,
    Stage2Dispatcher,
    ZoneGateSnapshot,
)
from horizon_mcf.simulator.env import FleetEnv

__all__ = [
    "StubStage1Planner",
    "HorizonMCFController",
    "EpisodeResult",
    "compute_jains_index",
    "compute_recovery_steps",
    "compute_queue_drift_slope",
    "compute_gate_diagnostics",
    "run_episode",
]

_STEP_COLUMNS = [
    "step",
    "requests_arrived",
    "requests_served",
    "fulfilment_rate",
    "total_queue",
    "jains_index",
    "mean_trusted_horizon",
    "decision_latency_ms",
]


class StubStage1Planner:
    """Placeholder Stage 1 planner using naive persistence forecasts over ``H_max``.

    Implements the ``Stage1Planner`` protocol so the full closed loop and
    Stage 2 dispatcher can be tested end-to-end prior to Stage 1 RLS/trust-gate
    integration.
    """

    def __init__(self, h_max: int = 5, gamma: float = 0.9) -> None:
        if not isinstance(h_max, int) or isinstance(h_max, bool) or h_max < 1:
            raise ValueError(f"h_max must be an integer >= 1, got {h_max!r}")
        if not np.isfinite(gamma) or not (0.0 < gamma <= 1.0):
            raise ValueError(f"gamma must be in (0, 1], got {gamma!r}")
        self.h_max = h_max
        self.gamma = float(gamma)
        self._discount_weights = self.gamma ** np.arange(self.h_max, dtype=np.float64)

    def reset(self) -> None:
        """Reset planner state (stateless stub)."""

    def plan(self, obs: FleetObservation) -> Stage1Output:
        """Produce naive persistence forecasts and baseline continuous zone targets."""
        n = int(obs.num_zones)
        arriving = obs.arriving_within(self.h_max)
        denom = float(obs.capacity_c * self.h_max)

        snapshots: list[ZoneGateSnapshot] = []
        continuous_targets = np.empty(n, dtype=np.float64)
        trusted_horizons = np.full(n, self.h_max, dtype=np.int64)

        trusted_leads = np.ones(self.h_max, dtype=np.bool_)
        zero_errors = np.zeros(self.h_max, dtype=np.float64)
        unit_thresholds = np.ones(self.h_max, dtype=np.float64)

        for zone_id in range(n):
            forecasts = np.full(self.h_max, float(obs.observed_demand[zone_id]), dtype=np.float64)
            discounted_demand = float(np.dot(self._discount_weights, forecasts))
            target = max(
                0.0,
                (float(obs.queues[zone_id]) + discounted_demand) / denom
                - float(arriving[zone_id]),
            )
            continuous_targets[zone_id] = target
            snapshots.append(
                ZoneGateSnapshot(
                    zone_id=zone_id,
                    forecasts=forecasts,
                    trusted_leads=trusted_leads,
                    trusted_horizon=self.h_max,
                    window_frozen=False,
                    steps_frozen=0,
                    normalized_errors=zero_errors,
                    thresholds=unit_thresholds,
                    aci_buffer=0.0,
                    continuous_target=target,
                )
            )

        return Stage1Output(
            zone_snapshots=tuple(snapshots),
            continuous_targets=continuous_targets,
            trusted_horizons=trusted_horizons,
        )


class HorizonMCFController:
    """Two-stage HORIZON-MCF allocator combining a Stage 1 planner and Stage 2 dispatcher.

    Implements ``BaseAllocator`` while recording ``last_stage1_output`` and
    per-step decision latency (``stage1_ms + stage2_ms``) for diagnostics.
    """

    def __init__(
        self,
        stage1: Stage1Planner,
        stage2: Stage2Dispatcher | None = None,
    ) -> None:
        self.stage1 = stage1
        self.stage2: Stage2Dispatcher = (
            stage2 if stage2 is not None else MinCostFlowDispatcher()
        )
        self.last_stage1_output: Stage1Output | None = None
        self.last_stage1_latency_ms: float = 0.0
        self.last_stage2_latency_ms: float = 0.0
        self.last_decision_latency_ms: float = 0.0

    def reset(self) -> None:
        """Reset Stage 1 planner state and clear cached diagnostics."""
        self.stage1.reset()
        self.last_stage1_output = None
        self.last_stage1_latency_ms = 0.0
        self.last_stage2_latency_ms = 0.0
        self.last_decision_latency_ms = 0.0

    def act(self, obs: FleetObservation) -> DispatchAction:
        """Run Stage 1 planning followed by Stage 2 dispatch and record latencies."""
        t0 = time.perf_counter()
        stage1_output = self.stage1.plan(obs)
        t1 = time.perf_counter()
        action = self.stage2.dispatch(obs, stage1_output.continuous_targets)
        t2 = time.perf_counter()

        stage1_ms = (t1 - t0) * 1000.0
        stage2_ms = (t2 - t1) * 1000.0

        self.last_stage1_output = stage1_output
        self.last_stage1_latency_ms = stage1_ms
        self.last_stage2_latency_ms = stage2_ms
        self.last_decision_latency_ms = stage1_ms + stage2_ms
        return action


def compute_jains_index(service_ratios: np.ndarray) -> float:
    """Compute Jain's fairness index ``(sum(x)^2) / (n * sum(x^2))``.

    Returns ``1.0`` when ``service_ratios`` is empty or all entries are zero.
    Raises ``ValueError`` if any entry is negative or non-finite.
    """
    x = np.asarray(service_ratios, dtype=np.float64).ravel()
    if x.size == 0:
        return 1.0
    if not np.all(np.isfinite(x)) or np.any(x < 0.0):
        raise ValueError("service_ratios must contain finite non-negative values")
    sq_sum = float(np.dot(x, x))
    if sq_sum == 0.0:
        return 1.0
    return float(np.clip((float(x.sum()) ** 2) / (x.size * sq_sum), 0.0, 1.0))


def compute_recovery_steps(
    step_fulfilment: np.ndarray,
    shock_step: int | None,
    window: int = 20,
    tol: float = 0.02,
) -> tuple[float, bool]:
    """Compute right-censored recovery time after ``shock_step``.

    Pre-shock baseline is the mean of ``step_fulfilment[max(0, shock_step - window):shock_step]``.
    The recovery threshold is strictly ``baseline - tol`` (by default, 2 percentage
    points below the pre-shock baseline). Recovery is declared at the first step
    ``t >= shock_step`` such that ``step_fulfilment`` stays ``>= baseline - tol``
    for at least 3 consecutive steps (``t, t+1, t+2``), returning
    ``(float(t - shock_step), True)``.

    When ``shock_step is None`` (or lacks valid pre-/post-shock data), or when the
    episode is right-censored (never recovers before the episode ends), returns
    ``(np.nan, False)`` so censored runs are never misrepresented as exact recovery
    times.
    """
    if shock_step is None:
        return float(np.nan), False

    vals = np.asarray(step_fulfilment, dtype=np.float64).ravel()
    total_steps = vals.size
    if shock_step <= 0 or shock_step >= total_steps:
        return float(np.nan), False
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window!r}")
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError(f"tol must be finite and >= 0, got {tol!r}")

    pre_start = max(0, shock_step - window)
    baseline = float(np.mean(vals[pre_start:shock_step]))
    threshold = baseline - tol
    required_consecutive = 3

    streak = 0
    for idx in range(shock_step, total_steps):
        if vals[idx] >= threshold:
            streak += 1
            if streak >= required_consecutive:
                recovery_start = idx - required_consecutive + 1
                return float(recovery_start - shock_step), True
        else:
            streak = 0

    return float(np.nan), False


def compute_queue_drift_slope(total_queues: np.ndarray) -> float:
    """Compute the ordinary least-squares slope of ``total_queues`` vs. step index ``t``."""
    y = np.asarray(total_queues, dtype=np.float64).ravel()
    if y.size < 2:
        return 0.0
    t = np.arange(y.size, dtype=np.float64)
    t_centered = t - t.mean()
    denom = float(np.dot(t_centered, t_centered))
    if denom == 0.0:
        return 0.0
    return float(np.dot(t_centered, y - y.mean()) / denom)


def _empty_gate_diagnostics() -> dict[str, float]:
    return {
        "false_alarm_rate": float(np.nan),
        "false_alarm_rate_max_zone": float(np.nan),
        "any_false_alarm_episode": float(np.nan),
        "detection_delay": float(np.nan),
        "detection_delay_first_zone": float(np.nan),
        "shocked_zones_detected_frac": float(np.nan),
    }


def compute_gate_diagnostics(
    snapshots_history: Sequence[Stage1Output],
    shock_step: int | None,
    shock_zones: Sequence[int] | None,
    warmup_steps: int = 0,
) -> dict[str, float]:
    """Compute system-wide and per-zone Stage 1 trust-gate diagnostics.

    Pre-shock false-alarm statistics are evaluated strictly after ``warmup_steps``
    (on ``[warmup_steps, shock_step)``, or ``[warmup_steps, T)`` if ``shock_step is None``)
    so cold-start calibration steps are never miscounted as false alarms.

    Returns a dictionary containing:
    - ``false_alarm_rate``: overall pre-shock post-warmup fraction of zone-steps
      where ``trusted_horizon < H_max``.
    - ``false_alarm_rate_max_zone``: worst single-zone pre-shock post-warmup rate.
    - ``any_false_alarm_episode``: ``1.0`` if any zone alarmed pre-shock post-warmup,
      else ``0.0`` (``np.nan`` if no pre-shock post-warmup steps exist).
    - ``detection_delay``: mean delay (in steps from ``shock_step``) across detected
      shocked zones (``np.nan`` if no shock or none detected).
    - ``detection_delay_first_zone``: minimum delay across shocked zones.
    - ``shocked_zones_detected_frac``: fraction of ``shock_zones`` that dropped
      ``trusted_horizon < H_max`` on or after ``shock_step``.
    """
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps!r}")
    if not snapshots_history:
        return _empty_gate_diagnostics()

    total_steps = len(snapshots_history)
    pre_start = min(int(warmup_steps), total_steps)
    pre_end = total_steps if shock_step is None else max(0, min(int(shock_step), total_steps))

    if pre_end > pre_start:
        zone_alarms: dict[int, int] = {}
        zone_steps: dict[int, int] = {}
        for stage1_out in snapshots_history[pre_start:pre_end]:
            for snap in stage1_out.zone_snapshots:
                z = snap.zone_id
                h_max = snap.forecasts.shape[0]
                zone_steps[z] = zone_steps.get(z, 0) + 1
                if snap.trusted_horizon < h_max:
                    zone_alarms[z] = zone_alarms.get(z, 0) + 1
                else:
                    zone_alarms.setdefault(z, 0)

        total_zone_steps = sum(zone_steps.values())
        total_alarms = sum(zone_alarms.values())
        if total_zone_steps > 0:
            false_alarm_rate = float(total_alarms / total_zone_steps)
            per_zone_rates = [
                zone_alarms[z] / zone_steps[z]
                for z in zone_steps
                if zone_steps[z] > 0
            ]
            false_alarm_rate_max_zone = float(max(per_zone_rates))
            any_false_alarm_episode = 1.0 if total_alarms > 0 else 0.0
        else:
            false_alarm_rate = float(np.nan)
            false_alarm_rate_max_zone = float(np.nan)
            any_false_alarm_episode = float(np.nan)
    else:
        false_alarm_rate = float(np.nan)
        false_alarm_rate_max_zone = float(np.nan)
        any_false_alarm_episode = float(np.nan)

    detection_delay = float(np.nan)
    detection_delay_first_zone = float(np.nan)
    shocked_zones_detected_frac = float(np.nan)

    if shock_step is not None and shock_zones and 0 <= shock_step < total_steps:
        unique_targets = list(dict.fromkeys(int(z) for z in shock_zones))
        target_set = set(unique_targets)
        first_detection: dict[int, float] = {}

        for step_idx in range(shock_step, total_steps):
            stage1_out = snapshots_history[step_idx]
            for snap in stage1_out.zone_snapshots:
                if snap.zone_id in target_set and snap.zone_id not in first_detection:
                    if snap.trusted_horizon < snap.forecasts.shape[0]:
                        first_detection[snap.zone_id] = float(step_idx - shock_step)
            if len(first_detection) == len(unique_targets):
                break

        shocked_zones_detected_frac = float(len(first_detection) / len(unique_targets))
        if first_detection:
            delays = list(first_detection.values())
            detection_delay = float(np.mean(delays))
            detection_delay_first_zone = float(min(delays))

    return {
        "false_alarm_rate": false_alarm_rate,
        "false_alarm_rate_max_zone": false_alarm_rate_max_zone,
        "any_false_alarm_episode": any_false_alarm_episode,
        "detection_delay": detection_delay,
        "detection_delay_first_zone": detection_delay_first_zone,
        "shocked_zones_detected_frac": shocked_zones_detected_frac,
    }


def _extract_stage1_planner(controller: BaseAllocator) -> object | None:
    """Return the underlying Stage 1 planner if wrapped by a two-stage controller."""
    stage1 = getattr(controller, "stage1", None)
    if stage1 is not None:
        return stage1
    inner = getattr(controller, "_controller", None)
    if inner is not None:
        return getattr(inner, "stage1", None)
    return None


def _detect_stage1_warmup_steps(stage1: object | None) -> int:
    """Infer Stage 1 gate warmup steps from planner attributes when available."""
    if stage1 is None:
        return 0
    direct = getattr(stage1, "warmup_steps", None)
    if isinstance(direct, (int, np.integer)) and not isinstance(direct, bool) and direct >= 0:
        return int(direct)
    gate = getattr(stage1, "_gate", None)
    zones = getattr(gate, "zones", None) if gate is not None else None
    if zones:
        zone_warmup = getattr(zones[0], "warmup_steps", None)
        if (
            isinstance(zone_warmup, (int, np.integer))
            and not isinstance(zone_warmup, bool)
            and zone_warmup >= 0
        ):
            return int(zone_warmup)
    return 0


def _detect_stage1_h_max(stage1: object | None) -> int:
    """Infer Stage 1 maximum forecast horizon ``H_max`` from planner attributes."""
    if stage1 is None:
        return 0
    for attr in ("H_max", "h_max"):
        val = getattr(stage1, attr, None)
        if isinstance(val, (int, np.integer)) and not isinstance(val, bool) and val >= 0:
            return int(val)
    return 0


def _extract_aci_empirical_coverage(stage1: object | None) -> float:
    """Extract mean ACI empirical coverage from ``stage1`` when available, else NaN."""
    if stage1 is None:
        return float(np.nan)
    for attr in ("aci_empirical_coverage", "empirical_coverage"):
        val = getattr(stage1, attr, None)
        if callable(val):
            val = val()
        if val is not None:
            fval = float(val)
            return fval if np.isfinite(fval) else float(np.nan)

    buffers = getattr(stage1, "aci_buffers", None)
    if buffers:
        coverages = [
            float(buf.empirical_coverage)
            for buf in buffers
            if hasattr(buf, "empirical_coverage")
        ]
        finite = [c for c in coverages if np.isfinite(c)]
        if finite:
            return float(np.mean(finite))
    return float(np.nan)


@lru_cache(maxsize=1)
def _git_commit_short() -> str:
    """Return the current repository's short git commit hash, or ``'unknown'``."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=3,
        )
        commit = proc.stdout.strip()
        return commit if commit else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


@dataclass(frozen=True)
class EpisodeResult:
    """Per-step trajectory table and episode-level summary metrics."""

    steps_df: pd.DataFrame
    summary: dict[str, Any]
    stage1_history: tuple[Stage1Output, ...] = ()


def run_episode(
    env: FleetEnv,
    controller: BaseAllocator,
    seed: int,
    shock_step: int | None = None,
    shock_zones: list[int] | None = None,
) -> EpisodeResult:
    """Run one complete closed-loop episode and return step metrics and summary stats."""
    env.reset(seed=seed)
    controller.reset()

    records: list[dict[str, Any]] = []
    stage1_history: list[Stage1Output] = []

    while env.agents:
        obs = env.observation
        obs.validate_invariants()

        t_start = time.perf_counter()
        action = controller.act(obs)
        wall_ms = (time.perf_counter() - t_start) * 1000.0
        action.validate_against(obs)

        stage1_out = getattr(controller, "last_stage1_output", None)
        if isinstance(stage1_out, Stage1Output):
            stage1_history.append(stage1_out)
            mean_trusted_horizon = (
                float(np.mean(stage1_out.trusted_horizons))
                if stage1_out.trusted_horizons.size > 0
                else 0.0
            )
        else:
            mean_trusted_horizon = 0.0

        decision_latency_ms = (
            float(controller.last_decision_latency_ms)
            if isinstance(controller, HorizonMCFController)
            else wall_ms
        )

        next_state, raw_metrics = env.step_dispatch(action)
        next_state.validate_invariants()

        records.append(
            {
                "step": raw_metrics.step,
                "requests_arrived": raw_metrics.requests_arrived,
                "requests_served": raw_metrics.requests_served,
                "fulfilment_rate": raw_metrics.fulfilment_rate,
                "total_queue": raw_metrics.total_queue,
                "jains_index": raw_metrics.jains_index,
                "mean_trusted_horizon": mean_trusted_horizon,
                "decision_latency_ms": decision_latency_ms,
            }
        )

    steps_df = pd.DataFrame(records, columns=_STEP_COLUMNS)

    total_arrived = float(steps_df["requests_arrived"].sum()) if len(steps_df) else 0.0
    total_served = float(steps_df["requests_served"].sum()) if len(steps_df) else 0.0
    overall_fulfilment = total_served / total_arrived if total_arrived > 0.0 else 1.0

    fulfilment_series = steps_df["fulfilment_rate"].to_numpy(dtype=np.float64)
    queue_series = steps_df["total_queue"].to_numpy(dtype=np.float64)
    latency_series = steps_df["decision_latency_ms"].to_numpy(dtype=np.float64)

    recovery_steps, rec_flag = compute_recovery_steps(fulfilment_series, shock_step=shock_step)
    recovered: bool | float = rec_flag if shock_step is not None else float(np.nan)

    stage1 = _extract_stage1_planner(controller)
    is_forced_horizon = (
        stage1 is not None and getattr(stage1, "forced_horizon", None) is not None
    )
    if is_forced_horizon:
        gate_diag = _empty_gate_diagnostics()
    else:
        warmup_steps = _detect_stage1_warmup_steps(stage1)
        h_max = _detect_stage1_h_max(stage1)
        effective_warmup = warmup_steps + h_max
        gate_diag = compute_gate_diagnostics(
            stage1_history,
            shock_step=shock_step,
            shock_zones=shock_zones,
            warmup_steps=effective_warmup,
        )

    aci_coverage = _extract_aci_empirical_coverage(stage1)

    summary: dict[str, Any] = {
        "overall_fulfilment": float(overall_fulfilment),
        "recovered": recovered,
        "recovery_steps": recovery_steps,
        "jains_index": float(steps_df["jains_index"].mean()) if len(steps_df) else 1.0,
        "false_alarm_rate": gate_diag["false_alarm_rate"],
        "false_alarm_rate_max_zone": gate_diag["false_alarm_rate_max_zone"],
        "any_false_alarm_episode": gate_diag["any_false_alarm_episode"],
        "detection_delay": gate_diag["detection_delay"],
        "detection_delay_first_zone": gate_diag["detection_delay_first_zone"],
        "shocked_zones_detected_frac": gate_diag["shocked_zones_detected_frac"],
        "aci_empirical_coverage": aci_coverage,
        "queue_drift_slope": compute_queue_drift_slope(queue_series),
        "p50_latency_ms": (
            float(np.percentile(latency_series, 50)) if latency_series.size else 0.0
        ),
        "p95_latency_ms": (
            float(np.percentile(latency_series, 95)) if latency_series.size else 0.0
        ),
        "git_commit": _git_commit_short(),
    }

    return EpisodeResult(
        steps_df=steps_df,
        summary=summary,
        stage1_history=tuple(stage1_history),
    )

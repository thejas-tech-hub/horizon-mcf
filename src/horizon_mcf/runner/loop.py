"""End-to-end closed-loop runner, controller wrapper, and evaluation metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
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
    StepMetrics,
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
) -> float:
    """Compute steps after ``shock_step`` to recover within ``tol`` of pre-shock mean.

    Pre-shock baseline is the mean of ``step_fulfilment[max(0, shock_step - window):shock_step]``.
    Recovery occurs at the first step ``t >= shock_step`` such that ``step_fulfilment``
    stays ``>= baseline - tol`` for at least 3 consecutive steps (``t, t+1, t+2``),
    returning ``float(t - shock_step)``.

    Returns ``np.nan`` if ``shock_step is None`` (or lacks valid pre-/post-shock data),
    and ``float(len(step_fulfilment) - shock_step)`` if the episode never recovers.
    """
    if shock_step is None:
        return float(np.nan)

    vals = np.asarray(step_fulfilment, dtype=np.float64).ravel()
    total_steps = vals.size
    if shock_step <= 0 or shock_step >= total_steps:
        return float(np.nan)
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
                return float(recovery_start - shock_step)
        else:
            streak = 0

    return float(total_steps - shock_step)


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


def compute_gate_diagnostics(
    snapshots_history: list[Stage1Output],
    shock_step: int | None,
    shock_zones: list[int] | None,
) -> dict[str, float]:
    """Compute Stage 1 trust-gate false-alarm rate and shock detection delay.

    - ``false_alarm_rate``: fraction of pre-shock zone-steps (or all zone-steps if
      ``shock_step is None``) where ``trusted_horizon < H_max``.
    - ``detection_delay``: steps from ``shock_step`` until at least one zone in
      ``shock_zones`` drops ``trusted_horizon < H_max``, or ``np.nan`` when no shock
      is configured or no shocked zone ever triggers.
    """
    if not snapshots_history:
        return {"false_alarm_rate": float(np.nan), "detection_delay": float(np.nan)}

    total_steps = len(snapshots_history)
    pre_end = total_steps if shock_step is None else max(0, min(shock_step, total_steps))

    pre_alarms = 0
    pre_zone_steps = 0
    for stage1_out in snapshots_history[:pre_end]:
        for snap in stage1_out.zone_snapshots:
            h_max = snap.forecasts.shape[0]
            pre_zone_steps += 1
            if snap.trusted_horizon < h_max:
                pre_alarms += 1

    false_alarm_rate = (
        float(pre_alarms / pre_zone_steps) if pre_zone_steps > 0 else float(np.nan)
    )

    detection_delay = float(np.nan)
    if (
        shock_step is not None
        and shock_zones
        and 0 <= shock_step < total_steps
    ):
        target_zones = set(shock_zones)
        for step_idx in range(shock_step, total_steps):
            stage1_out = snapshots_history[step_idx]
            triggered = any(
                snap.trusted_horizon < snap.forecasts.shape[0]
                for snap in stage1_out.zone_snapshots
                if snap.zone_id in target_zones
            )
            if triggered:
                detection_delay = float(step_idx - shock_step)
                break

    return {
        "false_alarm_rate": false_alarm_rate,
        "detection_delay": detection_delay,
    }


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

        step_metrics = StepMetrics(
            step=raw_metrics.step,
            requests_arrived=raw_metrics.requests_arrived,
            requests_served=raw_metrics.requests_served,
            fulfilment_rate=raw_metrics.fulfilment_rate,
            total_queue=raw_metrics.total_queue,
            jains_index=raw_metrics.jains_index,
            mean_trusted_horizon=mean_trusted_horizon,
            decision_latency_ms=decision_latency_ms,
        )
        records.append(asdict(step_metrics))

    steps_df = pd.DataFrame(records, columns=_STEP_COLUMNS)

    total_arrived = float(steps_df["requests_arrived"].sum()) if len(steps_df) else 0.0
    total_served = float(steps_df["requests_served"].sum()) if len(steps_df) else 0.0
    overall_fulfilment = total_served / total_arrived if total_arrived > 0.0 else 1.0

    fulfilment_series = steps_df["fulfilment_rate"].to_numpy(dtype=np.float64)
    queue_series = steps_df["total_queue"].to_numpy(dtype=np.float64)
    latency_series = steps_df["decision_latency_ms"].to_numpy(dtype=np.float64)

    gate_diag = compute_gate_diagnostics(
        stage1_history, shock_step=shock_step, shock_zones=shock_zones
    )

    summary: dict[str, Any] = {
        "overall_fulfilment": float(overall_fulfilment),
        "recovery_steps": compute_recovery_steps(fulfilment_series, shock_step=shock_step),
        "jains_index": float(steps_df["jains_index"].mean()) if len(steps_df) else 1.0,
        "false_alarm_rate": gate_diag["false_alarm_rate"],
        "detection_delay": gate_diag["detection_delay"],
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

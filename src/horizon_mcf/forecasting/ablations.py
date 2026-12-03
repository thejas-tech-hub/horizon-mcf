"""Stage 1 ablation planners: ungated fast-adapting RLS and CUSUM-reset gate."""

from __future__ import annotations

from collections import deque

import numpy as np

from horizon_mcf.contracts import FleetObservation, Stage1Output, ZoneGateSnapshot
from horizon_mcf.forecasting.rls import MultiZoneRLSForecaster

__all__ = [
    "compute_horizon_targets",
    "FastAdaptingRLSPlanner",
    "CUSUMResetPlanner",
]


def _normalized_forecast_errors(
    actual: float, matured_forecasts: np.ndarray
) -> np.ndarray:
    """Compute per-lead Poisson-scaled absolute errors ``|d - f| / sqrt(max(f, 1))``."""
    fc = np.asarray(matured_forecasts, dtype=np.float64)
    errors = np.full(fc.shape, np.nan, dtype=np.float64)
    scored = np.isfinite(fc)
    errors[scored] = np.abs(actual - fc[scored]) / np.sqrt(np.maximum(fc[scored], 1.0))
    return errors


def compute_horizon_targets(
    obs: FleetObservation,
    forecasts: np.ndarray,
    effective_horizons: np.ndarray,
    buffers: np.ndarray | None = None,
    H_max: int = 5,
    discount_gamma: float = 0.95,
) -> np.ndarray:
    """Compute continuous vehicle targets per zone from gated multi-lead forecasts.

    For each zone ``i`` and lead ``h in 1..H_max``:
    - uses ``forecasts[i, h - 1]`` when ``h <= effective_horizons[i]``
    - falls back to ``obs.observed_demand[i]`` when ``h > effective_horizons[i]``

    Discounted horizon demand is ``sum_{h=1}^{H_max} discount_gamma**(h-1) * d_hat[i, h]``,
    yielding:
        ``max(0.0, (queue_i + discounted_demand_i + buffer_i) / (c * H_max)
                   - obs.arriving_within(H_max)_i)``.
    """
    if not isinstance(H_max, (int, np.integer)) or isinstance(H_max, bool) or H_max < 1:
        raise ValueError(f"H_max must be an integer >= 1, got {H_max!r}")
    if not np.isfinite(discount_gamma) or not (0.0 < discount_gamma <= 1.0):
        raise ValueError(f"discount_gamma must be in (0, 1], got {discount_gamma!r}")

    n = int(obs.num_zones)
    h_max = int(H_max)

    fc = np.asarray(forecasts, dtype=np.float64)
    if fc.shape != (n, h_max):
        raise ValueError(f"forecasts must have shape ({n}, {h_max}), got {fc.shape}")
    if not np.all(np.isfinite(fc)):
        raise ValueError("forecasts must contain finite values")

    eff_h = np.asarray(effective_horizons, dtype=np.int64)
    if eff_h.shape != (n,):
        raise ValueError(f"effective_horizons must have shape ({n},), got {eff_h.shape}")
    if np.any((eff_h < 0) | (eff_h > h_max)):
        raise ValueError(f"effective_horizons must be within [0, {h_max}]")

    if buffers is None:
        buf = np.zeros(n, dtype=np.float64)
    else:
        buf = np.asarray(buffers, dtype=np.float64)
        if buf.shape != (n,) or not np.all(np.isfinite(buf)):
            raise ValueError(f"buffers must be finite with shape ({n},)")

    leads = np.arange(1, h_max + 1, dtype=np.int64)[None, :]
    use_forecast = leads <= eff_h[:, None]
    observed_fallback = np.broadcast_to(obs.observed_demand[:, None], (n, h_max))
    blended_demand = np.where(use_forecast, fc, observed_fallback)

    weights = float(discount_gamma) ** np.arange(h_max, dtype=np.float64)
    discounted_demand = blended_demand @ weights

    arriving = obs.arriving_within(h_max).astype(np.float64)
    denom = float(obs.capacity_c) * float(h_max)
    targets = np.maximum(0.0, (obs.queues + discounted_demand + buf) / denom - arriving)
    return targets.astype(np.float64)


class FastAdaptingRLSPlanner:
    """Ablation Stage 1 planner: fast-forgetting RLS without trust gating.

    Uses ``MultiZoneRLSForecaster`` with a fast forgetting factor (default ``0.90``
    vs. ``0.995`` in HORIZON-MCF) and always exposes ``trusted_horizon = H_max``
    with all leads trusted.
    """

    def __init__(
        self,
        num_zones: int | None = None,
        *,
        forgetting_factor: float = 0.90,
        H_max: int = 5,
        discount_gamma: float = 0.95,
        init_cov: float = 0.1,
        min_diag: float = 1e-6,
        max_trace: float = 1e4,
        ema_fast_alpha: float = 0.3,
        ema_slow_alpha: float = 0.05,
    ) -> None:
        if num_zones is not None and (
            not isinstance(num_zones, (int, np.integer))
            or isinstance(num_zones, bool)
            or num_zones < 1
        ):
            raise ValueError(f"num_zones must be an integer >= 1, got {num_zones!r}")
        if not isinstance(H_max, (int, np.integer)) or isinstance(H_max, bool) or H_max < 1:
            raise ValueError(f"H_max must be an integer >= 1, got {H_max!r}")
        if not np.isfinite(forgetting_factor) or not (0.0 < forgetting_factor <= 1.0):
            raise ValueError(
                f"forgetting_factor must be in (0, 1], got {forgetting_factor!r}"
            )
        if not np.isfinite(discount_gamma) or not (0.0 < discount_gamma <= 1.0):
            raise ValueError(f"discount_gamma must be in (0, 1], got {discount_gamma!r}")

        self._configured_num_zones: int | None = int(num_zones) if num_zones is not None else None
        self.forgetting_factor = float(forgetting_factor)
        self.H_max = int(H_max)
        self.discount_gamma = float(discount_gamma)
        self._rls_kwargs: dict[str, float] = {
            "h_max": self.H_max,
            "lam": self.forgetting_factor,
            "init_cov": float(init_cov),
            "min_diag": float(min_diag),
            "max_trace": float(max_trace),
            "ema_fast_alpha": float(ema_fast_alpha),
            "ema_slow_alpha": float(ema_slow_alpha),
        }
        self._rls: MultiZoneRLSForecaster | None = (
            MultiZoneRLSForecaster(self._configured_num_zones, **self._rls_kwargs)
            if self._configured_num_zones is not None
            else None
        )

    @property
    def rls(self) -> MultiZoneRLSForecaster | None:
        """Underlying multi-zone RLS forecaster (lazily created on first ``plan`` if unconfigured)."""
        return self._rls

    def _ensure_initialized(self, num_zones: int) -> MultiZoneRLSForecaster:
        if self._rls is None:
            self._rls = MultiZoneRLSForecaster(num_zones, **self._rls_kwargs)
        elif len(self._rls.zones) != num_zones:
            if self._configured_num_zones is not None:
                raise ValueError(
                    f"Planner configured for {self._configured_num_zones} zones, "
                    f"got observation with {num_zones} zones"
                )
            self._rls = MultiZoneRLSForecaster(num_zones, **self._rls_kwargs)
        return self._rls

    def reset(self) -> None:
        """Reset per-zone RLS forecaster state for a new episode."""
        if self._configured_num_zones is None:
            self._rls = None
        elif self._rls is not None:
            self._rls.reset()

    def plan(self, obs: FleetObservation) -> Stage1Output:
        """Update fast-forgetting RLS models and emit ungated continuous zone targets."""
        n = int(obs.num_zones)
        rls = self._ensure_initialized(n)
        rls_steps = rls.update(obs.observed_demand)

        forecasts = np.stack([step.forecasts for step in rls_steps], axis=0)
        effective_horizons = np.full(n, self.H_max, dtype=np.int64)
        continuous_targets = compute_horizon_targets(
            obs,
            forecasts,
            effective_horizons,
            buffers=None,
            H_max=self.H_max,
            discount_gamma=self.discount_gamma,
        )

        all_trusted = np.ones(self.H_max, dtype=np.bool_)
        inf_thresholds = np.full(self.H_max, np.inf, dtype=np.float64)
        snapshots: list[ZoneGateSnapshot] = []
        for zone_id, step in enumerate(rls_steps):
            errors = _normalized_forecast_errors(
                float(obs.observed_demand[zone_id]), step.matured_forecasts
            )
            snapshots.append(
                ZoneGateSnapshot(
                    zone_id=zone_id,
                    forecasts=step.forecasts,
                    trusted_leads=all_trusted,
                    trusted_horizon=self.H_max,
                    window_frozen=False,
                    steps_frozen=0,
                    normalized_errors=errors,
                    thresholds=inf_thresholds,
                    aci_buffer=0.0,
                    continuous_target=float(continuous_targets[zone_id]),
                )
            )

        return Stage1Output(
            zone_snapshots=tuple(snapshots),
            continuous_targets=continuous_targets,
            trusted_horizons=effective_horizons,
        )


class CUSUMResetPlanner:
    """Ablation Stage 1 planner: slow RLS with two-sided Page's CUSUM reset gate.

    Tracks a two-sided CUSUM statistic per zone on standardized 1-step-ahead
    Poisson-normalized errors ``r_t = (actual - forecast_1) / sqrt(max(forecast_1, 1.0))``,
    standardized against a rolling baseline mean and standard deviation (frozen
    while in cooldown). When ``max(S_pos, S_neg) > cusum_threshold``, the zone's
    RLS forecaster is reset, its CUSUM statistics are zeroed, and
    ``trusted_horizon`` is held at ``0`` for ``cooldown_steps`` steps before
    restoring ``H_max``.
    """

    def __init__(
        self,
        num_zones: int | None = None,
        *,
        forgetting_factor: float = 0.995,
        H_max: int = 5,
        discount_gamma: float = 0.95,
        k_slack: float = 0.5,
        cusum_threshold: float = 5.0,
        cooldown_steps: int = 5,
        baseline_window: int = 200,
        warmup_steps: int = 20,
        min_baseline_std: float = 1.0,
        init_cov: float = 0.1,
        min_diag: float = 1e-6,
        max_trace: float = 1e4,
        ema_fast_alpha: float = 0.3,
        ema_slow_alpha: float = 0.05,
    ) -> None:
        if num_zones is not None and (
            not isinstance(num_zones, (int, np.integer))
            or isinstance(num_zones, bool)
            or num_zones < 1
        ):
            raise ValueError(f"num_zones must be an integer >= 1, got {num_zones!r}")
        if not isinstance(H_max, (int, np.integer)) or isinstance(H_max, bool) or H_max < 1:
            raise ValueError(f"H_max must be an integer >= 1, got {H_max!r}")
        if not np.isfinite(forgetting_factor) or not (0.0 < forgetting_factor <= 1.0):
            raise ValueError(
                f"forgetting_factor must be in (0, 1], got {forgetting_factor!r}"
            )
        if not np.isfinite(discount_gamma) or not (0.0 < discount_gamma <= 1.0):
            raise ValueError(f"discount_gamma must be in (0, 1], got {discount_gamma!r}")
        if not np.isfinite(k_slack) or k_slack < 0.0:
            raise ValueError(f"k_slack must be finite and >= 0, got {k_slack!r}")
        if not np.isfinite(cusum_threshold) or cusum_threshold <= 0.0:
            raise ValueError(f"cusum_threshold must be finite and > 0, got {cusum_threshold!r}")
        if (
            not isinstance(cooldown_steps, (int, np.integer))
            or isinstance(cooldown_steps, bool)
            or cooldown_steps < 1
        ):
            raise ValueError(f"cooldown_steps must be an integer >= 1, got {cooldown_steps!r}")
        if baseline_window < 2:
            raise ValueError(f"baseline_window must be >= 2, got {baseline_window!r}")
        if warmup_steps < 1:
            raise ValueError(f"warmup_steps must be >= 1, got {warmup_steps!r}")
        if not np.isfinite(min_baseline_std) or min_baseline_std <= 0.0:
            raise ValueError(
                f"min_baseline_std must be finite and > 0, got {min_baseline_std!r}"
            )

        self._configured_num_zones: int | None = int(num_zones) if num_zones is not None else None
        self.forgetting_factor = float(forgetting_factor)
        self.H_max = int(H_max)
        self.discount_gamma = float(discount_gamma)
        self.k_slack = float(k_slack)
        self.cusum_threshold = float(cusum_threshold)
        self.cooldown_steps = int(cooldown_steps)
        self.baseline_window = int(baseline_window)
        self.warmup_steps = int(warmup_steps)
        self.min_baseline_std = float(min_baseline_std)
        self._rls_kwargs: dict[str, float] = {
            "h_max": self.H_max,
            "lam": self.forgetting_factor,
            "init_cov": float(init_cov),
            "min_diag": float(min_diag),
            "max_trace": float(max_trace),
            "ema_fast_alpha": float(ema_fast_alpha),
            "ema_slow_alpha": float(ema_slow_alpha),
        }

        self._rls: MultiZoneRLSForecaster | None = None
        self._s_pos: np.ndarray = np.zeros(0, dtype=np.float64)
        self._s_neg: np.ndarray = np.zeros(0, dtype=np.float64)
        self._cooldown_remaining: np.ndarray = np.zeros(0, dtype=np.int64)
        self._baseline_windows: list[deque[float]] = []

        if self._configured_num_zones is not None:
            self._init_state(self._configured_num_zones)

    @property
    def rls(self) -> MultiZoneRLSForecaster | None:
        """Underlying multi-zone RLS forecaster."""
        return self._rls

    def _init_state(self, num_zones: int) -> None:
        self._rls = MultiZoneRLSForecaster(num_zones, **self._rls_kwargs)
        self._s_pos = np.zeros(num_zones, dtype=np.float64)
        self._s_neg = np.zeros(num_zones, dtype=np.float64)
        self._cooldown_remaining = np.zeros(num_zones, dtype=np.int64)
        self._baseline_windows = [
            deque(maxlen=self.baseline_window) for _ in range(num_zones)
        ]

    def _ensure_initialized(self, num_zones: int) -> MultiZoneRLSForecaster:
        if self._rls is None:
            self._init_state(num_zones)
        elif len(self._rls.zones) != num_zones:
            if self._configured_num_zones is not None:
                raise ValueError(
                    f"Planner configured for {self._configured_num_zones} zones, "
                    f"got observation with {num_zones} zones"
                )
            self._init_state(num_zones)
        assert self._rls is not None
        return self._rls

    def reset_zone(self, zone_id: int) -> None:
        """Reset a single zone's RLS forecasters and zero its CUSUM accumulators."""
        if self._rls is None:
            return
        self._rls.zones[zone_id].reset()
        self._s_pos[zone_id] = 0.0
        self._s_neg[zone_id] = 0.0

    def reset(self) -> None:
        """Reset all per-zone RLS forecasters, CUSUM states, and baseline windows."""
        if self._configured_num_zones is None:
            self._rls = None
            self._s_pos = np.zeros(0, dtype=np.float64)
            self._s_neg = np.zeros(0, dtype=np.float64)
            self._cooldown_remaining = np.zeros(0, dtype=np.int64)
            self._baseline_windows = []
        else:
            self._init_state(self._configured_num_zones)

    def plan(self, obs: FleetObservation) -> Stage1Output:
        """Update RLS + CUSUM detectors, reset tripped zones, and compute targets."""
        n = int(obs.num_zones)
        rls = self._ensure_initialized(n)

        forecasts = np.empty((n, self.H_max), dtype=np.float64)
        effective_horizons = np.empty(n, dtype=np.int64)
        per_zone_errors: list[np.ndarray] = []
        per_zone_frozen: list[bool] = []
        per_zone_steps_frozen: list[int] = []

        for z in range(n):
            actual = float(obs.observed_demand[z])
            rls_step = rls.zones[z].update(actual)
            errors = _normalized_forecast_errors(actual, rls_step.matured_forecasts)
            forecast_1 = float(rls_step.matured_forecasts[0])

            if self._cooldown_remaining[z] > 0:
                # Hold trusted_horizon = 0 and freeze baseline/CUSUM while fresh RLS warms up.
                steps_left = int(self._cooldown_remaining[z])
                self._cooldown_remaining[z] -= 1
                in_cooldown = True
                zone_horizon = 0
                zone_forecasts = rls_step.forecasts
            else:
                triggered = False
                if np.isfinite(forecast_1):
                    raw_z = (actual - forecast_1) / float(np.sqrt(max(forecast_1, 1.0)))
                    win = self._baseline_windows[z]

                    if len(win) >= self.warmup_steps:
                        arr = np.fromiter(win, dtype=np.float64, count=len(win))
                        mu = float(np.mean(arr))
                        sigma = max(float(np.std(arr, ddof=1)), self.min_baseline_std)
                        z_std = (raw_z - mu) / sigma

                        self._s_pos[z] = max(0.0, self._s_pos[z] + z_std - self.k_slack)
                        self._s_neg[z] = max(0.0, self._s_neg[z] - z_std - self.k_slack)

                        if max(self._s_pos[z], self._s_neg[z]) > self.cusum_threshold:
                            triggered = True

                    if not triggered:
                        win.append(raw_z)

                if triggered:
                    # Reset zone's RLS weights/covariance and seed fresh model with current actual.
                    self.reset_zone(z)
                    fresh_step = rls.zones[z].update(actual)
                    zone_forecasts = fresh_step.forecasts
                    in_cooldown = True
                    steps_left = self.cooldown_steps
                    self._cooldown_remaining[z] = self.cooldown_steps - 1
                    zone_horizon = 0
                else:
                    zone_forecasts = rls_step.forecasts
                    in_cooldown = False
                    steps_left = 0
                    zone_horizon = self.H_max

            forecasts[z] = zone_forecasts
            effective_horizons[z] = zone_horizon
            per_zone_errors.append(errors)
            per_zone_frozen.append(in_cooldown)
            per_zone_steps_frozen.append(steps_left)

        continuous_targets = compute_horizon_targets(
            obs,
            forecasts,
            effective_horizons,
            buffers=None,
            H_max=self.H_max,
            discount_gamma=self.discount_gamma,
        )

        thresholds = np.full(self.H_max, self.cusum_threshold, dtype=np.float64)
        all_true = np.ones(self.H_max, dtype=np.bool_)
        all_false = np.zeros(self.H_max, dtype=np.bool_)

        snapshots: list[ZoneGateSnapshot] = []
        for z in range(n):
            in_cooldown = per_zone_frozen[z]
            snapshots.append(
                ZoneGateSnapshot(
                    zone_id=z,
                    forecasts=forecasts[z],
                    trusted_leads=all_false if in_cooldown else all_true,
                    trusted_horizon=int(effective_horizons[z]),
                    window_frozen=in_cooldown,
                    steps_frozen=per_zone_steps_frozen[z],
                    normalized_errors=per_zone_errors[z],
                    thresholds=thresholds,
                    aci_buffer=0.0,
                    continuous_target=float(continuous_targets[z]),
                )
            )

        return Stage1Output(
            zone_snapshots=tuple(snapshots),
            continuous_targets=continuous_targets,
            trusted_horizons=effective_horizons,
        )

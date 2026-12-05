"""Stage 1C: ACI newsvendor buffer and the full ``HorizonStage1Planner``.

ACI newsvendor buffer
---------------------
For zone ``i`` with effective transit lead time ``tau_i`` (steps), vehicles
dispatched now only help ``tau_i`` steps later, so the relevant risk is the error
of *cumulative* demand over a ``tau_i``-step window. At step ``s`` the planner
predicts ``pred_cum(s)`` for the window ``[s, s + tau_i)`` and records the buffer
``b_s`` it used. When step ``t = s + tau_i`` arrives the actual cumulative
demand over ``[t - tau_i, t)`` is known (all of it was observed before ``t``), so

* ``res_t = actual_cum - pred_cum`` (signed) enters a rolling window (``maxlen=200``);
* ``err_t = float(res_t > b_s)`` (1 = the buffer under-covered);
* ``alpha_{t+1} = clip(alpha_t + step_size * (alpha_target - err_t), 0, 1)``
  (Gibbs & Candes, 2021, "Adaptive Conformal Inference Under Distribution Shift").

The buffer is ``max(0, quantile(residuals, 1 - alpha_t))``. Until the first
prediction matures (fewer than ``tau_i`` steps elapsed) there are no residuals and
the buffer is ``0.0``.

Planner
-------
Per step: RLS forecasts -> trust gate -> effective horizon ``H_eff`` -> service
window sequence (forecasts up to ``H_eff``, latest observation beyond) -> ACI
buffer -> :func:`compute_horizon_targets`. ``forced_horizon`` replaces the gate's
``H_i`` with a constant (fixed ``H = 0..H_max`` ablations) and changes nothing else.
When forced, ``trusted_horizon`` / ``trusted_horizons`` report the horizon actually
used; ``trusted_leads`` still shows the gate's verdict.

Target formula (all terms in requests/step, then vehicles)
----------------------------------------------------------
With ``w_h = gamma**h`` for ``h = 0..H_max-1`` and blended sequence ``seq_i``::

    rate_i   = (queue_i + buffer_i) / H_max + (w . seq_i) / sum(w)
    target_i = max(0, rate_i / c - eta_weighted_arrivals_i)

Normalizing by ``sum(w)`` (not ``H_max``) makes stationary demand ``mu`` with no
queue, buffer or arrivals give exactly ``mu / c`` (``H_max`` would understate it by
``1 - sum(w)/H_max``, 9.51% at ``gamma = 0.95, H_max = 5``). A batch with ETA ``j``
counts ``(H_max - j + 1) / H_max`` vehicles: the share of the window it serves.

Cold start: the gate starts with every lead untrusted (``H = 0``); see
:mod:`horizon_mcf.forecasting.trust_gate`. ``warmup_steps`` is exposed so callers
can mask the first ``warmup_steps + H_max`` steps as warm-up.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from horizon_mcf.contracts import (
    FleetObservation,
    Stage1Output,
    ZoneGateSnapshot,
)
from horizon_mcf.forecasting.rls import MultiZoneRLSForecaster
from horizon_mcf.forecasting.trust_gate import MultiZoneTrustGate, _SortedRollingWindow

__all__ = [
    "ACINewsvendorBuffer",
    "HorizonStage1Planner",
    "compute_eta_weighted_arrivals",
    "compute_horizon_targets",
]


class ACINewsvendorBuffer:
    """Adaptive-conformal newsvendor safety buffer for one zone."""

    def __init__(
        self,
        tau: int,
        alpha_target: float = 0.10,
        step_size: float = 0.02,
        window: int = 200,
    ) -> None:
        if not isinstance(tau, int) or isinstance(tau, bool) or tau < 1:
            raise ValueError(f"tau must be an integer >= 1, got {tau!r}")
        if not 0.0 < alpha_target < 1.0:
            raise ValueError(f"alpha_target must be in (0, 1), got {alpha_target!r}")
        if step_size < 0.0 or not np.isfinite(step_size):
            raise ValueError(f"step_size must be finite and >= 0, got {step_size!r}")
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window!r}")
        self.tau = tau
        self.alpha_target = float(alpha_target)
        self.step_size = float(step_size)
        self.window = window
        self.reset()

    def reset(self) -> None:
        """Clear residuals, pending predictions and coverage statistics."""
        self.alpha = self.alpha_target
        self.residuals: _SortedRollingWindow = _SortedRollingWindow(self.window)
        self._demand: deque[float] = deque(maxlen=self.tau)  # last tau observed demands
        # (due step count, predicted cumulative demand, buffer used when predicting)
        self._pending: deque[tuple[int, float, float]] = deque()
        self._count = 0
        self._n_err = 0
        self._n_scored = 0
        self.buffer = 0.0

    @property
    def empirical_coverage(self) -> float:
        """``1 - mean(err)`` over all matured predictions; NaN before the first one."""
        if self._n_scored == 0:
            return float("nan")
        return 1.0 - self._n_err / self._n_scored

    def update(self, observed: float, predicted_cum: float) -> float:
        """Advance one step and return the non-negative buffer for the new prediction.

        ``observed`` is this step's demand ``d_t``. ``predicted_cum`` is the cumulative
        demand predicted *now* for ``[t, t + tau)`` (it may include ``d_t`` itself).
        """
        # 1) Resolve the prediction made tau steps ago; _demand holds d_{t-tau..t-1}.
        while self._pending and self._pending[0][0] <= self._count:
            _, pred_cum, buf_used = self._pending.popleft()
            res = float(sum(self._demand)) - pred_cum
            err = float(res > buf_used)
            self.alpha = float(np.clip(self.alpha + self.step_size * (self.alpha_target - err), 0.0, 1.0))
            self.residuals.append(res)
            self._n_err += int(err)
            self._n_scored += 1

        # 2) Buffer for the new prediction (0.0 during warm-up).
        if self.residuals:
            self.buffer = max(0.0, self.residuals.quantile(1.0 - self.alpha))
        else:
            self.buffer = 0.0

        # 3) Store new prediction and the demand just observed.
        self._pending.append((self._count + self.tau, float(predicted_cum), self.buffer))
        self._demand.append(float(observed))
        self._count += 1
        return self.buffer


def compute_eta_weighted_arrivals(obs: FleetObservation, horizon: int) -> np.ndarray:
    """Shape ``(N,)`` vehicle-equivalents arriving within ``horizon`` steps.

    A batch with ``1 <= eta <= horizon`` counts ``count * (horizon - eta + 1) / horizon``
    toward its destination (ETA 1 -> 1.0, ETA ``horizon`` -> ``1/horizon``); later
    batches count 0.
    """
    if not isinstance(horizon, (int, np.integer)) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError(f"horizon must be an integer >= 1, got {horizon!r}")
    arrivals = np.zeros(int(obs.num_zones), dtype=np.float64)
    for batch in obs.in_transit:
        if 1 <= batch.eta <= horizon:
            arrivals[batch.dest] += batch.count * (horizon - batch.eta + 1) / horizon
    return arrivals


def _blend_sequences(obs: FleetObservation, forecasts: np.ndarray, effective_horizons: np.ndarray) -> np.ndarray:
    """Per-zone service sequence: forecast for leads ``<= H_eff``, latest observation beyond."""
    h_max = forecasts.shape[1]
    leads = np.arange(1, h_max + 1, dtype=np.int64)[None, :]
    observed = np.broadcast_to(np.asarray(obs.observed_demand, dtype=np.float64)[:, None], forecasts.shape)
    return np.where(leads <= effective_horizons[:, None], forecasts, observed)


def compute_horizon_targets(
    obs: FleetObservation,
    forecasts: np.ndarray,
    effective_horizons: np.ndarray,
    buffers: np.ndarray | None = None,
    H_max: int = 5,
    discount_gamma: float = 0.95,
) -> np.ndarray:
    """Continuous per-zone vehicle targets from gated multi-lead forecasts.

    Lead ``h in 1..H_max`` uses ``forecasts[i, h - 1]`` when ``h <= effective_horizons[i]``
    and ``obs.observed_demand[i]`` otherwise. With ``w = gamma**[0..H_max-1]``::

        target_i = max(0, (queue_i / H_max + (w . seq_i) / sum(w) + buffer_i / H_max) / c
                          - compute_eta_weighted_arrivals(obs, H_max)_i)

    Under stationary demand ``mu`` with no queue, buffer or arrivals this is ``mu / c``.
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

    weights = np.array([discount_gamma**h for h in range(h_max)], dtype=np.float64)
    discounted_rate = (_blend_sequences(obs, fc, eff_h) @ weights) / weights.sum()
    queue_rate = np.asarray(obs.queues, dtype=np.float64) / h_max
    arriving_eq = compute_eta_weighted_arrivals(obs, h_max)
    targets = np.maximum(
        0.0, (queue_rate + discounted_rate + buf / h_max) / float(obs.capacity_c) - arriving_eq
    )
    return targets.astype(np.float64)


def _effective_tau(transit_matrix: np.ndarray, zone: int, h_max: int) -> int:
    """Rounded mean positive travel time into ``zone``, clamped to ``[1, h_max]``."""
    col = transit_matrix[:, zone]
    pos = col[col > 0]
    tau = int(np.round(pos.mean())) if pos.size else 1
    return int(np.clip(tau, 1, h_max))


def _build_aci(
    obs: FleetObservation, H_max: int, alpha_target: float = 0.10, step_size: float = 0.02
) -> list[ACINewsvendorBuffer]:
    """One ACI buffer per zone with ``tau`` from the transit matrix."""
    return [
        ACINewsvendorBuffer(
            _effective_tau(obs.transit_matrix, i, H_max),
            alpha_target=alpha_target,
            step_size=step_size,
        )
        for i in range(int(obs.num_zones))
    ]


def _update_aci(
    aci: list[ACINewsvendorBuffer],
    obs: FleetObservation,
    forecasts: np.ndarray,
    effective_horizons: np.ndarray,
) -> np.ndarray:
    """Advance every zone's ACI buffer one step; return the buffers, shape ``(N,)``."""
    seqs = _blend_sequences(obs, forecasts, np.asarray(effective_horizons, dtype=np.int64))
    buffers = np.empty(len(aci), dtype=np.float64)
    for i, b in enumerate(aci):
        d_now = float(obs.observed_demand[i])
        # Window [t, t+tau): observed d_t, then seq for leads 1..tau-1.
        buffers[i] = b.update(d_now, d_now + float(seqs[i, : b.tau - 1].sum()))
    return buffers


class HorizonStage1Planner:
    """Stage 1 planner: RLS forecasts + trust gate + ACI buffer -> continuous targets."""

    def __init__(
        self,
        H_max: int = 5,
        forgetting_factor: float = 0.995,
        discount_gamma: float = 0.95,
        alpha_target: float = 0.10,
        aci_step_size: float = 0.02,
        forced_horizon: int | None = None,
        warmup_steps: int = 20,
    ) -> None:
        if not isinstance(H_max, int) or isinstance(H_max, bool) or H_max < 1:
            raise ValueError(f"H_max must be an integer >= 1, got {H_max!r}")
        if not 0.0 < discount_gamma <= 1.0:
            raise ValueError(f"discount_gamma must be in (0, 1], got {discount_gamma!r}")
        if forced_horizon is not None and (
            not isinstance(forced_horizon, int)
            or isinstance(forced_horizon, bool)
            or not 0 <= forced_horizon <= H_max
        ):
            raise ValueError(f"forced_horizon must be None or an int in [0, {H_max}], got {forced_horizon!r}")
        self.H_max = H_max
        self.forgetting_factor = forgetting_factor
        self.discount_gamma = float(discount_gamma)
        self.alpha_target = alpha_target
        self.aci_step_size = aci_step_size
        self.forced_horizon = forced_horizon
        # Per-lead gate warm-up; full horizon is reachable from step warmup_steps + H_max.
        self.warmup_steps = int(warmup_steps)
        self._forecaster: MultiZoneRLSForecaster | None = None
        self._gate: MultiZoneTrustGate | None = None
        self._aci: list[ACINewsvendorBuffer] = []

    def reset(self) -> None:
        """Drop all per-zone state; it is rebuilt lazily on the next ``plan``."""
        self._forecaster = None
        self._gate = None
        self._aci = []

    @property
    def aci_buffers(self) -> tuple[ACINewsvendorBuffer, ...]:
        """Per-zone ACI buffers (for reporting ``empirical_coverage``)."""
        return tuple(self._aci)

    def _build(self, obs: FleetObservation) -> None:
        n = int(obs.num_zones)
        self._forecaster = MultiZoneRLSForecaster(n, h_max=self.H_max, lam=self.forgetting_factor)
        self._gate = MultiZoneTrustGate(n, h_max=self.H_max, warmup_steps=self.warmup_steps)
        self._aci = _build_aci(obs, self.H_max, self.alpha_target, self.aci_step_size)

    def plan(self, obs: FleetObservation) -> Stage1Output:
        """Update forecasters, gate and ACI with ``obs``; emit per-zone continuous targets."""
        n = int(obs.num_zones)
        if self._forecaster is None or self._gate is None or len(self._aci) != n:
            self._build(obs)
        assert self._forecaster is not None and self._gate is not None

        steps = self._forecaster.update(obs.observed_demand)
        matured = np.stack([s.matured_forecasts for s in steps])
        states = self._gate.update(obs.observed_demand, matured)

        forecasts = np.stack([s.forecasts for s in steps])
        if self.forced_horizon is not None:
            horizons = np.full(n, self.forced_horizon, dtype=np.int64)
        else:
            horizons = np.array([st.trusted_horizon for st in states], dtype=np.int64)
        buffers = _update_aci(self._aci, obs, forecasts, horizons)
        targets = compute_horizon_targets(
            obs, forecasts, horizons, buffers, H_max=self.H_max, discount_gamma=self.discount_gamma
        )

        snapshots = tuple(
            ZoneGateSnapshot(
                zone_id=i,
                forecasts=forecasts[i],
                trusted_leads=st.trusted_leads,
                trusted_horizon=int(horizons[i]),
                window_frozen=st.window_frozen,
                steps_frozen=st.steps_frozen,
                normalized_errors=np.nan_to_num(st.normalized_errors, nan=0.0),
                thresholds=st.thresholds,
                aci_buffer=float(buffers[i]),
                continuous_target=float(targets[i]),
            )
            for i, st in enumerate(states)
        )
        return Stage1Output(
            zone_snapshots=snapshots,
            continuous_targets=targets,
            trusted_horizons=horizons,
        )

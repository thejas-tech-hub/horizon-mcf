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
window sequence (forecasts up to ``H_eff``, latest observation beyond) -> discounted
demand -> ACI buffer -> ``continuous_target``. ``forced_horizon`` replaces the gate's
``H_i`` with a constant (fixed ``H = 0..H_max`` ablations) and changes nothing else.
When forced, ``trusted_horizon`` / ``trusted_horizons`` report the horizon actually
used; ``trusted_leads`` still shows the gate's verdict.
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

__all__ = ["ACINewsvendorBuffer", "HorizonStage1Planner"]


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


def _effective_tau(transit_matrix: np.ndarray, zone: int, h_max: int) -> int:
    """Rounded mean positive travel time into ``zone``, clamped to ``[1, h_max]``."""
    col = transit_matrix[:, zone]
    pos = col[col > 0]
    tau = int(np.round(pos.mean())) if pos.size else 1
    return int(np.clip(tau, 1, h_max))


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
        self._discount = self.discount_gamma ** np.arange(H_max, dtype=np.float64)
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
        self._gate = MultiZoneTrustGate(n, h_max=self.H_max)
        self._aci = [
            ACINewsvendorBuffer(
                _effective_tau(obs.transit_matrix, i, self.H_max),
                alpha_target=self.alpha_target,
                step_size=self.aci_step_size,
            )
            for i in range(n)
        ]

    def plan(self, obs: FleetObservation) -> Stage1Output:
        """Update forecasters, gate and ACI with ``obs``; emit per-zone continuous targets."""
        n = int(obs.num_zones)
        if self._forecaster is None or self._gate is None or len(self._aci) != n:
            self._build(obs)
        assert self._forecaster is not None and self._gate is not None

        steps = self._forecaster.update(obs.observed_demand)
        matured = np.stack([s.matured_forecasts for s in steps])
        states = self._gate.update(obs.observed_demand, matured)
        arriving = obs.arriving_within(self.H_max)
        denom = float(obs.capacity_c * self.H_max)

        snapshots: list[ZoneGateSnapshot] = []
        targets = np.empty(n, dtype=np.float64)
        horizons = np.empty(n, dtype=np.int64)

        for i in range(n):
            fc = steps[i].forecasts
            st = states[i]
            h_eff = self.forced_horizon if self.forced_horizon is not None else int(st.trusted_horizon)
            d_now = float(obs.observed_demand[i])

            seq = np.full(self.H_max, d_now, dtype=np.float64)
            seq[:h_eff] = fc[:h_eff]
            discounted = float(np.dot(self._discount, seq))

            aci = self._aci[i]
            # Window [t, t+tau): observed d_t, then seq for leads 1..tau-1.
            pred_cum = d_now + float(seq[: aci.tau - 1].sum())
            buffer = aci.update(d_now, pred_cum)

            target = max(0.0, (float(obs.queues[i]) + discounted + buffer) / denom - float(arriving[i]))
            targets[i] = target
            horizons[i] = h_eff
            snapshots.append(
                ZoneGateSnapshot(
                    zone_id=i,
                    forecasts=fc,
                    trusted_leads=st.trusted_leads,
                    trusted_horizon=h_eff,
                    window_frozen=st.window_frozen,
                    steps_frozen=st.steps_frozen,
                    normalized_errors=np.nan_to_num(st.normalized_errors, nan=0.0),
                    thresholds=st.thresholds,
                    aci_buffer=buffer,
                    continuous_target=target,
                )
            )

        return Stage1Output(
            zone_snapshots=tuple(snapshots),
            continuous_targets=targets,
            trusted_horizons=horizons,
        )

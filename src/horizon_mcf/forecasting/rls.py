"""Stage 1A: stabilized per-lead online RLS demand forecasters.

Each zone owns ``h_max`` independent Recursive Least Squares (RLS) models, one per
lead ``h = 1..h_max``. Lead ``h`` predicts ``d_{t+h}`` from the feature vector
``x_t`` built at step ``t``.

Timing convention (zero look-ahead)
-----------------------------------
At step ``t`` the forecaster receives ``actual = observed_demand[t]`` and, in order:

1. For each lead ``h`` with a forecast made at ``t - h`` (ring buffer entry), it
   reports that matured forecast ``forecast_{t-h -> t}`` for scoring, then updates
   lead ``h``'s weights with the stored historical pair ``(x_{t-h}, actual)``.
2. It builds ``x_t`` from observations up to and including ``t`` and emits the
   forecasts ``forecast_{t -> t+h}`` for ``h = 1..h_max``.

So the forecast for ``t + h`` only ever uses data observed at or before ``t``.

Features
--------
``x_t = [1, d_t/s_t, d_{t-1}/s_t, ema_fast_t/s_t, ema_slow_t/s_t]`` with scale
``s_t = max(ema_slow_t, 1)``. Lead ``h`` regresses ``d_{t+h}/s_t`` on ``x_t`` and
forecasts ``s_t * w_h . x_t``. Normalizing makes the weights dimensionless, so
``init_cov`` acts as the same prior at any demand level (scale-safe). In raw units
``x'Px`` dwarfs ``lam`` and early updates fit single noisy points exactly; those
transient errors would then inflate the gate's 99th-percentile thresholds.
``ema_fast - ema_slow`` carries the trend; a literal ``d_t - d_{t-1}`` term is not
used because it is an exact linear combination of ``d_t`` and ``d_{t-1}``.
Warm-up: on the first observation, ``d_{t-1} := d_t`` and both EMAs start at ``d_t``.

Weights start at ``[0, 1, 0, 0, 0]`` (persistence forecast) so early forecasts are sane.

Covariance windup protection
----------------------------
With forgetting ``lam < 1`` and calm (unexciting) demand, ``P`` grows like
``1/lam`` per step in unexcited directions. After every update ``P`` is
symmetrized, its trace capped at ``max_trace`` (uniform rescale), and then its
diagonal floored at ``min_diag``, keeping 5,000+ step runs finite. The floor is
applied last so the uniform rescale cannot push a diagonal entry below
``min_diag``; the trace may therefore exceed ``max_trace`` by at most
``N_FEATURES * min_diag``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

__all__ = ["RLSStep", "PerLeadRLSForecaster", "MultiZoneRLSForecaster"]

N_FEATURES = 5


@dataclass(frozen=True, slots=True)
class RLSStep:
    """Output of one forecaster update.

    ``forecasts[h-1]`` is the forecast for ``t + h`` made now.
    ``matured_forecasts[h-1]`` is the forecast for ``t`` made at ``t - h``,
    or NaN when no such forecast exists yet (first ``h`` steps).
    """

    forecasts: np.ndarray
    matured_forecasts: np.ndarray


class PerLeadRLSForecaster:
    """``h_max`` independent RLS models (one per lead) for a single zone."""

    def __init__(
        self,
        h_max: int = 5,
        lam: float = 0.995,
        init_cov: float = 0.1,
        min_diag: float = 1e-6,
        max_trace: float = 1e4,
        ema_fast_alpha: float = 0.3,
        ema_slow_alpha: float = 0.05,
    ) -> None:
        if h_max < 1:
            raise ValueError(f"h_max must be >= 1, got {h_max}")
        if not 0.0 < lam <= 1.0:
            raise ValueError(f"lam must be in (0, 1], got {lam}")
        if init_cov <= 0.0 or min_diag <= 0.0 or max_trace <= 0.0:
            raise ValueError("init_cov, min_diag and max_trace must be > 0")
        if not 0.0 < ema_fast_alpha <= 1.0:
            raise ValueError(f"ema_fast_alpha must be in (0, 1], got {ema_fast_alpha}")
        if not 0.0 < ema_slow_alpha <= 1.0:
            raise ValueError(f"ema_slow_alpha must be in (0, 1], got {ema_slow_alpha}")
        self.h_max = h_max
        self.lam = lam
        self.init_cov = init_cov
        self.min_diag = min_diag
        self.max_trace = max_trace
        self.ema_fast_alpha = ema_fast_alpha
        self.ema_slow_alpha = ema_slow_alpha
        self.reset()

    def reset(self) -> None:
        """Clear all learned and buffered state deterministically."""
        w0 = np.zeros(N_FEATURES)
        w0[1] = 1.0
        self.weights = np.tile(w0, (self.h_max, 1))
        self.covs = np.tile(np.eye(N_FEATURES) * self.init_cov, (self.h_max, 1, 1))
        # buffer[-h] was made h steps ago: (normalized x, scale, forecasts).
        self._buffer: deque[tuple[np.ndarray, float, np.ndarray]] = deque(maxlen=self.h_max)
        self._prev: float | None = None
        self._ema_fast = 0.0
        self._ema_slow = 0.0

    def _rls_update(self, h_idx: int, x: np.ndarray, y: float) -> None:
        w = self.weights[h_idx]
        p = self.covs[h_idx]
        px = p @ x
        denom = self.lam + float(x @ px)
        k = px / denom
        w += k * (y - float(w @ x))
        p = (p - np.outer(k, px)) / self.lam
        p = 0.5 * (p + p.T)
        tr = float(np.trace(p))
        if tr > self.max_trace:
            p *= self.max_trace / tr
        # Floor after the rescale so scaling cannot push the diagonal below min_diag.
        diag = np.diagonal(p).copy()
        np.fill_diagonal(p, np.maximum(diag, self.min_diag))
        self.covs[h_idx] = p

    def update(self, actual: float) -> RLSStep:
        """Score/learn from ``actual`` (= observed_demand[t]) and forecast ``t+1..t+h_max``."""
        actual = float(actual)
        if not np.isfinite(actual) or actual < 0.0:
            raise ValueError(f"actual must be finite and >= 0, got {actual!r}")

        matured = np.full(self.h_max, np.nan)
        for h in range(1, len(self._buffer) + 1):
            x_old, scale_old, fc_old = self._buffer[-h]
            matured[h - 1] = fc_old[h - 1]
            self._rls_update(h - 1, x_old, actual / scale_old)

        if self._prev is None:
            prev = actual
            self._ema_fast = self._ema_slow = actual
        else:
            prev = self._prev
            self._ema_fast += self.ema_fast_alpha * (actual - self._ema_fast)
            self._ema_slow += self.ema_slow_alpha * (actual - self._ema_slow)
        self._prev = actual

        scale = max(self._ema_slow, 1.0)
        x = np.array([1.0, actual / scale, prev / scale, self._ema_fast / scale, self._ema_slow / scale])
        forecasts = np.maximum(scale * (self.weights @ x), 0.0)
        self._buffer.append((x, scale, forecasts))
        return RLSStep(forecasts=forecasts.copy(), matured_forecasts=matured)


class MultiZoneRLSForecaster:
    """Container of ``num_zones`` independent :class:`PerLeadRLSForecaster` objects."""

    def __init__(self, num_zones: int, **kwargs: float) -> None:
        if num_zones < 1:
            raise ValueError(f"num_zones must be >= 1, got {num_zones}")
        self.zones = [PerLeadRLSForecaster(**kwargs) for _ in range(num_zones)]  # type: ignore[arg-type]

    def reset(self) -> None:
        for z in self.zones:
            z.reset()

    def update(self, observed_demand: np.ndarray) -> list[RLSStep]:
        """Update every zone with its entry of ``observed_demand`` (shape ``(N,)``)."""
        d = np.asarray(observed_demand, dtype=np.float64)
        if d.shape != (len(self.zones),):
            raise ValueError(f"observed_demand must have shape ({len(self.zones)},), got {d.shape}")
        return [z.update(float(v)) for z, v in zip(self.zones, d)]

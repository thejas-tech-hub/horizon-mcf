"""Stage 1B: per-lead rolling-percentile trust gate.

Per step, for each lead ``h`` with a matured forecast ``f_h`` (made at ``t - h``)
and the observed ``actual`` at ``t``:

* Normalized error ``e_h = |actual - f_h| / sqrt(max(f_h, 1))``.
* Threshold ``thr_h = max(min_threshold, P99(window_h))`` computed from the
  calibration window *before* this step's error is added. Empty window gives
  ``min_threshold``.
* Cold start / warm-up (earned trust): every lead starts *untrusted* (``H = 0``).
  While ``len(window_h) < warmup_steps`` lead ``h`` stays untrusted but never
  violates, so warm-up alone never triggers a freeze; its errors fill the window.
  Once the window holds ``warmup_steps`` errors the lead is scored normally and
  earns trust unless it trips. Lead ``h`` is first scored at step ``h``, so the
  full horizon ``H = h_max`` is reachable from step ``warmup_steps + h_max`` on.
* Violation ``v_h = e_h > thr_h``. Lead ``h`` is distrusted when
  ``e_h > 3 * thr_h`` (instant trip) or ``sum(last 3 v_h) >= 2``; otherwise trusted.
* Leads with no matured forecast yet (NaN) are untrusted, non-violating and unscored.

Freeze state machine (per zone):

* Enter: an unfrozen zone freezes on the step any lead flips trusted -> distrusted
  (only a lead that has earned trust can flip, so warm-up never freezes).
* While frozen no errors are appended to any window (a shock cannot inflate its
  own threshold) and ``steps_frozen`` counts frozen steps, including the entry step.
* ``consecutive_good_steps`` counts steps with no violation on any lead; any
  violation resets it to 0.
* Exit: ``consecutive_good_steps >= 8`` or ``steps_frozen >= 50`` (timeout).
  On exit ``steps_frozen = 0`` and this step's errors are appended. After a
  timeout, leads that are still distrusted do not re-freeze (no new flip), so the
  windows absorb the new regime and thresholds adapt: the gate cannot lock up.

Trusted horizon ``H = `` length of the leading run of trusted leads from ``h = 1``.
"""

from __future__ import annotations

import bisect
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

__all__ = ["_SortedRollingWindow", "ZoneTrustState", "ZoneTrustGate", "MultiZoneTrustGate"]


class _SortedRollingWindow:
    """Fixed-capacity FIFO window backed by a sorted list for O(1) quantiles."""

    __slots__ = ("maxlen", "_fifo", "_sorted")

    def __init__(self, maxlen: int) -> None:
        if maxlen < 1:
            raise ValueError(f"maxlen must be >= 1, got {maxlen}")
        self.maxlen = int(maxlen)
        self._fifo: deque[float] = deque()
        self._sorted: list[float] = []

    def __len__(self) -> int:
        return len(self._fifo)

    def __bool__(self) -> bool:
        return bool(self._fifo)

    def __iter__(self) -> Iterator[float]:
        return iter(self._fifo)

    def append(self, value: float) -> None:
        val = float(value)
        if len(self._fifo) == self.maxlen:
            old = self._fifo.popleft()
            idx = bisect.bisect_left(self._sorted, old)
            del self._sorted[idx]
        self._fifo.append(val)
        bisect.insort(self._sorted, val)

    def clear(self) -> None:
        self._fifo.clear()
        self._sorted.clear()

    def percentile(self, q: float) -> float:
        """Exact NumPy linear-interpolation percentile for ``q`` in ``[0, 100]``."""
        n = len(self._sorted)
        if n == 0:
            raise ValueError("Cannot compute percentile of an empty window")
        if n == 1:
            return self._sorted[0]
        pos = (q / 100.0) * (n - 1)
        lo = int(pos)
        hi = min(lo + 1, n - 1)
        return self._sorted[lo] + (pos - lo) * (self._sorted[hi] - self._sorted[lo])

    def quantile(self, p: float) -> float:
        """Exact NumPy linear-interpolation quantile for ``p`` in ``[0, 1]``."""
        n = len(self._sorted)
        if n == 0:
            raise ValueError("Cannot compute quantile of an empty window")
        if n == 1:
            return self._sorted[0]
        pos = p * (n - 1)
        lo = int(pos)
        hi = min(lo + 1, n - 1)
        return self._sorted[lo] + (pos - lo) * (self._sorted[hi] - self._sorted[lo])


@dataclass(frozen=True, slots=True)
class ZoneTrustState:
    """Per-zone gate output for one step. Arrays have shape ``(h_max,)``."""

    trusted_leads: np.ndarray
    trusted_horizon: int
    window_frozen: bool
    steps_frozen: int
    normalized_errors: np.ndarray
    thresholds: np.ndarray


class ZoneTrustGate:
    """Trust gate for one zone's ``h_max`` forecast leads."""

    def __init__(
        self,
        h_max: int = 5,
        window_size: int = 300,
        percentile: float = 99.0,
        min_threshold: float = 0.5,
        warmup_steps: int = 20,
        instant_trip_factor: float = 3.0,
        recovery_steps: int = 8,
        freeze_timeout: int = 50,
    ) -> None:
        if h_max < 1:
            raise ValueError(f"h_max must be >= 1, got {h_max}")
        self.h_max = h_max
        self.window_size = window_size
        self.percentile = percentile
        self.min_threshold = min_threshold
        self.warmup_steps = warmup_steps
        self.instant_trip_factor = instant_trip_factor
        self.recovery_steps = recovery_steps
        self.freeze_timeout = freeze_timeout
        self.reset()

    def reset(self) -> None:
        """Clear all windows, histories and freeze state."""
        self.windows: list[_SortedRollingWindow] = [
            _SortedRollingWindow(self.window_size) for _ in range(self.h_max)
        ]
        self.violations: list[deque[bool]] = [deque(maxlen=3) for _ in range(self.h_max)]
        self.trusted = np.zeros(self.h_max, dtype=bool)  # trust is earned, not granted
        self.window_frozen = False
        self.steps_frozen = 0
        self.consecutive_good_steps = 0
        self._cached_thresholds = np.full(self.h_max, self.min_threshold, dtype=np.float64)
        self._thresholds_dirty = [False] * self.h_max

    def thresholds(self) -> np.ndarray:
        """Current per-lead thresholds from the calibration windows."""
        for h in range(self.h_max):
            if self._thresholds_dirty[h]:
                w = self.windows[h]
                self._cached_thresholds[h] = (
                    max(self.min_threshold, w.percentile(self.percentile))
                    if w
                    else self.min_threshold
                )
                self._thresholds_dirty[h] = False
        return self._cached_thresholds.copy()

    def update(self, actual: float, matured_forecasts: np.ndarray) -> ZoneTrustState:
        """Score ``matured_forecasts`` (shape ``(h_max,)``, NaN = none) against ``actual``."""
        fc = np.asarray(matured_forecasts, dtype=np.float64)
        if fc.shape != (self.h_max,):
            raise ValueError(f"matured_forecasts must have shape ({self.h_max},), got {fc.shape}")
        scored = np.isfinite(fc)
        errors = np.full(self.h_max, np.nan)
        errors[scored] = np.abs(actual - fc[scored]) / np.sqrt(np.maximum(fc[scored], 1.0))
        thr = self.thresholds()

        new_trusted = np.ones(self.h_max, dtype=bool)
        any_violation = False
        for h in range(self.h_max):
            if not scored[h] or len(self.windows[h]) < self.warmup_steps:
                # Uncalibrated: untrusted, but not a violation (no freeze, no trip).
                new_trusted[h] = False
                self.violations[h].append(False)
                continue
            violated = bool(errors[h] > thr[h])
            any_violation |= violated
            self.violations[h].append(violated)
            instant = bool(errors[h] > self.instant_trip_factor * thr[h])
            new_trusted[h] = not (instant or sum(self.violations[h]) >= 2)

        newly_tripped = bool(np.any(self.trusted & ~new_trusted))
        self.trusted = new_trusted
        self.consecutive_good_steps = 0 if any_violation else self.consecutive_good_steps + 1

        if not self.window_frozen and newly_tripped:
            self.window_frozen = True
        if self.window_frozen:
            self.steps_frozen += 1
            if self.consecutive_good_steps >= self.recovery_steps or self.steps_frozen >= self.freeze_timeout:
                self.window_frozen = False
                self.steps_frozen = 0

        if not self.window_frozen:
            for h in np.flatnonzero(scored):
                self.windows[h].append(float(errors[h]))
                self._thresholds_dirty[h] = True

        horizon = int(np.argmin(new_trusted)) if not new_trusted.all() else self.h_max
        return ZoneTrustState(
            trusted_leads=new_trusted.copy(),
            trusted_horizon=horizon,
            window_frozen=self.window_frozen,
            steps_frozen=self.steps_frozen,
            normalized_errors=errors,
            thresholds=thr,
        )


class MultiZoneTrustGate:
    """Container of ``num_zones`` independent :class:`ZoneTrustGate` objects."""

    def __init__(self, num_zones: int, **kwargs: float) -> None:
        if num_zones < 1:
            raise ValueError(f"num_zones must be >= 1, got {num_zones}")
        self.zones = [ZoneTrustGate(**kwargs) for _ in range(num_zones)]  # type: ignore[arg-type]
        self.warmup_steps = self.zones[0].warmup_steps

    def reset(self) -> None:
        for z in self.zones:
            z.reset()

    def update(self, observed_demand: np.ndarray, matured_forecasts: np.ndarray) -> list[ZoneTrustState]:
        """``observed_demand`` shape ``(N,)``; ``matured_forecasts`` shape ``(N, h_max)``."""
        d = np.asarray(observed_demand, dtype=np.float64)
        fc = np.asarray(matured_forecasts, dtype=np.float64)
        if d.shape != (len(self.zones),) or fc.ndim != 2 or fc.shape[0] != len(self.zones):
            raise ValueError("observed_demand must be (N,) and matured_forecasts (N, h_max)")
        return [z.update(float(a), f) for z, a, f in zip(self.zones, d, fc)]

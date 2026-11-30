"""Fairness blending and deterministic integer rounding for Stage 2 targets."""

from __future__ import annotations

import numpy as np

from horizon_mcf.contracts import FleetObservation

__all__ = ["compute_fair_integer_targets"]


def compute_fair_integer_targets(
    obs: FleetObservation,
    continuous_targets: np.ndarray,
    epsilon: float = 0.2,
) -> np.ndarray:
    """Blend Stage 1 targets with demand-proportional shares and round to integers.

    Shares:
        ``p`` = (queues + observed_demand) normalised (uniform if total load is 0)
        ``q`` = ``continuous_targets`` normalised (falls back to ``p`` if sum is 0)
        ``share = epsilon * p + (1 - epsilon) * q``

    The scaled shares ``share * v_idle`` are rounded with the Largest-Remainder
    (Hamilton) method, so the result sums EXACTLY to ``v_idle`` (the total idle
    fleet). Ties are broken deterministically by ``(-remainder, -raw, index)``.

    Decision D2: this provides a *continuous pre-rounding* fairness floor of
    ``epsilon * p`` per zone. It is NOT a strict post-rounding integer floor:
    when ``v_idle`` is small, rounding may still assign 0 vehicles to a zone.

    Returns:
        ``np.int64`` array of shape ``(N,)``, non-negative, summing to ``v_idle``.

    Raises:
        ValueError: on invalid ``epsilon`` or malformed ``continuous_targets``.
    """
    n = int(obs.num_zones)

    if not np.isfinite(epsilon) or not (0.0 <= epsilon <= 1.0):
        raise ValueError(f"epsilon must be in [0, 1], got {epsilon!r}")

    targets = np.asarray(continuous_targets, dtype=np.float64)
    if targets.shape != (n,):
        raise ValueError(f"continuous_targets must have shape ({n},), got {targets.shape}")
    if not np.all(np.isfinite(targets)):
        raise ValueError("continuous_targets must be finite")
    if np.any(targets < 0.0):
        raise ValueError("continuous_targets must be non-negative")

    v_idle = int(obs.idle_vehicles.sum())
    if v_idle == 0:
        return np.zeros(n, dtype=np.int64)

    load = obs.queues + obs.observed_demand
    load_sum = float(load.sum())
    p = load / load_sum if load_sum > 0.0 else np.full(n, 1.0 / n)

    target_sum = float(targets.sum())
    q = targets / target_sum if target_sum > 0.0 else p

    share = epsilon * p + (1.0 - epsilon) * q
    share = share / share.sum()  # defensive normalisation

    # Largest-Remainder (Hamilton) rounding.
    raw = share * v_idle
    base = np.floor(raw).astype(np.int64)
    remainder = raw - base
    leftover = int(np.clip(v_idle - int(base.sum()), 0, n))

    order = sorted(range(n), key=lambda i: (-remainder[i], -raw[i], i))
    result = base.copy()
    for i in order[:leftover]:
        result[i] += 1

    return result

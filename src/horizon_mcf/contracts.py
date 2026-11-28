"""Immutable data contracts and protocol interfaces for HORIZON-MCF.

All modules (simulator, Stage 1 forecasters, Stage 2 MCF dispatcher, baselines,
and evaluation runner) communicate exclusively through the types defined here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

__all__ = [
    "TransitBatch",
    "FleetObservation",
    "FleetState",
    "ZoneGateSnapshot",
    "Stage1Output",
    "DispatchAction",
    "StepMetrics",
    "DemandGenerator",
    "BaseAllocator",
    "Stage1Planner",
    "Stage2Dispatcher",
]


def _is_int_scalar(value: object) -> bool:
    """Return True if value is a Python or NumPy integer (excluding bool)."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _lock_array(values: object, dtype: np.dtype[Any] | type[Any]) -> np.ndarray:
    """Convert to a NumPy array of ``dtype``, ensure owned memory, and mark read-only."""
    arr = np.asarray(values, dtype=dtype)
    if (arr is values and arr.flags.writeable) or not arr.flags.owndata:
        arr = arr.copy()
    arr.setflags(write=False)
    return arr


def _lock_int_array(values: object) -> np.ndarray:
    """Convert integer-typed inputs to read-only ``int64`` without truncating floats.

    Non-integer inputs (e.g., float or bool arrays) are still locked read-only
    with their original dtype so validation methods can reject them explicitly.
    """
    raw = np.asarray(values)
    if np.issubdtype(raw.dtype, np.integer):
        arr = np.asarray(raw, dtype=np.int64)
    else:
        arr = raw
    if (arr is values and arr.flags.writeable) or not arr.flags.owndata:
        arr = arr.copy()
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True, slots=True)
class TransitBatch:
    """A group of vehicles currently relocating between two zones."""

    origin: int
    dest: int
    count: int
    eta: int

    def __post_init__(self) -> None:
        for name in ("origin", "dest", "count", "eta"):
            val = getattr(self, name)
            if not _is_int_scalar(val):
                raise ValueError(f"TransitBatch.{name} must be an integer, got {type(val).__name__}")
            object.__setattr__(self, name, int(val))

        if self.origin < 0:
            raise ValueError(f"TransitBatch.origin must be >= 0, got {self.origin}")
        if self.dest < 0:
            raise ValueError(f"TransitBatch.dest must be >= 0, got {self.dest}")
        if self.count <= 0:
            raise ValueError(f"TransitBatch.count must be > 0, got {self.count}")
        if self.eta < 1:
            raise ValueError(f"TransitBatch.eta must be >= 1, got {self.eta}")


@dataclass(frozen=True, slots=True)
class FleetObservation:
    """Observable fleet snapshot exposed to Stage 1, Stage 2, and all baselines.

    Contains strictly observable quantities (no access to ground-truth demand).
    All NumPy arrays are locked read-only on construction.
    """

    step: int
    num_zones: int
    total_vehicles: int
    capacity_c: float
    observed_demand: np.ndarray
    queues: np.ndarray
    idle_vehicles: np.ndarray
    in_transit: tuple[TransitBatch, ...]
    transit_matrix: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "observed_demand", _lock_array(self.observed_demand, np.float64))
        object.__setattr__(self, "queues", _lock_array(self.queues, np.float64))
        object.__setattr__(self, "idle_vehicles", _lock_int_array(self.idle_vehicles))
        object.__setattr__(self, "transit_matrix", _lock_int_array(self.transit_matrix))
        if not isinstance(self.in_transit, tuple):
            object.__setattr__(self, "in_transit", tuple(self.in_transit))

    def arriving_within(self, horizon: int) -> np.ndarray:
        """Return shape ``(N,)`` int64 counts of vehicles arriving within ``horizon`` steps."""
        if not _is_int_scalar(horizon) or horizon < 0:
            raise ValueError(f"horizon must be a non-negative integer, got {horizon!r}")

        arrivals = np.zeros(self.num_zones, dtype=np.int64)
        for batch in self.in_transit:
            if batch.eta <= horizon:
                arrivals[batch.dest] += batch.count
        return arrivals

    def validate_invariants(self) -> None:
        """Verify structural shapes, non-negativity, graph bounds, and vehicle conservation."""
        if not _is_int_scalar(self.step) or self.step < 0:
            raise ValueError(f"step must be an integer >= 0, got {self.step!r}")
        if not _is_int_scalar(self.num_zones) or self.num_zones < 1:
            raise ValueError(f"num_zones must be an integer >= 1, got {self.num_zones!r}")
        if not _is_int_scalar(self.total_vehicles) or self.total_vehicles < 0:
            raise ValueError(
                f"total_vehicles must be an integer >= 0, got {self.total_vehicles!r}"
            )
        if not np.isfinite(self.capacity_c) or self.capacity_c <= 0.0:
            raise ValueError(f"capacity_c must be finite and > 0, got {self.capacity_c!r}")

        n = int(self.num_zones)

        if self.observed_demand.shape != (n,):
            raise ValueError(
                f"observed_demand must have shape ({n},), got {self.observed_demand.shape}"
            )
        if not np.all(np.isfinite(self.observed_demand)) or np.any(self.observed_demand < 0.0):
            raise ValueError("observed_demand must contain finite non-negative values")

        if self.queues.shape != (n,):
            raise ValueError(f"queues must have shape ({n},), got {self.queues.shape}")
        if not np.all(np.isfinite(self.queues)) or np.any(self.queues < 0.0):
            raise ValueError("queues must contain finite non-negative values")

        if self.idle_vehicles.shape != (n,):
            raise ValueError(
                f"idle_vehicles must have shape ({n},), got {self.idle_vehicles.shape}"
            )
        if not np.issubdtype(self.idle_vehicles.dtype, np.integer):
            raise ValueError(
                f"idle_vehicles must have integer dtype, got {self.idle_vehicles.dtype}"
            )
        if np.any(self.idle_vehicles < 0):
            raise ValueError("idle_vehicles must contain non-negative counts")

        if self.transit_matrix.shape != (n, n):
            raise ValueError(
                f"transit_matrix must have shape ({n}, {n}), got {self.transit_matrix.shape}"
            )
        if not np.issubdtype(self.transit_matrix.dtype, np.integer):
            raise ValueError(
                f"transit_matrix must have integer dtype, got {self.transit_matrix.dtype}"
            )
        if np.any(self.transit_matrix < 0):
            raise ValueError("transit_matrix must contain non-negative travel times")
        if not np.all(np.diag(self.transit_matrix) == 0):
            raise ValueError("transit_matrix must have a zero diagonal")

        in_transit_total = 0
        for idx, batch in enumerate(self.in_transit):
            if not isinstance(batch, TransitBatch):
                raise ValueError(
                    f"in_transit[{idx}] must be a TransitBatch, got {type(batch).__name__}"
                )
            if not (0 <= batch.origin < n):
                raise ValueError(
                    f"in_transit[{idx}].origin={batch.origin} out of bounds for num_zones={n}"
                )
            if not (0 <= batch.dest < n):
                raise ValueError(
                    f"in_transit[{idx}].dest={batch.dest} out of bounds for num_zones={n}"
                )
            in_transit_total += batch.count

        idle_total = int(self.idle_vehicles.sum())
        accounted = idle_total + in_transit_total
        if accounted != self.total_vehicles:
            raise ValueError(
                f"Vehicle conservation violated: idle ({idle_total}) + "
                f"in_transit ({in_transit_total}) = {accounted} != "
                f"total_vehicles ({self.total_vehicles})"
            )


@dataclass(frozen=True, slots=True)
class FleetState:
    """Full simulator state snapshot including ground-truth demand for evaluation only."""

    observation: FleetObservation
    true_demand: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "true_demand", _lock_array(self.true_demand, np.float64))

    def to_observation(self) -> FleetObservation:
        """Return the ground-truth-free ``FleetObservation`` for controllers."""
        return self.observation

    def validate_invariants(self) -> None:
        """Validate the embedded observation and ground-truth demand vector."""
        if not isinstance(self.observation, FleetObservation):
            raise ValueError(
                f"observation must be a FleetObservation, got {type(self.observation).__name__}"
            )
        self.observation.validate_invariants()

        n = int(self.observation.num_zones)
        if self.true_demand.shape != (n,):
            raise ValueError(
                f"true_demand must have shape ({n},), got {self.true_demand.shape}"
            )
        if not np.all(np.isfinite(self.true_demand)) or np.any(self.true_demand < 0.0):
            raise ValueError("true_demand must contain finite non-negative values")


@dataclass(frozen=True, slots=True)
class ZoneGateSnapshot:
    """Per-zone Stage 1 forecast, trust-gate, and ACI diagnostic snapshot."""

    zone_id: int
    forecasts: np.ndarray
    trusted_leads: np.ndarray
    trusted_horizon: int
    window_frozen: bool
    steps_frozen: int
    normalized_errors: np.ndarray
    thresholds: np.ndarray
    aci_buffer: float
    continuous_target: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "forecasts", _lock_array(self.forecasts, np.float64))
        object.__setattr__(self, "trusted_leads", _lock_array(self.trusted_leads, np.bool_))
        object.__setattr__(
            self, "normalized_errors", _lock_array(self.normalized_errors, np.float64)
        )
        object.__setattr__(self, "thresholds", _lock_array(self.thresholds, np.float64))

        if not _is_int_scalar(self.zone_id) or self.zone_id < 0:
            raise ValueError(f"zone_id must be an integer >= 0, got {self.zone_id!r}")
        if self.forecasts.ndim != 1 or self.forecasts.shape[0] < 1:
            raise ValueError(
                f"forecasts must be a non-empty 1-D array, got shape {self.forecasts.shape}"
            )

        h_max = self.forecasts.shape[0]
        if self.trusted_leads.shape != (h_max,):
            raise ValueError(
                f"trusted_leads must have shape ({h_max},), got {self.trusted_leads.shape}"
            )
        if self.normalized_errors.shape != (h_max,):
            raise ValueError(
                f"normalized_errors must have shape ({h_max},), "
                f"got {self.normalized_errors.shape}"
            )
        if self.thresholds.shape != (h_max,):
            raise ValueError(
                f"thresholds must have shape ({h_max},), got {self.thresholds.shape}"
            )
        if not _is_int_scalar(self.trusted_horizon) or not (0 <= self.trusted_horizon <= h_max):
            raise ValueError(
                f"trusted_horizon must satisfy 0 <= H_i <= {h_max}, got {self.trusted_horizon!r}"
            )
        if not _is_int_scalar(self.steps_frozen) or self.steps_frozen < 0:
            raise ValueError(f"steps_frozen must be an integer >= 0, got {self.steps_frozen!r}")
        if not np.isfinite(self.continuous_target) or self.continuous_target < 0.0:
            raise ValueError(
                f"continuous_target must be finite and >= 0, got {self.continuous_target!r}"
            )


@dataclass(frozen=True, slots=True)
class Stage1Output:
    """Aggregated Stage 1 planning output across all zones."""

    zone_snapshots: tuple[ZoneGateSnapshot, ...]
    continuous_targets: np.ndarray
    trusted_horizons: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.zone_snapshots, tuple):
            object.__setattr__(self, "zone_snapshots", tuple(self.zone_snapshots))
        object.__setattr__(
            self, "continuous_targets", _lock_array(self.continuous_targets, np.float64)
        )
        object.__setattr__(
            self, "trusted_horizons", _lock_int_array(self.trusted_horizons)
        )

        n = len(self.zone_snapshots)
        if self.continuous_targets.shape != (n,):
            raise ValueError(
                f"continuous_targets must have shape ({n},), got {self.continuous_targets.shape}"
            )
        if not np.all(np.isfinite(self.continuous_targets)) or np.any(
            self.continuous_targets < 0.0
        ):
            raise ValueError("continuous_targets must contain finite non-negative values")
        if self.trusted_horizons.shape != (n,):
            raise ValueError(
                f"trusted_horizons must have shape ({n},), got {self.trusted_horizons.shape}"
            )
        if not np.issubdtype(self.trusted_horizons.dtype, np.integer):
            raise ValueError(
                f"trusted_horizons must have integer dtype, got {self.trusted_horizons.dtype}"
            )
        if np.any(self.trusted_horizons < 0):
            raise ValueError("trusted_horizons must contain non-negative integers")


@dataclass(frozen=True, slots=True)
class DispatchAction:
    """Integer origin-destination vehicle flow matrix produced by Stage 2 or a baseline.

    ``flows[u, v]`` is the number of currently idle vehicles at zone ``u``
    dispatched to zone ``v``. Diagonal entries ``flows[u, u]`` stay idle at ``u``.
    """

    flows: np.ndarray
    solver_latency_ms: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "flows", _lock_int_array(self.flows))

    def validate_against(self, obs: FleetObservation) -> None:
        """Validate shape, integer dtype, non-negativity, and exact row-sum conservation."""
        n = int(obs.num_zones)
        if self.flows.shape != (n, n):
            raise ValueError(
                f"DispatchAction.flows must have shape ({n}, {n}), got {self.flows.shape}"
            )
        if not np.issubdtype(self.flows.dtype, np.integer):
            raise ValueError(
                f"DispatchAction.flows must have integer dtype, got {self.flows.dtype}"
            )
        if np.any(self.flows < 0):
            raise ValueError("DispatchAction.flows must contain non-negative integers")

        row_sums = self.flows.sum(axis=1)
        if not np.array_equal(row_sums, obs.idle_vehicles):
            raise ValueError(
                f"DispatchAction row sums {row_sums.tolist()} do not match "
                f"obs.idle_vehicles {obs.idle_vehicles.tolist()}"
            )
        if not np.isfinite(self.solver_latency_ms) or self.solver_latency_ms < 0.0:
            raise ValueError(
                f"solver_latency_ms must be finite and >= 0, got {self.solver_latency_ms!r}"
            )


@dataclass(frozen=True, slots=True)
class StepMetrics:
    """Evaluation metrics recorded by the runner at the end of each simulation step."""

    step: int
    requests_arrived: float
    requests_served: float
    fulfilment_rate: float
    total_queue: float
    jains_index: float
    mean_trusted_horizon: float
    decision_latency_ms: float


@runtime_checkable
class DemandGenerator(Protocol):
    """Generates ground-truth and noisy observed demand vectors per simulation step."""

    def reset(self, seed: int) -> None:
        """Reset internal RNG and scenario state for a deterministic rollout."""
        ...

    def sample(self, step: int) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(true_demand, observed_demand)``, each shape ``(N,)`` float64."""
        ...


@runtime_checkable
class BaseAllocator(Protocol):
    """End-to-end allocation policy (HORIZON-MCF or any baseline)."""

    def reset(self) -> None:
        """Reset any stateful internal filters or buffers before an episode."""
        ...

    def act(self, obs: FleetObservation) -> DispatchAction:
        """Compute an integer origin-destination dispatch action from ``obs``."""
        ...


@runtime_checkable
class Stage1Planner(Protocol):
    """Stage 1 online forecasting, trust gating, and ACI target planner."""

    def reset(self) -> None:
        """Reset per-zone forecasters, trust gates, and ACI buffers."""
        ...

    def plan(self, obs: FleetObservation) -> Stage1Output:
        """Update online models with ``obs`` and emit continuous zone targets."""
        ...


@runtime_checkable
class Stage2Dispatcher(Protocol):
    """Stage 2 integer fleet dispatcher (e.g., OR-Tools min-cost flow)."""

    def dispatch(
        self, obs: FleetObservation, continuous_targets: np.ndarray
    ) -> DispatchAction:
        """Convert continuous zone targets into a feasible integer ``DispatchAction``."""
        ...

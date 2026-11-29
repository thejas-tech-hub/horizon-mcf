"""Seeded Poisson demand scenarios for the fleet simulator."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from horizon_mcf.contracts import DemandGenerator


DemandScenario = Literal["stable", "shock", "drift", "shock_in_drift", "false_alarm"]


class PoissonDemandGenerator(DemandGenerator):
    """Sample one Poisson count per zone from the configured scenario rates.

    Drift ramps linearly from the baseline at step 0 to 130% at step 1,000
    and then holds. Shock scenarios multiply the selected zones' current
    rates by five from ``shock_step`` onward. In ``false_alarm`` the increase
    lasts one step.
    Observation noise is additive Gaussian noise clipped at zero and uses its
    own random stream so it does not change the underlying demand trajectory.
    """

    def __init__(
        self,
        base_rates: ArrayLike,
        *,
        scenario: DemandScenario = "stable",
        shock_step: int = 500,
        shock_zones: Sequence[int] = (0,),
        observation_noise_std: float = 0.0,
        seed: int | None = None,
    ) -> None:
        self._base_rates = np.array(base_rates, dtype=np.float64, copy=True)
        if self._base_rates.ndim != 1 or not self._base_rates.size:
            raise ValueError("base_rates must be a non-empty one-dimensional vector")
        if not np.all(np.isfinite(self._base_rates)) or np.any(self._base_rates < 0):
            raise ValueError("base_rates must contain finite non-negative values")
        if scenario not in ("stable", "shock", "drift", "shock_in_drift", "false_alarm"):
            raise ValueError(f"Unknown demand scenario: {scenario!r}")
        if not _is_nonnegative_step(shock_step):
            raise ValueError("shock_step must be a non-negative integer")
        self._shock_zones = tuple(shock_zones)
        if not self._shock_zones or any(
            not _is_nonnegative_step(zone) or zone >= self._base_rates.size
            for zone in self._shock_zones
        ):
            raise ValueError("shock_zones must contain at least one valid zone index")
        if not np.isfinite(observation_noise_std) or observation_noise_std < 0:
            raise ValueError("observation_noise_std must be finite and non-negative")

        self.scenario = scenario
        self.shock_step = shock_step
        self.observation_noise_std = observation_noise_std
        self.reset(seed)

    def reset(self, seed: int | None) -> None:
        """Restart demand and measurement noise from the given seed."""
        self._rng = np.random.default_rng(seed)
        self._noise_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0,)))

    def sample(self, step: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the true and observed demand vectors for a simulation step."""
        if not _is_nonnegative_step(step):
            raise ValueError("step must be a non-negative integer")

        rates = self._base_rates.copy()
        if self.scenario in ("drift", "shock_in_drift"):
            rates *= 1.0 + 0.30 * (min(step, 1_000) / 1_000)
        persistent_shock = self.scenario in ("shock", "shock_in_drift") and step >= self.shock_step
        one_step_spike = self.scenario == "false_alarm" and step == self.shock_step
        if persistent_shock or one_step_spike:
            rates[list(self._shock_zones)] *= 5.0

        true_demand = self._rng.poisson(rates).astype(np.float64)
        observed_demand = true_demand.copy()
        if self.observation_noise_std > 0.0:
            observed_demand += self._noise_rng.normal(
                scale=self.observation_noise_std, size=true_demand.shape
            )
            np.maximum(observed_demand, 0.0, out=observed_demand)
        return true_demand, observed_demand


def _is_nonnegative_step(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value >= 0

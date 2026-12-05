"""Stateless allocation policies for the fleet simulator."""

from __future__ import annotations

from heapq import heapify, heapreplace

import numpy as np

from horizon_mcf.allocator.fairness import compute_fair_integer_targets
from horizon_mcf.allocator.mcf import MinCostFlowDispatcher
from horizon_mcf.contracts import BaseAllocator, DispatchAction, FleetObservation

__all__ = ["ProportionalGreedyAllocator", "ProportionalMCFAllocator", "MaxMinFairShareAllocator"]


class ProportionalGreedyAllocator(BaseAllocator):
    """Split the idle fleet in proportion to each zone's observed workload.

    For workload ``d[i] = queues[i] + observed_demand[i]`` and ``V`` idle
    vehicles, the fractional target is ``V * d[i] / sum(d)``. Largest-remainder
    rounding assigns whole vehicles, preferring the larger raw target and then
    the lower zone index when remainders tie. Equal vehicle capacity across
    zones cancels out in the shares. This policy targets the idle fleet using
    current workload alone, so already dispatched vehicles and service
    saturation do not change its shares.
    """

    def reset(self) -> None:
        """Start an episode with no policy state to reset."""

    def act(self, obs: FleetObservation) -> DispatchAction:
        load = obs.queues + obs.observed_demand
        if not load.any():
            return _greedy_dispatch(obs, np.zeros_like(obs.idle_vehicles))

        targets = compute_fair_integer_targets(obs, load, epsilon=0.0)
        return _greedy_dispatch(obs, targets)


class ProportionalMCFAllocator(BaseAllocator):
    """Route the same proportional workload targets with the Stage 2 optimizer."""

    def __init__(self) -> None:
        self._dispatcher = MinCostFlowDispatcher(epsilon=0.0)

    def reset(self) -> None:
        """Start an episode with no policy state to reset."""

    def act(self, obs: FleetObservation) -> DispatchAction:
        load = obs.queues + obs.observed_demand
        return self._dispatcher.dispatch(obs, load)


class MaxMinFairShareAllocator(BaseAllocator):
    """Maximize the worst estimated fulfilment ratio over zones with work.

    Let ``d[i] = queues[i] + observed_demand[i]``, ``c`` be vehicle capacity,
    ``a[i]`` be committed arrivals by the longest nominal trip time, and
    ``x[i]`` be the idle vehicles assigned to a zone. The estimated ratio is
    ``min(1, c * (a[i] + x[i]) / d[i])`` for ``d[i] > 0``. The ``x[i]`` are
    non-negative integers whose sum is bounded by the idle fleet. Integer
    water-filling raises the lowest ratio one vehicle at a time. Each such
    vehicle is needed to exceed that ratio, so the final minimum is optimal
    for this static model. Ties prefer the higher resulting ratio, then
    keeping a local vehicle, then the lower zone index. Once every zone with
    work is covered, excess idle vehicles stay where they are.

    The estimate assumes current workload is representative at the time
    vehicles become available. A single nominal arrival horizon ignores
    differences in arrival times within that horizon, random transit delays,
    and changes in workload while vehicles travel. The estimate describes
    service capacity after relocation.
    """

    def reset(self) -> None:
        """Start an episode with no policy state to reset."""

    def act(self, obs: FleetObservation) -> DispatchAction:
        load = obs.queues + obs.observed_demand
        targets = np.zeros_like(obs.idle_vehicles)
        idle_total = int(obs.idle_vehicles.sum())
        if not idle_total or not load.any():
            return _greedy_dispatch(obs, targets)

        arrivals = obs.arriving_within(int(obs.transit_matrix.max()))
        capacity = float(obs.capacity_c)

        def priority(zone: int) -> tuple[float, float, bool, int]:
            target = int(targets[zone])
            vehicles = int(arrivals[zone]) + target
            pending = float(load[zone])
            ratio = min(1.0, capacity * vehicles / pending)
            next_ratio = min(1.0, capacity * (vehicles + 1) / pending)
            requires_move = target >= int(obs.idle_vehicles[zone])
            return ratio, -next_ratio, requires_move, zone

        zones = [priority(int(zone)) for zone in np.flatnonzero(load)]
        heapify(zones)
        for _ in range(idle_total):
            ratio, _, _, zone = zones[0]
            if ratio >= 1.0:
                break
            targets[zone] += 1
            heapreplace(zones, priority(zone))

        return _greedy_dispatch(obs, targets)


def _greedy_dispatch(obs: FleetObservation, targets: np.ndarray) -> DispatchAction:
    """Meet zone targets using the shortest available direct routes first.

    Keep vehicles locally up to each target. Sort surplus-to-deficit routes
    by nominal travel time, origin index, then destination index. Taking the
    shortest route at each choice can leave longer routes for later pairings,
    so total travel time may exceed the transportation optimum.
    """
    stay = np.minimum(obs.idle_vehicles, targets)
    surplus = obs.idle_vehicles - stay
    deficit = targets - stay
    flows = np.diag(stay)

    origins = np.flatnonzero(surplus)
    destinations = np.flatnonzero(deficit)
    routes = sorted(
        (obs.transit_matrix[origin, dest], origin, dest)
        for origin in origins
        for dest in destinations
    )
    for _, origin, dest in routes:
        count = min(surplus[origin], deficit[dest])
        flows[origin, dest] = count
        surplus[origin] -= count
        deficit[dest] -= count

    flows[np.diag_indices_from(flows)] += surplus
    action = DispatchAction(flows)
    action.validate_against(obs)
    return action

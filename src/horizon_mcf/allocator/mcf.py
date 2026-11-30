"""Stage 2 static-step transportation min-cost-flow dispatcher (OR-Tools)."""

from __future__ import annotations

import time

import numpy as np
from ortools.graph.python import min_cost_flow

from horizon_mcf.allocator.fairness import compute_fair_integer_targets
from horizon_mcf.contracts import DispatchAction, FleetObservation

__all__ = ["MinCostFlowDispatcher"]


class MinCostFlowDispatcher:
    """Routes idle vehicles to fairness-blended integer zone targets at minimum travel time.

    Implements the ``Stage2Dispatcher`` protocol. Solves a bipartite
    transportation problem: origins supply ``idle_vehicles[u]``, destinations
    demand ``int_targets[v]``, and arc cost is ``transit_matrix[u, v]`` (0 on
    the diagonal, so staying in place is free).
    """

    def __init__(self, epsilon: float = 0.2) -> None:
        self.epsilon = epsilon

    def dispatch(
        self, obs: FleetObservation, continuous_targets: np.ndarray
    ) -> DispatchAction:
        start = time.perf_counter()
        n = int(obs.num_zones)
        v_idle = int(obs.idle_vehicles.sum())

        # Fast path 1: nothing to move.
        if v_idle == 0:
            return self._finish(
                np.zeros((n, n), dtype=np.int64), start, obs
            )

        targets = np.asarray(continuous_targets, dtype=np.float64)

        # Fast path 2: no signal at all -> stay in place, no zero-value trips.
        if float(targets.sum()) == 0.0 and float((obs.queues + obs.observed_demand).sum()) == 0.0:
            return self._finish(np.diag(obs.idle_vehicles).astype(np.int64), start, obs)

        int_targets = compute_fair_integer_targets(obs, targets, epsilon=self.epsilon)

        mcf = min_cost_flow.SimpleMinCostFlow()
        arc_ids: dict[tuple[int, int], int] = {}
        for u in range(n):
            cap = int(obs.idle_vehicles[u])
            for v in range(n):
                arc_ids[(u, v)] = int(
                    mcf.add_arc_with_capacity_and_unit_cost(
                        u, n + v, cap, int(obs.transit_matrix[u, v])
                    )
                )
        for u in range(n):
            mcf.set_node_supply(u, int(obs.idle_vehicles[u]))
        for v in range(n):
            mcf.set_node_supply(n + v, -int(int_targets[v]))

        status = mcf.solve()
        if status != mcf.OPTIMAL:
            raise RuntimeError(f"MCF failed with status {status}")

        flows = np.zeros((n, n), dtype=np.int64)
        for (u, v), arc in arc_ids.items():
            flows[u, v] = int(mcf.flow(arc))

        return self._finish(flows, start, obs)

    @staticmethod
    def _finish(flows: np.ndarray, start: float, obs: FleetObservation) -> DispatchAction:
        latency_ms = (time.perf_counter() - start) * 1000.0
        action = DispatchAction(flows=flows, solver_latency_ms=latency_ms)
        action.validate_against(obs)
        return action

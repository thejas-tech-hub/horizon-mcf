"""Unit tests for the Stage 2 fairness rounding and min-cost-flow dispatcher."""

from __future__ import annotations

import statistics

import numpy as np
import pytest

from horizon_mcf.allocator.fairness import compute_fair_integer_targets
from horizon_mcf.allocator.mcf import MinCostFlowDispatcher
from horizon_mcf.contracts import FleetObservation, Stage2Dispatcher


def _obs(
    idle: list[int],
    *,
    queues: list[float] | None = None,
    demand: list[float] | None = None,
    transit: np.ndarray | None = None,
) -> FleetObservation:
    n = len(idle)
    if transit is None:
        transit = np.ones((n, n), dtype=np.int64)
        np.fill_diagonal(transit, 0)
    return FleetObservation(
        step=0,
        num_zones=n,
        total_vehicles=int(sum(idle)),
        capacity_c=4.0,
        observed_demand=np.array(demand if demand is not None else [0.0] * n),
        queues=np.array(queues if queues is not None else [0.0] * n),
        idle_vehicles=np.array(idle, dtype=np.int64),
        in_transit=(),
        transit_matrix=transit,
    )


def _cost(flows: np.ndarray, obs: FleetObservation) -> int:
    return int((flows * obs.transit_matrix).sum())


class TestFairIntegerTargets:
    def test_sum_conservation_and_dtype(self) -> None:
        obs = _obs([7, 5, 3, 1], demand=[3.0, 9.0, 1.0, 4.0], queues=[0.0, 2.0, 5.0, 1.0])
        out = compute_fair_integer_targets(obs, np.array([1.3, 7.1, 0.4, 2.2]))
        assert out.dtype == np.int64
        assert out.shape == (4,)
        assert int(out.sum()) == 16
        assert np.all(out >= 0)

    def test_deterministic_tie_break_lowest_index_first(self) -> None:
        obs = _obs([1, 0, 0])
        out = compute_fair_integer_targets(obs, np.array([1.0, 1.0, 1.0]))
        assert out.tolist() == [1, 0, 0]

        obs2 = _obs([2, 0, 0])
        out2 = compute_fair_integer_targets(obs2, np.array([1.0, 1.0, 1.0]))
        assert out2.tolist() == [1, 1, 0]
        again = compute_fair_integer_targets(obs2, np.array([1.0, 1.0, 1.0]))
        assert np.array_equal(out2, again)

    def test_zero_idle_returns_zeros(self) -> None:
        obs = _obs([0, 0, 0], demand=[5.0, 1.0, 1.0])
        out = compute_fair_integer_targets(obs, np.array([1.0, 2.0, 3.0]))
        assert out.tolist() == [0, 0, 0]
        assert out.dtype == np.int64

    def test_zero_targets_fall_back_to_demand_share(self) -> None:
        obs = _obs([4, 0], demand=[3.0, 1.0])
        out = compute_fair_integer_targets(obs, np.zeros(2))
        assert out.tolist() == [3, 1]

    def test_zero_targets_and_zero_load_is_uniform(self) -> None:
        obs = _obs([4, 0])
        out = compute_fair_integer_targets(obs, np.zeros(2))
        assert out.tolist() == [2, 2]

    def test_epsilon_pulls_zero_target_zone_upward(self) -> None:
        obs = _obs([10, 0, 0], demand=[0.0, 0.0, 10.0])
        targets = np.array([5.0, 5.0, 0.0])
        no_fair = compute_fair_integer_targets(obs, targets, epsilon=0.0)
        fair = compute_fair_integer_targets(obs, targets, epsilon=0.2)
        assert no_fair.tolist() == [5, 5, 0]
        assert fair.tolist() == [4, 4, 2]  # shares 0.4 / 0.4 / 0.2 of 10

    @pytest.mark.parametrize("eps", [-0.1, 1.1, float("nan")])
    def test_invalid_epsilon_raises(self, eps: float) -> None:
        with pytest.raises(ValueError, match="epsilon"):
            compute_fair_integer_targets(_obs([1, 1]), np.ones(2), epsilon=eps)

    @pytest.mark.parametrize(
        "bad",
        [np.ones(3), np.array([1.0, -1.0]), np.array([1.0, np.nan]), np.array([np.inf, 1.0])],
    )
    def test_invalid_targets_raise(self, bad: np.ndarray) -> None:
        with pytest.raises(ValueError, match="continuous_targets"):
            compute_fair_integer_targets(_obs([1, 1]), bad)


class TestMinCostFlowDispatcher:
    def test_hand_worked_three_zone_optimum(self) -> None:
        transit = np.array([[0, 1, 4], [1, 0, 2], [4, 2, 0]], dtype=np.int64)
        obs = _obs([3, 3, 0], transit=transit)
        targets = np.array([0.0, 2.0, 4.0])

        disp = MinCostFlowDispatcher(epsilon=0.0)
        action = disp.dispatch(obs, targets)
        int_targets = compute_fair_integer_targets(obs, targets, epsilon=0.0)

        assert int_targets.tolist() == [0, 2, 4]
        assert np.array_equal(action.flows.sum(axis=1), obs.idle_vehicles)
        assert np.array_equal(action.flows.sum(axis=0), int_targets)
        assert action.flows.tolist() == [[0, 2, 1], [0, 0, 3], [0, 0, 0]]
        assert _cost(action.flows, obs) == 12

        # A naive alternative (zone 0 sends 3 to zone 2, zone 1 splits) costs 14.
        naive = np.array([[0, 0, 3], [0, 2, 1], [0, 0, 0]], dtype=np.int64)
        assert np.array_equal(naive.sum(axis=0), int_targets)
        assert _cost(naive, obs) == 14 > _cost(action.flows, obs)

    def test_zero_demand_zero_target_stays_in_place(self) -> None:
        obs = _obs([3, 2, 1])
        action = MinCostFlowDispatcher().dispatch(obs, np.zeros(3))
        assert np.array_equal(action.flows, np.diag([3, 2, 1]))
        assert _cost(action.flows, obs) == 0

    def test_zero_idle_returns_zero_flows(self) -> None:
        obs = _obs([0, 0, 0], demand=[1.0, 1.0, 1.0])
        action = MinCostFlowDispatcher().dispatch(obs, np.ones(3))
        assert not action.flows.any()
        assert action.solver_latency_ms >= 0.0

    def test_extreme_imbalance_all_supply_in_one_zone(self) -> None:
        n = 10
        rng = np.random.default_rng(0)
        transit = rng.integers(1, 5, size=(n, n)).astype(np.int64)
        np.fill_diagonal(transit, 0)
        idle = [60] + [0] * (n - 1)
        obs = _obs(idle, transit=transit)
        targets = np.ones(n)

        action = MinCostFlowDispatcher(epsilon=0.2).dispatch(obs, targets)
        int_targets = compute_fair_integer_targets(obs, targets, epsilon=0.2)

        assert int(int_targets.sum()) == 60
        assert np.array_equal(action.flows.sum(axis=1), obs.idle_vehicles)
        assert np.array_equal(action.flows.sum(axis=0), int_targets)
        assert np.all(action.flows[1:] == 0)

    def test_protocol_compliance(self) -> None:
        assert isinstance(MinCostFlowDispatcher(), Stage2Dispatcher)

    def test_latency_10_zones_60_vehicles(self) -> None:
        n = 10
        rng = np.random.default_rng(1)
        transit = rng.integers(1, 5, size=(n, n)).astype(np.int64)
        np.fill_diagonal(transit, 0)
        obs = _obs(
            [6] * n,
            demand=rng.uniform(0, 20, n).tolist(),
            queues=rng.uniform(0, 5, n).tolist(),
            transit=transit,
        )
        targets = rng.uniform(0, 10, n)
        disp = MinCostFlowDispatcher()
        disp.dispatch(obs, targets)  # warm-up
        latencies = [disp.dispatch(obs, targets).solver_latency_ms for _ in range(20)]
        assert statistics.median(latencies) < 10.0

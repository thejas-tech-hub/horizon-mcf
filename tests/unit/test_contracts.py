"""Unit tests for immutable data contracts and protocol interfaces."""

from __future__ import annotations

import numpy as np
import pytest

from horizon_mcf.contracts import (
    BaseAllocator,
    DemandGenerator,
    DispatchAction,
    FleetObservation,
    FleetState,
    Stage1Output,
    Stage1Planner,
    Stage2Dispatcher,
    StepMetrics,
    TransitBatch,
    ZoneGateSnapshot,
)


def _make_valid_observation(
    *,
    step: int = 3,
    num_zones: int = 3,
    total_vehicles: int = 12,
    capacity_c: float = 4.0,
    observed_demand: np.ndarray | list[float] | None = None,
    queues: np.ndarray | list[float] | None = None,
    idle_vehicles: np.ndarray | list[int] | None = None,
    in_transit: tuple[TransitBatch, ...] | None = None,
    transit_matrix: np.ndarray | list[list[int]] | None = None,
) -> FleetObservation:
    if observed_demand is None:
        observed_demand = np.array([10.0, 5.5, 0.0], dtype=np.float64)
    if queues is None:
        queues = np.array([2.0, 0.0, 1.5], dtype=np.float64)
    if idle_vehicles is None:
        idle_vehicles = np.array([4, 3, 2], dtype=np.int64)
    if in_transit is None:
        in_transit = (
            TransitBatch(origin=0, dest=2, count=2, eta=1),
            TransitBatch(origin=1, dest=0, count=1, eta=3),
        )
    if transit_matrix is None:
        transit_matrix = np.array(
            [
                [0, 1, 2],
                [1, 0, 3],
                [2, 3, 0],
            ],
            dtype=np.int64,
        )
    return FleetObservation(
        step=step,
        num_zones=num_zones,
        total_vehicles=total_vehicles,
        capacity_c=capacity_c,
        observed_demand=observed_demand,
        queues=queues,
        idle_vehicles=idle_vehicles,
        in_transit=in_transit,
        transit_matrix=transit_matrix,
    )


def _make_valid_snapshot(zone_id: int = 0, h_max: int = 5) -> ZoneGateSnapshot:
    return ZoneGateSnapshot(
        zone_id=zone_id,
        forecasts=np.linspace(5.0, 9.0, h_max),
        trusted_leads=np.array([True, True, True, False, False][:h_max]),
        trusted_horizon=min(3, h_max),
        window_frozen=False,
        steps_frozen=0,
        normalized_errors=np.full(h_max, 0.2),
        thresholds=np.full(h_max, 0.5),
        aci_buffer=1.25,
        continuous_target=4.5,
    )


class TestValidContracts:
    def test_valid_observation_state_and_action_pass_validation(self) -> None:
        obs = _make_valid_observation()
        obs.validate_invariants()

        assert obs.observed_demand.dtype == np.float64
        assert obs.queues.dtype == np.float64
        assert obs.idle_vehicles.dtype == np.int64
        assert obs.transit_matrix.dtype == np.int64

        state = FleetState(observation=obs, true_demand=np.array([11.0, 5.0, 0.5]))
        state.validate_invariants()
        assert state.true_demand.dtype == np.float64

        flows = np.array(
            [
                [3, 1, 0],
                [0, 2, 1],
                [0, 0, 2],
            ],
            dtype=np.int64,
        )
        action = DispatchAction(flows=flows, solver_latency_ms=1.2)
        action.validate_against(obs)
        assert action.flows.dtype == np.int64

    def test_stage1_output_and_step_metrics_construct_cleanly(self) -> None:
        snaps = tuple(_make_valid_snapshot(zone_id=z) for z in range(3))
        out = Stage1Output(
            zone_snapshots=snaps,
            continuous_targets=np.array([4.0, 3.0, 2.0]),
            trusted_horizons=np.array([3, 2, 0]),
        )
        assert out.continuous_targets.dtype == np.float64
        assert out.trusted_horizons.dtype == np.int64
        assert len(out.zone_snapshots) == 3

        metrics = StepMetrics(
            step=0,
            requests_arrived=20.0,
            requests_served=18.0,
            fulfilment_rate=0.9,
            total_queue=2.0,
            jains_index=0.95,
            mean_trusted_horizon=2.5,
            decision_latency_ms=3.1,
        )
        assert metrics.fulfilment_rate == pytest.approx(0.9)


class TestTransitBatchValidation:
    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"origin": -1, "dest": 1, "count": 1, "eta": 1}, "origin"),
            ({"origin": 0, "dest": -2, "count": 1, "eta": 1}, "dest"),
            ({"origin": 0, "dest": 1, "count": 0, "eta": 1}, "count"),
            ({"origin": 0, "dest": 1, "count": -3, "eta": 1}, "count"),
            ({"origin": 0, "dest": 1, "count": 2, "eta": 0}, "eta"),
            ({"origin": 0, "dest": 1, "count": 2, "eta": -1}, "eta"),
        ],
    )
    def test_invalid_transit_batch_raises(self, kwargs: dict[str, int], match: str) -> None:
        with pytest.raises(ValueError, match=match):
            TransitBatch(**kwargs)


class TestObservationAndStateInvariants:
    def test_leaked_vehicle_raises(self) -> None:
        # idle (9) + in_transit (3) = 12 != 13
        obs = _make_valid_observation(total_vehicles=13)
        with pytest.raises(ValueError, match="Vehicle conservation"):
            obs.validate_invariants()

    def test_extra_vehicle_raises(self) -> None:
        # idle (9) + in_transit (3) = 12 != 11
        obs = _make_valid_observation(total_vehicles=11)
        with pytest.raises(ValueError, match="Vehicle conservation"):
            obs.validate_invariants()

    def test_negative_queue_raises(self) -> None:
        obs = _make_valid_observation(queues=np.array([1.0, -0.1, 0.0]))
        with pytest.raises(ValueError, match="queues"):
            obs.validate_invariants()

    def test_negative_observed_demand_raises(self) -> None:
        obs = _make_valid_observation(observed_demand=np.array([-1.0, 2.0, 3.0]))
        with pytest.raises(ValueError, match="observed_demand"):
            obs.validate_invariants()

    def test_negative_true_demand_raises(self) -> None:
        obs = _make_valid_observation()
        state = FleetState(observation=obs, true_demand=np.array([1.0, -2.0, 0.0]))
        with pytest.raises(ValueError, match="true_demand"):
            state.validate_invariants()

    def test_invalid_transit_destination_raises(self) -> None:
        obs = _make_valid_observation(
            in_transit=(TransitBatch(origin=0, dest=3, count=3, eta=1),)
        )
        with pytest.raises(ValueError, match="dest"):
            obs.validate_invariants()

    def test_invalid_transit_origin_raises(self) -> None:
        obs = _make_valid_observation(
            in_transit=(TransitBatch(origin=5, dest=1, count=3, eta=1),)
        )
        with pytest.raises(ValueError, match="origin"):
            obs.validate_invariants()

    def test_nonzero_transit_matrix_diagonal_raises(self) -> None:
        bad_matrix = np.array(
            [
                [1, 1, 2],
                [1, 0, 3],
                [2, 3, 0],
            ],
            dtype=np.int64,
        )
        obs = _make_valid_observation(transit_matrix=bad_matrix)
        with pytest.raises(ValueError, match="zero diagonal"):
            obs.validate_invariants()

    def test_negative_transit_matrix_entry_raises(self) -> None:
        bad_matrix = np.array(
            [
                [0, -1, 2],
                [1, 0, 3],
                [2, 3, 0],
            ],
            dtype=np.int64,
        )
        obs = _make_valid_observation(transit_matrix=bad_matrix)
        with pytest.raises(ValueError, match="non-negative"):
            obs.validate_invariants()

    def test_non_positive_capacity_raises(self) -> None:
        obs = _make_valid_observation(capacity_c=0.0)
        with pytest.raises(ValueError, match="capacity_c"):
            obs.validate_invariants()

    def test_wrong_array_shape_raises(self) -> None:
        obs = _make_valid_observation(queues=np.array([1.0, 2.0]))
        with pytest.raises(ValueError, match="shape"):
            obs.validate_invariants()


class TestReadOnlyAndIsolation:
    def test_arrays_are_read_only(self) -> None:
        obs = _make_valid_observation()
        state = FleetState(observation=obs, true_demand=np.array([5.0, 4.0, 3.0]))
        action = DispatchAction(flows=np.diag(obs.idle_vehicles))
        snap = _make_valid_snapshot()
        stage1 = Stage1Output(
            zone_snapshots=(snap,),
            continuous_targets=np.array([4.5]),
            trusted_horizons=np.array([3]),
        )

        with pytest.raises(ValueError, match="read-only"):
            obs.idle_vehicles[0] = 999
        with pytest.raises(ValueError, match="read-only"):
            obs.observed_demand[0] = 999.0
        with pytest.raises(ValueError, match="read-only"):
            obs.queues[0] = 999.0
        with pytest.raises(ValueError, match="read-only"):
            obs.transit_matrix[0, 1] = 99
        with pytest.raises(ValueError, match="read-only"):
            state.true_demand[0] = 999.0
        with pytest.raises(ValueError, match="read-only"):
            action.flows[0, 0] = 999
        with pytest.raises(ValueError, match="read-only"):
            snap.forecasts[0] = 999.0
        with pytest.raises(ValueError, match="read-only"):
            stage1.continuous_targets[0] = 999.0

    def test_mutating_caller_buffer_does_not_mutate_observation(self) -> None:
        idle = np.array([4, 3, 2], dtype=np.int64)
        obs = _make_valid_observation(idle_vehicles=idle)
        idle[0] = 999
        assert obs.idle_vehicles[0] == 4

    def test_to_observation_hides_true_demand(self) -> None:
        obs_in = _make_valid_observation(observed_demand=np.array([8.0, 4.0, 1.0]))
        state = FleetState(observation=obs_in, true_demand=np.array([10.0, 3.5, 2.0]))
        obs_out = state.to_observation()

        assert np.allclose(obs_out.observed_demand, [8.0, 4.0, 1.0])
        assert not hasattr(obs_out, "true_demand")


class TestArrivingWithin:
    def test_arriving_within_filters_by_eta_and_sums_destinations(self) -> None:
        batches = (
            TransitBatch(origin=0, dest=1, count=2, eta=1),
            TransitBatch(origin=2, dest=1, count=3, eta=2),
            TransitBatch(origin=0, dest=2, count=4, eta=2),
            TransitBatch(origin=1, dest=0, count=5, eta=4),
        )
        obs = _make_valid_observation(
            idle_vehicles=np.array([1, 1, 1], dtype=np.int64),
            in_transit=batches,
            total_vehicles=17,
        )
        obs.validate_invariants()

        assert np.array_equal(obs.arriving_within(0), np.array([0, 0, 0], dtype=np.int64))
        assert np.array_equal(obs.arriving_within(1), np.array([0, 2, 0], dtype=np.int64))
        assert np.array_equal(obs.arriving_within(2), np.array([0, 5, 4], dtype=np.int64))
        assert np.array_equal(obs.arriving_within(3), np.array([0, 5, 4], dtype=np.int64))
        assert np.array_equal(obs.arriving_within(4), np.array([5, 5, 4], dtype=np.int64))
        assert obs.arriving_within(2).dtype == np.int64

    def test_arriving_within_negative_horizon_raises(self) -> None:
        obs = _make_valid_observation()
        with pytest.raises(ValueError, match="horizon"):
            obs.arriving_within(-1)


class TestDispatchActionValidation:
    def test_rejects_over_dispatch(self) -> None:
        obs = _make_valid_observation(idle_vehicles=np.array([4, 3, 2], dtype=np.int64))
        flows = np.array(
            [
                [4, 1, 0],  # row sum = 5 > 4
                [0, 3, 0],
                [0, 0, 2],
            ],
            dtype=np.int64,
        )
        with pytest.raises(ValueError, match="row sums"):
            DispatchAction(flows=flows).validate_against(obs)

    def test_rejects_under_dispatch(self) -> None:
        obs = _make_valid_observation(idle_vehicles=np.array([4, 3, 2], dtype=np.int64))
        flows = np.array(
            [
                [3, 0, 0],  # row sum = 3 < 4
                [0, 3, 0],
                [0, 0, 2],
            ],
            dtype=np.int64,
        )
        with pytest.raises(ValueError, match="row sums"):
            DispatchAction(flows=flows).validate_against(obs)

    def test_rejects_negative_flows(self) -> None:
        obs = _make_valid_observation(idle_vehicles=np.array([4, 3, 2], dtype=np.int64))
        flows = np.array(
            [
                [5, -1, 0],  # row sum = 4, but negative entry
                [0, 3, 0],
                [0, 0, 2],
            ],
            dtype=np.int64,
        )
        with pytest.raises(ValueError, match="non-negative"):
            DispatchAction(flows=flows).validate_against(obs)

    def test_rejects_wrong_shape(self) -> None:
        obs = _make_valid_observation(idle_vehicles=np.array([4, 3, 2], dtype=np.int64))
        flows = np.array([[4, 0], [0, 3]], dtype=np.int64)
        with pytest.raises(ValueError, match="shape"):
            DispatchAction(flows=flows).validate_against(obs)

    def test_rejects_non_integer_dtype(self) -> None:
        obs = _make_valid_observation(idle_vehicles=np.array([4, 3, 2], dtype=np.int64))
        flows = np.array(
            [
                [4.0, 0.0, 0.0],
                [0.0, 3.0, 0.0],
                [0.0, 0.0, 2.0],
            ],
            dtype=np.float64,
        )
        with pytest.raises(ValueError, match="integer dtype"):
            DispatchAction(flows=flows).validate_against(obs)


class TestProtocols:
    def test_runtime_checkable_protocols(self) -> None:
        class MockDemandGenerator:
            def reset(self, seed: int) -> None:
                self._seed = seed

            def sample(self, step: int) -> tuple[np.ndarray, np.ndarray]:
                vec = np.zeros(3, dtype=np.float64)
                return vec, vec

        class MockAllocator:
            def reset(self) -> None:
                pass

            def act(self, obs: FleetObservation) -> DispatchAction:
                return DispatchAction(flows=np.diag(obs.idle_vehicles))

        class MockStage1Planner:
            def reset(self) -> None:
                pass

            def plan(self, obs: FleetObservation) -> Stage1Output:
                snaps = tuple(_make_valid_snapshot(zone_id=z) for z in range(obs.num_zones))
                return Stage1Output(
                    zone_snapshots=snaps,
                    continuous_targets=obs.idle_vehicles.astype(np.float64),
                    trusted_horizons=np.zeros(obs.num_zones, dtype=np.int64),
                )

        class MockStage2Dispatcher:
            def dispatch(
                self, obs: FleetObservation, continuous_targets: np.ndarray
            ) -> DispatchAction:
                return DispatchAction(flows=np.diag(obs.idle_vehicles))

        assert isinstance(MockDemandGenerator(), DemandGenerator)
        assert isinstance(MockAllocator(), BaseAllocator)
        assert isinstance(MockStage1Planner(), Stage1Planner)
        assert isinstance(MockStage2Dispatcher(), Stage2Dispatcher)

        assert not isinstance(object(), DemandGenerator)
        assert not isinstance(object(), BaseAllocator)
        assert not isinstance(object(), Stage1Planner)
        assert not isinstance(object(), Stage2Dispatcher)

"""Unit tests for the Streamlit-free dashboard session logic."""

from __future__ import annotations

import numpy as np
import pytest

from horizon_mcf.dashboard.session import BASELINE_CHOICES, LiveDemoSession


def test_paired_envs_observe_identical_demand() -> None:
    s = LiveDemoSession("shock_in_drift", "ProportionalGreedy", seed=42)
    s.step(30)
    s.inject_persistent_shock(zone=2, factor=5.0)
    s.step(10)
    s.inject_one_step_spike(zone=5, factor=4.0)
    s.step(10)
    assert len(s.history) == 50
    for rec in s.history:
        h, b = rec["horizon"], rec["baseline"]
        np.testing.assert_array_equal(h["true_demand"], b["true_demand"])
        np.testing.assert_array_equal(h["observed_demand"], b["observed_demand"])


def test_persistent_shock_raises_demand_and_contracts_horizon() -> None:
    s = LiveDemoSession("stable", "Fixed-H5", seed=42)
    s.step(40)  # past gate warm-up (warmup_steps + H_max = 25)
    assert s.current_step > s.warmup_steps
    assert s.history[-1]["horizon"]["trusted_horizons"][0] == s.h_max

    base = s.effective_rates(s.current_step)[0]
    ev = s.inject_persistent_shock(zone=0, factor=5.0)
    assert ev.start_step == s.current_step + 1
    s.step(3)

    by_step = {r["step"]: r for r in s.history}
    assert s.effective_rates(ev.start_step)[0] == pytest.approx(5.0 * base)
    assert s.effective_rates(ev.start_step + 50)[0] == pytest.approx(5.0 * base)
    assert s.effective_rates(ev.start_step)[1] == pytest.approx(base)
    for side in ("horizon", "baseline"):
        assert by_step[ev.start_step]["rates"][0] == pytest.approx(5.0 * base)
        assert by_step[ev.start_step][side]["true_demand"][0] > 2.0 * base
    # Gate contracts H_0 within two decisions of the first shocked observation.
    h0 = [int(by_step[t]["horizon"]["trusted_horizons"][0]) for t in (ev.start_step, ev.start_step + 1)]
    assert min(h0) < s.h_max


def test_one_step_spike_affects_exactly_one_step() -> None:
    s = LiveDemoSession("stable", "Fixed-H0", seed=7)
    s.step(30)
    base = s.effective_rates(s.current_step)
    ev = s.inject_one_step_spike(zone=0, factor=4.0)
    s.step(4)

    by_step = {r["step"]: r for r in s.history}
    np.testing.assert_allclose(by_step[ev.start_step - 1]["rates"], base)
    spiked = base.copy()
    spiked[0] *= 4.0
    np.testing.assert_allclose(by_step[ev.start_step]["rates"], spiked)
    np.testing.assert_allclose(by_step[ev.start_step + 1]["rates"], base)
    np.testing.assert_allclose(by_step[ev.start_step + 2]["rates"], base)


def _trace(s: LiveDemoSession) -> list:
    """Everything except wall-clock latency, which is never reproducible."""
    out = []
    for rec in s.history:
        row = [rec["step"], rec["rates"]]
        for side in s.SIDES:
            side_rec = rec[side]
            for k, v in side_rec.items():
                if k == "latency_ms":
                    continue
                if k == "gate" and v is not None:
                    row.extend(v.values())
                else:
                    row.append(v)
        out.append(row)
    return out


def _assert_same(a: list, b: list) -> None:
    assert len(a) == len(b)
    for ra, rb in zip(a, b):
        assert len(ra) == len(rb)
        for x, y in zip(ra, rb):
            if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
                np.testing.assert_array_equal(x, y)
            elif isinstance(x, float) and np.isnan(x):
                assert np.isnan(y)
            else:
                assert x == y


def test_reset_reproduces_identical_trace() -> None:
    s = LiveDemoSession("shock_in_drift", "CUSUMReset", seed=42)

    def run() -> list:
        s.step(25)
        s.inject_persistent_shock(zone=0, factor=5.0)
        s.step(10)
        s.inject_one_step_spike(zone=3, factor=4.0)
        s.step(10)
        return _trace(s)

    first = run()
    s.reset(seed=42)
    assert s.history == [] and s.events == ()
    second = run()
    _assert_same(first, second)


@pytest.mark.parametrize("baseline", list(BASELINE_CHOICES))
def test_all_baselines_run_and_conserve_vehicles(baseline: str) -> None:
    s = LiveDemoSession("shock_in_drift", baseline, seed=3)
    s.step(60)
    s.inject_persistent_shock(zone=1, factor=5.0)
    s.inject_one_step_spike(zone=6, factor=4.0)
    assert s.step(60) == 60
    total = s.spec.total_vehicles
    for rec in s.history:
        for side in s.SIDES:
            r = rec[side]
            assert int(r["idle"].sum()) + r["in_transit_total"] == total
            assert int(r["flows"].sum()) == int(r["idle"].sum())
    for side in s.SIDES:
        s.envs[side].observation.validate_invariants()
        kpi = s.summary(side)
        assert 0.0 <= kpi["fulfilment"] <= 1.0

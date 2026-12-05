"""Unit tests for Stage 1A (per-lead RLS) and Stage 1B (trust gate)."""

from __future__ import annotations

import numpy as np
import pytest

from horizon_mcf.forecasting.rls import N_FEATURES, MultiZoneRLSForecaster, PerLeadRLSForecaster
from horizon_mcf.forecasting.trust_gate import (
    MultiZoneTrustGate,
    ZoneTrustGate,
    _SortedRollingWindow,
)

H = 5
ACTUAL = 100.0


def forecasts_for(errors: np.ndarray) -> np.ndarray:
    """Matured forecasts f_h < ACTUAL such that |ACTUAL - f_h| / sqrt(f_h) == errors[h]."""
    e = np.asarray(errors, dtype=np.float64)
    root = (-e + np.sqrt(e**2 + 4.0 * ACTUAL)) / 2.0
    return root**2


def step(gate: ZoneTrustGate, errors: list[float] | np.ndarray):
    return gate.update(ACTUAL, forecasts_for(np.asarray(errors, dtype=np.float64)))


def calibrated_gate() -> tuple[ZoneTrustGate, float]:
    """Gate whose windows hold 300 errors in [0, 1]; returns (gate, lead threshold).

    Warm-up is filled with the max error first so no later calibration error exceeds P99.
    """
    gate = ZoneTrustGate(h_max=H)
    errs = np.concatenate([np.ones(gate.warmup_steps), np.linspace(0.0, 1.0, 300 - gate.warmup_steps)])
    for k, e in enumerate(errs):
        st = step(gate, [e] * H)
        # Trust is earned: untrusted until each window holds warmup_steps errors.
        assert st.trusted_horizon == (0 if k < gate.warmup_steps else H)
        assert not st.window_frozen
    thr = float(gate.thresholds()[0])
    assert 0.9 < thr <= 1.0
    return gate, thr


# --------------------------------------------------------------------------- RLS


def test_rls_lag_alignment_and_no_lookahead(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(1)
    demand = rng.uniform(5.0, 50.0, size=60)

    f = PerLeadRLSForecaster(h_max=H)
    calls: list[tuple[int, np.ndarray, float]] = []
    orig = f._rls_update
    monkeypatch.setattr(f, "_rls_update", lambda h_idx, x, y: (calls.append((h_idx, x.copy(), y)), orig(h_idx, x, y)))

    history = []  # (x_t, scale_t, forecasts_t) as emitted at step t
    for t, d in enumerate(demand):
        calls.clear()
        out = f.update(d)
        # (a) matured forecast for lead h is exactly the one emitted at t-h.
        for h in range(1, H + 1):
            if t - h >= 0:
                assert out.matured_forecasts[h - 1] == history[t - h][2][h - 1]
            else:
                assert np.isnan(out.matured_forecasts[h - 1])
        # (b) lead h learns from the stored x_{t-h} paired with actual_t.
        assert [c[0] for c in calls] == list(range(min(t, H)))
        for h_idx, x, y in calls:
            x_old, scale_old, _ = history[t - (h_idx + 1)]
            np.testing.assert_array_equal(x, x_old)
            assert y == pytest.approx(d / scale_old)
        x_t, scale_t, _ = f._buffer[-1]
        history.append((x_t.copy(), scale_t, out.forecasts.copy()))

    # Zero look-ahead: changing the future does not change past forecasts.
    a, b = PerLeadRLSForecaster(h_max=H), PerLeadRLSForecaster(h_max=H)
    future_b = demand.copy()
    future_b[40:] *= 7.0
    for t in range(40):
        np.testing.assert_array_equal(a.update(demand[t]).forecasts, b.update(future_b[t]).forecasts)


def test_rls_constant_level_and_drift() -> None:
    f = PerLeadRLSForecaster(h_max=H)
    for _ in range(500):
        out = f.update(40.0)
    np.testing.assert_allclose(out.forecasts, 40.0, rtol=1e-3)

    f = PerLeadRLSForecaster(h_max=H)
    n = 2000
    worst = 0.0
    for t in range(n):
        d = 50.0 * (1.0 + 0.3 * t / n)  # 30% linear drift
        out = f.update(d)
        if t > n // 2:
            worst = max(worst, float(np.max(np.abs(out.matured_forecasts - d) / d)))
    assert worst < 1e-3


def test_rls_covariance_bounded_over_5000_calm_steps_then_shock() -> None:
    max_trace = 1e4
    f = PerLeadRLSForecaster(h_max=H, max_trace=max_trace)
    for _ in range(5000):
        f.update(20.0)  # constant demand: 4 of 5 directions unexcited -> windup without the cap
    traces = [float(np.trace(p)) for p in f.covs]
    assert max(traces) <= max_trace * (1 + 1e-9)
    assert max(traces) > 1e3  # the cap is actually doing work here
    for p in f.covs:
        np.testing.assert_array_equal(p, p.T)
        assert np.all(np.diagonal(p) >= f.min_diag)

    for _ in range(500):
        out = f.update(100.0)  # 5x shock
        assert np.all(np.isfinite(out.forecasts)) and np.all(out.forecasts >= 0.0)
        assert np.all(np.isfinite(f.covs)) and np.all(np.isfinite(f.weights))
        assert max(float(np.trace(p)) for p in f.covs) <= max_trace * (1 + 1e-9)
    np.testing.assert_allclose(out.forecasts, 100.0, rtol=1e-2)


def test_rls_ema_alpha_validation() -> None:
    for bad in (0.0, -0.1, 1.5, float("nan")):
        with pytest.raises(ValueError):
            PerLeadRLSForecaster(ema_fast_alpha=bad)
        with pytest.raises(ValueError):
            PerLeadRLSForecaster(ema_slow_alpha=bad)
    PerLeadRLSForecaster(ema_fast_alpha=1.0, ema_slow_alpha=1.0)


def test_rls_diag_floor_survives_trace_scaling() -> None:
    # One huge and one tiny diagonal entry: the trace cap's uniform rescale would push
    # the tiny entry below min_diag unless the floor is applied after the rescale.
    f = PerLeadRLSForecaster(h_max=1, lam=1.0, min_diag=1e-3, max_trace=1.0)
    f.covs[0] = np.diag([100.0, 1e-3, 1e-3, 1e-3, 1e-3])
    f._rls_update(0, np.zeros(N_FEATURES), 0.0)  # x = 0: P unchanged before safeguards
    p = f.covs[0]
    assert np.all(np.diagonal(p) >= f.min_diag)
    assert float(np.trace(p)) <= f.max_trace + N_FEATURES * f.min_diag
    np.testing.assert_array_equal(p, p.T)


def test_rls_nonnegative_reset_and_validation() -> None:
    f = PerLeadRLSForecaster(h_max=H)
    seq = [50.0, 50.0, 0.0, 0.0, 0.0, 80.0, 0.0, 0.0]
    first = [f.update(d).forecasts for d in seq]
    assert all(np.all(fc >= 0.0) for fc in first)
    f.reset()
    second = [f.update(d).forecasts for d in seq]
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        f.update(-1.0)
    with pytest.raises(ValueError):
        f.update(float("nan"))

    multi = MultiZoneRLSForecaster(3)
    outs = multi.update(np.array([1.0, 2.0, 3.0]))
    assert len(outs) == 3 and outs[0].forecasts.shape == (5,)
    with pytest.raises(ValueError):
        multi.update(np.array([1.0, 2.0]))


# ---------------------------------------------------------------------- Trust gate


def test_warmup_untrusted_never_freezes_and_threshold_floor() -> None:
    gate = ZoneTrustGate(h_max=H)
    np.testing.assert_array_equal(gate.trusted, False)  # cold start: H = 0
    for _ in range(gate.warmup_steps):
        st = step(gate, [50.0] * H)  # huge errors during warm-up never trip or freeze
        assert st.trusted_horizon == 0
        assert not st.trusted_leads.any()
        assert not st.window_frozen and st.steps_frozen == 0
    zero = ZoneTrustGate(h_max=H)
    for _ in range(50):
        st = zero.update(10.0, np.full(H, 10.0))  # zero-variance demand
    np.testing.assert_array_equal(st.thresholds, 0.5)
    assert st.trusted_horizon == H


def test_cold_start_earns_trust_lead_by_lead() -> None:
    """Realistic cold start: lead h is first scored at step h, so H climbs 0 -> H_max."""
    gate = ZoneTrustGate(h_max=H)
    horizons = []
    for t in range(gate.warmup_steps + H + 5):
        fc = forecasts_for(np.full(H, 0.2))
        fc[t:] = np.nan  # leads h > t have no matured forecast yet
        st = gate.update(ACTUAL, fc)
        horizons.append(st.trusted_horizon)
        assert not st.window_frozen
    assert horizons[0] == 0
    assert horizons == sorted(horizons)  # monotone expansion, no unearned jump
    # Lead h has warmup_steps errors after step warmup_steps + h - 1 and is trusted at the next.
    w = gate.warmup_steps
    assert horizons[w] == 0
    assert [horizons[w + h] for h in range(1, H + 1)] == list(range(1, H + 1))
    assert horizons[-1] == H


def test_instant_3x_trip() -> None:
    gate, thr = calibrated_gate()
    st = step(gate, [3.5 * thr, 0.1, 0.1, 0.1, 0.1])
    assert not st.trusted_leads[0]
    assert st.trusted_horizon == 0
    assert st.window_frozen


def test_two_of_three_ignores_isolated_false_alarm() -> None:
    gate, thr = calibrated_gate()
    mid = 1.5 * thr
    good = [0.1] * H

    st = step(gate, [mid] + good[1:])  # isolated violation
    assert st.trusted_horizon == H and not st.window_frozen
    for _ in range(2):
        st = step(gate, good)
        assert st.trusted_horizon == H

    st = step(gate, [mid] + good[1:])  # v
    assert st.trusted_horizon == H
    step(gate, good)  # g
    step(gate, good)  # g -> first violation left the 3-step window
    st = step(gate, [mid] + good[1:])
    assert st.trusted_horizon == H

    st = step(gate, good)  # [v, g] in window
    st = step(gate, [mid] + good[1:])  # second violation within 3 steps
    assert not st.trusted_leads[0]
    assert st.trusted_horizon == 0
    assert st.window_frozen


def test_prefix_truncation() -> None:
    gate, thr = calibrated_gate()
    st = step(gate, [10 * thr, 0.1, 0.1, 0.1, 0.1])
    np.testing.assert_array_equal(st.trusted_leads, [False, True, True, True, True])
    assert st.trusted_horizon == 0

    gate, thr = calibrated_gate()
    st = step(gate, [0.1, 0.1, 10 * thr, 0.1, 0.1])
    assert st.trusted_horizon == 2


def test_window_frozen_during_sustained_shock() -> None:
    gate, _ = calibrated_gate()
    before = gate.thresholds()
    lengths = [len(w) for w in gate.windows]
    for _ in range(30):
        st = step(gate, [10.0] * H)
        assert st.window_frozen
        assert st.trusted_horizon == 0
        np.testing.assert_array_equal(st.thresholds, before)
    assert [len(w) for w in gate.windows] == lengths
    assert st.steps_frozen == 30


def test_recovery_after_8_good_steps_restores_horizon_lag_by_lag() -> None:
    gate, _ = calibrated_gate()
    for _ in range(10):
        step(gate, [10.0] * H)
    horizons, frozen = [], []
    for r in range(15):
        # Lead h's stale pre-recovery forecasts keep failing for h-1 more steps.
        errs = [10.0 if r < h - 1 else 0.1 for h in range(1, H + 1)]
        st = step(gate, errs)
        horizons.append(st.trusted_horizon)
        frozen.append(st.window_frozen)
    assert horizons[:6] == [0, 1, 2, 3, 4, 5]
    assert all(h == H for h in horizons[5:])
    # All leads good from r=4 on: the 8th consecutive good step is r=11.
    assert frozen[:11] == [True] * 11
    assert frozen[11:] == [False] * 4
    assert gate.steps_frozen == 0


def test_50_step_timeout_prevents_lockup() -> None:
    gate, _ = calibrated_gate()
    states = [step(gate, [10.0] * H) for _ in range(50)]
    assert all(s.window_frozen for s in states[:49])
    assert states[48].steps_frozen == 49
    assert not states[49].window_frozen and states[49].steps_frozen == 0

    # Errors stay elevated; the unfrozen windows absorb the new regime and trust returns.
    for _ in range(20):
        st = step(gate, [10.0] * H)
        assert not st.window_frozen
    assert st.trusted_horizon == H


def test_single_zone_5x_shock_trace() -> None:
    rng = np.random.default_rng(0)
    f, gate = PerLeadRLSForecaster(h_max=H), ZoneTrustGate(h_max=H)
    horizons = []
    for t in range(400):
        d = float(rng.poisson(20.0 if t < 100 else 100.0))
        out = f.update(d)
        horizons.append(gate.update(d, out.matured_forecasts).trusted_horizon)
    assert horizons[99] == H
    assert min(horizons[100:102]) == 0
    assert H in horizons[102:200]  # recovers once RLS adapts to the new level


def test_multizone_gate_shapes() -> None:
    g = MultiZoneTrustGate(2, h_max=H)
    assert g.warmup_steps == g.zones[0].warmup_steps == 20
    sts = g.update(np.array([10.0, 20.0]), np.full((2, H), np.nan))
    assert len(sts) == 2 and sts[1].trusted_horizon == 0  # nothing calibrated yet
    with pytest.raises(ValueError):
        g.update(np.array([10.0]), np.full((2, H), 1.0))


def test_sorted_rolling_window_matches_numpy_percentile() -> None:
    rng = np.random.default_rng(2026)
    percentiles = (0.0, 1.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0, 99.0, 100.0)

    # Edge lengths n = 1, 2, 300 and evictions well past maxlen=300 (including duplicates).
    win = _SortedRollingWindow(maxlen=300)
    stream = np.concatenate(
        [
            rng.normal(loc=5.0, scale=3.0, size=295),
            np.array([5.0, 5.0, 5.0, 1.0, 1.0]),
            rng.exponential(scale=4.0, size=350),
        ]
    )
    check_lengths = {1, 2, 3, 10, 50, 299, 300, 301, 450, len(stream)}
    for idx, val in enumerate(stream, start=1):
        win.append(float(val))
        if idx in check_lengths:
            ref = stream[max(0, idx - 300) : idx]
            assert len(win) == len(ref)
            for q in percentiles:
                assert win.percentile(q) == pytest.approx(float(np.percentile(ref, q)), abs=1e-12)
                assert win.quantile(q / 100.0) == pytest.approx(
                    float(np.quantile(ref, q / 100.0)), abs=1e-12
                )

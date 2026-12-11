"""Unit, FastAPI TestClient, and offline-compliance tests for the HORIZON-MCF Finals UI."""

from __future__ import annotations

import json
from pathlib import Path
import re

from fastapi.testclient import TestClient
import numpy as np
import pytest

from horizon_mcf.dashboard.evidence import clear_evidence_cache, load_finals_evidence
from horizon_mcf.dashboard.server import STATIC_DIR, create_app
from horizon_mcf.dashboard.session import (
    BASELINE_CHOICES,
    DEMO_PRESETS,
    SCENARIO_CHOICES,
    LiveDemoSession,
    _fleet_load_tone,
    _format_zone_ranges,
    _vans,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------ LiveDemoSession tests
def test_default_constructor_backward_compatibility() -> None:
    s = LiveDemoSession()
    assert s.current_step == 0
    assert s.history == []
    assert s.scenario == "shock"
    assert s.baseline == "ProportionalGreedy"
    # Empty-history JSON serialization must be 100% finite (no NaN / Inf).
    payload = s.to_json_state()
    encoded = json.dumps(payload, allow_nan=False)
    assert isinstance(encoded, str) and payload["step"] == 0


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


def test_reset_and_reconfigure_baseline_reproduce_identical_trace() -> None:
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

    s.set_focus_zone(3)
    s.reconfigure_baseline("ProportionalMCF")
    assert s.baseline == "ProportionalMCF"
    assert s.current_step == 45
    assert s.focus_zone == 3
    assert len(s.events) == 2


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


def test_presets_and_json_state_schema() -> None:
    s = LiveDemoSession("shock", "ProportionalGreedy", seed=42)

    # 1) calm: shock, seed 42, t = 45
    s.jump_to_preset("calm")
    assert (s.scenario, s.seed, s.current_step) == DEMO_PRESETS["calm"] == ("shock", 42, 45)
    st_calm = s.to_json_state()
    json.dumps(st_calm, allow_nan=False)
    assert st_calm["step"] == 45
    assert len(st_calm["zones"]) == 8
    assert len(st_calm["trust_ladder"]) == 5
    assert st_calm["zones"][0]["horizon"] == 5
    assert st_calm["kpis"]["idle_vehicles"] + st_calm["kpis"]["in_transit_vehicles"] == 56
    assert sum(z["queue"] for z in st_calm["zones"]) == st_calm["kpis"]["waiting_queue"]["horizon"]
    assert st_calm["kpis"]["waiting_queue"]["horizon"] < st_calm["kpis"]["waiting_queue"]["baseline"]

    # 2) shock_demo: shock, seed 42, t = 165 (and playback=True -> t = 147)
    s.jump_to_preset("shock_demo")
    assert (s.scenario, s.seed, s.current_step) == DEMO_PRESETS["shock_demo"] == ("shock", 42, 165)
    st_shock = s.to_json_state()
    json.dumps(st_shock, allow_nan=False)
    assert st_shock["zones"][0]["load_level"] == "high"
    assert 150 in st_shock["series"]["shock_steps"]
    assert st_shock["kpis"]["waiting_queue"]["horizon"] < st_shock["kpis"]["waiting_queue"]["baseline"]
    assert any(st_shock["series"]["focus_frozen_flags"])
    assert min(st_shock["series"]["focus_horizon"]) < 5

    s.jump_to_preset("shock_demo", playback=True)
    assert s.current_step == 147
    assert all(z["horizon"] == 5 for z in s.to_json_state()["zones"])

    # 3) spike_demo: false_alarm, seed 42, t = 104 (and playback=True -> t = 100)
    s.jump_to_preset("spike_demo")
    assert (s.scenario, s.seed, s.current_step) == DEMO_PRESETS["spike_demo"] == ("false_alarm", 42, 104)
    st_spike = s.to_json_state()
    json.dumps(st_spike, allow_nan=False)
    assert st_spike["zones"][0]["horizon"] == 5
    assert 100 in st_spike["series"]["shock_steps"]

    s.jump_to_preset("spike_demo", playback=True)
    assert (s.scenario, s.seed, s.current_step) == ("false_alarm", 42, 100)

    # 4) Guided 4-beat story entry points
    for beat_preset, expected in (
        ("story_calm", ("shock", 42, 45)),
        ("story_shock", ("shock", 42, 148)),
        ("story_reroute", ("shock", 42, 152)),
        ("story_spike", ("false_alarm", 42, 100)),
    ):
        s.jump_to_preset(beat_preset)
        assert (s.scenario, s.seed, s.current_step) == expected
        assert s.focus_zone == 0
        json.dumps(s.to_json_state(), allow_nan=False)

    with pytest.raises(ValueError, match="Unknown preset"):
        s.jump_to_preset("invalid_preset")


def test_dynamic_phase_badges_narrative_honesty_and_van_grammar() -> None:
    assert _vans(1) == "1 van"
    assert _vans(2) == "2 vans"
    assert _format_zone_ranges([0, 1, 2, 3, 5, 6, 7]) == "Z0–Z3, Z5–Z7"

    s = LiveDemoSession("shock", "ProportionalGreedy", seed=42)
    # Step through calm phase [26..149] and verify zero false "5x Demand Shock" labels
    for _ in range(149):
        s.step(1)
        if s.current_step >= 26:
            st = s.to_json_state()
            assert "5× Demand Shock" not in st["narrative"]
            if any(z["window_frozen"] for z in st["zones"]):
                assert st["phase_label"] == "TRUST GATE ACTIVE"
                assert st["phase_tone"] == "amber"
                assert "Routine variance freeze" in st["narrative"]
            else:
                assert st["phase_label"] == "CALM STEADY-STATE"
                assert st["phase_tone"] == "emerald"

    # Scheduled shock at t = 150 -> "5× SHOCK ACTIVE" (crimson)
    s.step(2)
    st_shock = s.to_json_state()
    assert st_shock["phase_label"] == "5× SHOCK ACTIVE"
    assert st_shock["phase_tone"] == "crimson"

    # 1-Step Spike narrative: H > 0 vs H == 0 honesty
    s_mild = LiveDemoSession("stable", "ProportionalGreedy", seed=42)
    s_mild.step(45)
    s_mild.inject_one_step_spike(zone=0, factor=3.0)
    s_mild.step(2)
    st_mild = s_mild.to_json_state(focus_zone=0)
    assert st_mild["phase_label"] == "1-STEP SPIKE"
    assert st_mild["phase_tone"] == "violet"
    if st_mild["zones"][0]["horizon"] > 0:
        assert "2-of-3 hysteresis" in st_mild["narrative"]

    # Extreme 1-step spike (12x) that trips 3x P99 burst to H == 0 must NEVER claim "prevents false collapse"
    s_trip = LiveDemoSession("stable", "ProportionalGreedy", seed=42)
    s_trip.step(120)
    s_trip.inject_one_step_spike(zone=0, factor=12.0)
    s_trip.step(2)
    st_trip = s_trip.to_json_state(focus_zone=0)
    assert st_trip["phase_label"] == "1-STEP SPIKE"
    assert st_trip["zones"][0]["horizon"] == 0
    assert "prevents false collapse" not in st_trip["narrative"]
    assert "contracted H=0" in st_trip["narrative"]


# ------------------------------------------------------------------ Evidence loader tests
def test_evidence_loader_datasets_and_missing_dir_resilience(tmp_path: Path) -> None:
    clear_evidence_cache()
    empty_ev = load_finals_evidence(results_dir=tmp_path)
    assert empty_ev["available"] is False
    assert len(empty_ev["headlines"]) == 4
    json.dumps(empty_ev, allow_nan=False)

    ev = load_finals_evidence()
    json.dumps(ev, allow_nan=False)
    if not ev["available"]:
        pytest.skip("Finals CSV results not present in checkout")

    q = ev["shock_queue_control"]
    assert q["available"] is True
    assert q["ratio_vs_propmcf"] == pytest.approx(7.8, abs=0.15)
    assert q["ratio_vs_greedy"] == pytest.approx(11.2, abs=0.2)

    rfa = ev["recovery_and_false_alarms"]
    assert rfa["available"] is True
    hm_rec = next(b for b in rfa["recovery_bars"] if b["controller"] == "HORIZON-MCF")
    assert hm_rec["recovery_pct"] == pytest.approx(70.0, abs=0.5)
    assert rfa["false_alarm_ratio_vs_cusum"] == pytest.approx(5.06, abs=0.01)

    assert ev["headlines"][0]["title"] == "178/180 Seed Wins (98.9%)"
    assert "30/30 on 4/5 standard regimes vs. Greedy" in ev["headlines"][0]["sub"]
    assert "unadjusted Wilcoxon p = 1.86e-9" in ev["headlines"][0]["sub"]

    stress = ev["stress_analysis"]
    assert stress["available"] is True
    assert stress["invariant_violations"] == 0
    assert stress["stale_h0_within_10_steps"] == 15
    assert set(stress["regimes"]) == {"tight_spatial_inversion", "stale_forecaster_shock"}
    for reg_key in ("tight_spatial_inversion", "stale_forecaster_shock"):
        bars = stress["regimes"][reg_key]["bars"]
        assert len(bars) >= 4
        hm_bar = next(b for b in bars if b["controller"] == "HORIZON-MCF")
        assert 95.0 <= hm_bar["post_shock_fulfilment_pct"] <= 100.0
        assert hm_bar["post_shock_ci95_pct"] >= 0.0

    sc = ev["scalability"]
    assert sc["available"] is True
    assert sc["num_zones"] == [8, 15, 30, 50, 100]
    assert sc["conservation_violations"] == 0

    cal = ev["calibration_and_honesty"]
    assert cal["available"] is True
    assert cal["overall_coverage_pct"] == pytest.approx(90.1, abs=0.2)
    assert cal["phases_passed"] == 21
    assert cal["phases_total"] == 23
    assert {f["phase"] for f in cal["failed_phases"]} == {"outlier_1", "outlier_2"}


# ------------------------------------------------------------------ FastAPI endpoint tests
def test_fastapi_endpoints_and_plotly_offline_bundle() -> None:
    client = TestClient(create_app())

    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "HORIZON-MCF" in r_idx.text
    assert "/static/plotly.min.js" in r_idx.text
    assert 'rel="icon"' in r_idx.text and "data:image/svg+xml" in r_idx.text
    assert client.get("/favicon.ico").status_code == 204

    for asset in ("/static/plotly.min.js", "/static/styles.css", "/static/app.js"):
        r_asset = client.get(asset)
        assert r_asset.status_code == 200
        assert len(r_asset.text) > 500
    assert "Plotly" in client.get("/static/plotly.min.js").text

    # Startup state: calm @ t = 45, rival ProportionalGreedy
    r_state = client.get("/api/state")
    assert r_state.status_code == 200
    st0 = r_state.json()
    assert st0["step"] == 45
    assert st0["baseline_name"] == "ProportionalGreedy"

    # Step +5
    r_step = client.post("/api/step", json={"steps": 5})
    assert r_step.status_code == 200
    assert r_step.json()["step"] == 50

    # Config: switch focus zone & baseline rival while keeping step 50
    r_cfg = client.post("/api/config", json={"focus_zone": 3, "baseline": "CUSUMReset"})
    assert r_cfg.status_code == 200
    st_cfg = r_cfg.json()
    assert st_cfg["step"] == 50
    assert st_cfg["focus_zone"] == 3
    assert st_cfg["baseline_name"] == "CUSUMReset"

    # Inject 5x shock on Zone 3 -> steps 2 ticks immediately
    r_inj = client.post("/api/inject", json={"kind": "shock", "zone": 3, "factor": 5.0})
    assert r_inj.status_code == 200
    st_inj = r_inj.json()
    assert st_inj["step"] == 52
    assert st_inj["focus_zone"] == 3
    assert 51 in st_inj["series"]["shock_steps"]

    # Inject 1-step spike
    r_spk = client.post("/api/inject", json={"kind": "spike", "zone": 2})
    assert r_spk.status_code == 200
    assert r_spk.json()["step"] == 54

    # Presets
    r_pre = client.post("/api/preset", json={"preset": "shock_demo", "playback": True})
    assert r_pre.status_code == 200
    assert r_pre.json()["step"] == 147

    r_pre_full = client.post("/api/preset", json={"preset": "shock_demo"})
    assert r_pre_full.status_code == 200
    assert r_pre_full.json()["step"] == 165

    # Reset -> back to calm @ t = 45
    r_rst = client.post("/api/reset")
    assert r_rst.status_code == 200
    assert r_rst.json()["step"] == 45

    # Evidence endpoint
    r_ev = client.get("/api/evidence")
    assert r_ev.status_code == 200
    assert "headlines" in r_ev.json()
    assert len(SCENARIO_CHOICES) == 5


def test_reconfigure_baseline_preserves_shocks_spikes_and_vehicle_conservation() -> None:
    s = LiveDemoSession("stable", "ProportionalGreedy", seed=42)
    s.step(30)
    ev_shock = s.inject_persistent_shock(zone=2, factor=5.0)
    s.step(8)
    ev_spike = s.inject_one_step_spike(zone=5, factor=4.0)
    s.step(6)
    s.set_focus_zone(2)

    horizon_demands_before = [r["horizon"]["observed_demand"].copy() for r in s.history]
    horizon_flows_before = [r["horizon"]["flows"].copy() for r in s.history]
    total_vans = s.spec.total_vehicles

    for rival in ("CUSUMReset", "ProportionalMCF", "Fixed-H0", "Fixed-H5"):
        s.reconfigure_baseline(rival)
        assert s.baseline == rival
        assert s.current_step == 44
        assert s.focus_zone == 2
        assert s.events == (ev_shock, ev_spike)

        for idx, rec in enumerate(s.history):
            np.testing.assert_array_equal(rec["horizon"]["observed_demand"], horizon_demands_before[idx])
            np.testing.assert_array_equal(rec["baseline"]["observed_demand"], horizon_demands_before[idx])
            np.testing.assert_array_equal(rec["horizon"]["flows"], horizon_flows_before[idx])
            for side in s.SIDES:
                side_rec = rec[side]
                assert int(side_rec["idle"].sum()) + int(side_rec["in_transit_total"]) == total_vans
                assert int(side_rec["flows"].sum()) == int(side_rec["idle"].sum())

        st = s.to_json_state()
        assert st["kpis"]["idle_vehicles"] + st["kpis"]["in_transit_vehicles"] == total_vans


def test_api_state_exposes_fleet_load_forecasts_and_trust_xray() -> None:
    # 1) Cold-start check (t = 10 < 21): H = 0, matured residuals < 20
    s_cold = LiveDemoSession("stable", "ProportionalGreedy", seed=42)
    s_cold.step(10)
    st_cold = s_cold.to_json_state(focus_zone=0)
    json.dumps(st_cold, allow_nan=False)
    assert st_cold["zones"][0]["horizon"] == 0
    assert st_cold["trust_xray"]["cold_start"]["initial_horizon"] == 0
    assert st_cold["trust_xray"]["cold_start"]["earned_horizon"] == 0
    assert all(ld["matured"] < 20 and not ld["trusted"] for ld in st_cold["trust_xray"]["cold_start"]["leads"])

    # 2) FastAPI /api/state at calm (t = 45) & shock_demo (t = 165)
    client = TestClient(create_app())
    st_calm = client.get("/api/state").json()
    assert 0.0 < st_calm["fleet_load_pct"] < 75.0
    assert st_calm["fleet_load"]["tone"] == "emerald"
    assert "Fleet Load:" in st_calm["fleet_load"]["label"]
    assert "56 vans" in st_calm["fleet_load"]["label"]

    for item in st_calm["trust_ladder"]:
        assert "forecast" in item and item["forecast"] >= 0.0
        assert item["matured_residuals"] == 20
        assert item["warmup_required"] == 20

    st_shock = client.post("/api/preset", json={"preset": "shock_demo", "playback": False}).json()
    json.dumps(st_shock, allow_nan=False)
    assert st_shock["fleet_load_pct"] > st_calm["fleet_load_pct"]
    expected_shock_tone = (
        "emerald"
        if st_shock["fleet_load_pct"] < 75.0
        else ("amber" if st_shock["fleet_load_pct"] <= 95.0 else "crimson")
    )
    assert st_shock["fleet_load"]["tone"] == expected_shock_tone == _fleet_load_tone(st_shock["fleet_load_pct"])

    # Direct threshold contract check across <75 (emerald), 75-95 (amber), and >95 (crimson)
    assert _fleet_load_tone(0.0) == "emerald"
    assert _fleet_load_tone(74.9) == "emerald"
    assert _fleet_load_tone(75.0) == "amber"
    assert _fleet_load_tone(95.0) == "amber"
    assert _fleet_load_tone(95.1) == "crimson"

    xr = st_shock["trust_xray"]
    assert xr["zone_id"] == 0
    assert xr["h_max"] == 5
    assert xr["calibration"]["freeze_timeout"] == 50
    assert xr["aci"]["target_coverage_pct"] == 90.0

    xs = xr["series"]
    n_pts = len(xs["steps"])
    assert n_pts > 0
    assert len(xs["observed_demand"]) == n_pts
    assert len(xs["earned_horizon"]) == n_pts
    assert len(xs["aci_buffer"]) == n_pts
    assert len(xs["window_frozen"]) == n_pts
    for lead_key in ("1", "2", "3", "4", "5"):
        assert len(xs["forecasts_by_lead"][lead_key]) == n_pts
        assert len(xs["errors_by_lead"][lead_key]) == n_pts
        assert len(xs["p99_by_lead"][lead_key]) == n_pts
        assert len(xs["trip3x_by_lead"][lead_key]) == n_pts
        np.testing.assert_allclose(
            xs["trip3x_by_lead"][lead_key],
            np.asarray(xs["p99_by_lead"][lead_key]) * 3.0,
            atol=1e-2,
        )

    dt = xr["decision_trace"]
    assert dt["step"] == st_shock["step"] - 1
    assert dt["zone_id"] == 0
    assert len(dt["eta_arrival_credit"]["arrivals_by_eta"]) == 4
    assert dt["eta_arrival_credit"]["credited_capacity_vans"] >= 0.0
    fm = dt["fairness_and_mcf"]
    assert fm["zone_idle_before"] - fm["outbound_vans"] == fm["kept_local_vans"]
    assert fm["kept_local_vans"] + fm["inbound_vans"] == fm["hamilton_integer_target"]
    assert len(dt["explanation_lines"]) == 2
    assert all(len(line) > 20 for line in dt["explanation_lines"])

    # 3) Heavy live shock injection pushes fleet_load_pct upward cleanly into crimson (>95%)
    st_heavy = client.post(
        "/api/inject",
        json={"kind": "shock", "zone": 1, "factor": 8.0, "steps": 2},
    ).json()
    json.dumps(st_heavy, allow_nan=False)
    assert st_heavy["fleet_load_pct"] > st_shock["fleet_load_pct"]
    assert st_heavy["fleet_load_pct"] > 95.0
    assert st_heavy["fleet_load"]["tone"] == "crimson"


def test_repeated_persistent_shocks_cap_at_5x_without_25x_stacking() -> None:
    # 1) Repeated manual 5x clicks on the same unshocked zone stay capped at 5x (never 25x)
    s = LiveDemoSession("shock", "ProportionalGreedy", seed=42)
    s.jump_to_preset("calm")
    base_z0 = float(s.effective_rates(s.current_step)[0])
    s.inject_persistent_shock(zone=0, factor=5.0)
    s.step(2)
    assert s.effective_rates(s.current_step)[0] == pytest.approx(5.0 * base_z0)

    s.inject_persistent_shock(zone=0, factor=5.0)
    s.step(2)
    assert s.effective_rates(s.current_step)[0] == pytest.approx(5.0 * base_z0)

    # 2) Stepping across scheduled scenario shock at t=150 OR clicking again at t=165 stays capped at 5x
    s.jump_to_preset("shock_demo")
    assert s.effective_rates(s.current_step)[0] == pytest.approx(5.0 * base_z0)
    s.inject_persistent_shock(zone=0, factor=5.0)
    s.step(2)
    assert s.effective_rates(s.current_step)[0] == pytest.approx(5.0 * base_z0)
    st = s.to_json_state()
    assert st["kpis"]["idle_vehicles"] + st["kpis"]["in_transit_vehicles"] == s.spec.total_vehicles


def test_3tab_html_and_evidence_506x_parity() -> None:
    client = TestClient(create_app())
    html = client.get("/").text
    assert "Trust-Gated Fleet Dispatch" in html
    assert "Live Prototype" in html
    assert "Trust X-Ray" in html
    assert "Benchmark Evidence" in html
    assert "0.5×" in html and "1×" in html and "2×" in html
    assert "1. Calm" in html
    assert "2. Shock &amp; Cutoff" in html
    assert "3. Reroute &amp; Win" in html
    assert "4. Spike Check" in html
    assert "Next Step →" in html
    assert "5.06×" in html
    assert "5.07×" not in html

    ev = client.get("/api/evidence").json()
    assert "stress_analysis" in ev
    if ev["available"]:
        assert ev["recovery_and_false_alarms"]["false_alarm_ratio_vs_cusum"] == pytest.approx(5.06, abs=0.01)
        assert ev["stress_analysis"]["available"] is True


def test_strict_offline_zero_external_urls() -> None:
    static_files = sorted(STATIC_DIR.glob("*"))
    assert {p.name for p in static_files} >= {"index.html", "styles.css", "app.js"}
    forbidden = re.compile(r"(https?://|@import)", re.IGNORECASE)
    for path in [
        *static_files,
        REPO_ROOT / "src" / "horizon_mcf" / "dashboard" / "server.py",
        REPO_ROOT / "src" / "horizon_mcf" / "dashboard" / "session.py",
        REPO_ROOT / "src" / "horizon_mcf" / "dashboard" / "evidence.py",
    ]:
        content = path.read_text(encoding="utf-8")
        assert not forbidden.search(content), f"External URL or @import found in {path}"

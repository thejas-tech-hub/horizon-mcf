"""Smoke test for paired stress analyses on the separate seed cohort."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image


def test_stress_analysis_cli_smoke(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[2] / "scripts/run_stress_analysis.py"
    subprocess.run(
        [sys.executable, str(script), "--num-seeds", "2", "--steps", "80",
         "--output", str(tmp_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = pd.read_csv(tmp_path / "stress_results.csv")
    assert set(rows["analysis"]) == {"Supplementary Stress Analysis"}
    assert rows["seed_scope"].str.contains("TEST_SEEDS 1000..1029", regex=False).all()
    assert set(rows["split"]) == {"supplementary_stress"}
    assert sorted(rows["seed"].unique().tolist()) == [2000, 2001]
    assert (rows["steps"] == 80).all()
    assert (rows["shock_step"] == 40).all()
    assert (rows["invariant_violations"] == 0).all()
    assert rows["overall_fulfilment"].between(0, 1).all()
    assert rows["post_shock_fulfilment"].between(0, 1).all()
    assert rows["jains_index"].between(0, 1).all()
    assert rows.groupby(["scenario", "controller"])["seed"].nunique().eq(2).all()

    stale = rows.loc[rows["scenario"] == "stale_forecaster_shock"]
    inversion = rows.loc[rows["scenario"] == "tight_spatial_inversion"]
    assert set(stale["controller"]) == {"HORIZON-MCF", "Fixed-H5", "Fixed-H0", "ProportionalMCF"}
    assert set(inversion["controller"]) == {
        "HORIZON-MCF", "Fixed-H0", "Fixed-H5", "FastRLS",
        "CUSUMReset", "ProportionalMCF", "ProportionalGreedy",
    }
    assert len(stale) == 8 and len(inversion) == 14
    assert (inversion["num_zones"] == 8).all()
    assert (inversion["total_vehicles"] == 48).all()
    assert (inversion["transit_delay_probability"] == 0.15).all()

    summary = (tmp_path / "stress_summary.md").read_text(encoding="utf-8")
    assert "Paired 95% CI" in summary and "Wilcoxon p" in summary
    assert "2000..2001" in summary and "TEST_SEEDS 1000..1029" in summary
    with Image.open(tmp_path / "stress_comparison.png") as image:
        assert "Supplementary Stress Analysis" in image.info["Title"]
        assert image.info["dpi"] == pytest.approx((300, 300), abs=0.01)

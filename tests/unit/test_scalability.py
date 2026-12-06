"""Smoke test for the isolated scalability CLI and its reports."""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


def test_scalability_cli_smoke(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[2] / "scripts/run_scalability.py"
    subprocess.run(
        [sys.executable, str(script), "--zones", "8", "15", "--steps", "15",
         "--output", str(tmp_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    with (tmp_path / "scalability_results.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [(int(r["num_zones"]), int(r["total_vehicles"])) for r in rows] == [(8, 48), (15, 90)]
    for row in rows:
        assert int(row["warmup_steps"]) == 30
        assert int(row["timed_steps"]) == 15
        assert int(row["conservation_violations"]) == 0
        for stage in ("stage1", "stage2", "total"):
            p50, p95 = float(row[f"{stage}_p50_ms"]), float(row[f"{stage}_p95_ms"])
            assert np.isfinite(p50) and np.isfinite(p95)
            assert 0.0 < p50 <= p95

    summary = (tmp_path / "scalability_summary.md").read_text(encoding="utf-8")
    assert "Stage 1 p95" in summary and "Total p95" in summary
    with Image.open(tmp_path / "scalability_latency.png") as image:
        assert image.size == (3_000, 1_350)
        assert image.info["dpi"] == pytest.approx((300, 300), abs=0.01)

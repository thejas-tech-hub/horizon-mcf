"""100% offline FastAPI server for the HORIZON-MCF Finals prototype.

Serves the static single-screen UI, an in-memory cached bundle of ``plotly.min.js``
extracted directly from the installed Python ``plotly`` package, live lockstep
simulation endpoints backed by :class:`LiveDemoSession`, and cached 30-seed
benchmark evidence from ``experiments/results/``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import threading
from typing import Any

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from plotly.offline import get_plotlyjs
from pydantic import BaseModel, Field

from horizon_mcf.dashboard.evidence import load_finals_evidence
from horizon_mcf.dashboard.session import LiveDemoSession

__all__ = ["STATIC_DIR", "get_cached_plotly_js", "create_app", "app"]

STATIC_DIR = Path(__file__).resolve().parent / "static"


@lru_cache(maxsize=1)
def get_cached_plotly_js() -> str:
    """Load and cache ``plotly.min.js`` once in memory for 100% offline serving."""
    return get_plotlyjs()


class StepRequest(BaseModel):
    steps: int = Field(default=1, ge=1, le=250)


class ConfigRequest(BaseModel):
    baseline: str | None = None
    scenario: str | None = None
    seed: int | None = None
    focus_zone: int | None = None


class PresetRequest(BaseModel):
    preset: str = "calm"
    playback: bool = False


class InjectRequest(BaseModel):
    kind: str = "shock"  # "shock" ("persistent") or "spike" ("one_step")
    zone: int | None = None
    factor: float | None = None
    steps: int = Field(default=2, ge=0, le=50)


class ResetRequest(BaseModel):
    preset: str = "calm"


def create_app(*, results_dir: Path | None = None) -> FastAPI:
    """Construct the offline HORIZON-MCF FastAPI application."""
    api = FastAPI(
        title="HORIZON-MCF Mission Control",
        version="1.0.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    lock = threading.Lock()
    session = LiveDemoSession(scenario="shock", baseline="ProportionalGreedy", seed=42)
    session.jump_to_preset("calm")

    # Warm caches once at startup so the first browser paint is instantaneous.
    get_cached_plotly_js()
    load_finals_evidence(results_dir=results_dir)

    @api.get("/")
    def index() -> FileResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.is_file():
            raise HTTPException(status_code=500, detail="Static index.html missing")
        return FileResponse(
            index_file,
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-cache"},
        )

    @api.get("/favicon.ico")
    def favicon() -> Response:
        return Response(status_code=204)

    @api.get("/static/plotly.min.js")
    def serve_plotly_js() -> Response:
        return Response(
            content=get_cached_plotly_js(),
            media_type="application/javascript; charset=utf-8",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @api.get("/api/state")
    def get_state() -> dict[str, Any]:
        with lock:
            return session.to_json_state()

    @api.post("/api/step")
    def post_step(payload: StepRequest = Body(default_factory=StepRequest)) -> dict[str, Any]:
        with lock:
            session.step(payload.steps)
            return session.to_json_state()

    @api.post("/api/config")
    def post_config(payload: ConfigRequest = Body(default_factory=ConfigRequest)) -> dict[str, Any]:
        with lock:
            try:
                if payload.focus_zone is not None:
                    session.set_focus_zone(payload.focus_zone)

                scen_changed = payload.scenario is not None and payload.scenario != session.scenario
                seed_changed = payload.seed is not None and int(payload.seed) != session.seed
                base_changed = payload.baseline is not None and payload.baseline != session.baseline

                if scen_changed or seed_changed:
                    session.reset(
                        scenario=payload.scenario or session.scenario,
                        baseline=payload.baseline or session.baseline,
                        seed=payload.seed if payload.seed is not None else session.seed,
                        prestep=45,
                    )
                elif base_changed and payload.baseline is not None:
                    session.reconfigure_baseline(payload.baseline)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return session.to_json_state()

    @api.post("/api/preset")
    def post_preset(payload: PresetRequest) -> dict[str, Any]:
        with lock:
            try:
                session.jump_to_preset(payload.preset, playback=payload.playback)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return session.to_json_state()

    @api.post("/api/inject")
    def post_inject(payload: InjectRequest = Body(default_factory=InjectRequest)) -> dict[str, Any]:
        with lock:
            try:
                target_zone = (
                    session.set_focus_zone(payload.zone)
                    if payload.zone is not None
                    else session.focus_zone
                )
                kind = payload.kind.strip().lower()
                if kind in ("shock", "persistent"):
                    factor = float(payload.factor) if payload.factor is not None else 5.0
                    session.inject_persistent_shock(zone=target_zone, factor=factor)
                elif kind in ("spike", "one_step", "one-step"):
                    factor = float(payload.factor) if payload.factor is not None else 4.0
                    session.inject_one_step_spike(zone=target_zone, factor=factor)
                else:
                    raise ValueError(f"Unknown injection kind {payload.kind!r}; expected 'shock' or 'spike'")

                if payload.steps > 0 and not session.done:
                    session.step(payload.steps)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return session.to_json_state()

    @api.post("/api/reset")
    def post_reset(payload: ResetRequest = Body(default_factory=ResetRequest)) -> dict[str, Any]:
        with lock:
            try:
                session.jump_to_preset(payload.preset)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return session.to_json_state()

    @api.get("/api/evidence")
    def get_evidence() -> dict[str, Any]:
        return load_finals_evidence(results_dir=results_dir)

    if STATIC_DIR.is_dir():
        api.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    return api


# Ensure static directory exists before module-level app creation.
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app = create_app()

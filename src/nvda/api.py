"""The student-hosted REST API (port 8000) and process entry point.

Run with:  uvicorn nvda.api:create_app --factory --host 0.0.0.0 --port 8000
The agent starts by itself with the app: no manual step is needed in either mode.
"""
from __future__ import annotations

import threading
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response

from nvda.agent import Agent
from nvda.client import MarketClient
from nvda.config import Settings
from nvda.registry import Registry
from nvda.store import Store

PROMETHEUS_TYPE = "text/plain; version=0.0.4; charset=utf-8"


def build_agent(settings: Settings) -> Agent:
    """Wire the agent from settings. Raises ConfigError when replay lacks credentials."""
    settings.validate_for_mode()
    client = None
    if settings.is_replay:
        client = MarketClient(settings.market_api_url, settings.market_api_token)
    return Agent(settings, store=Store(settings.evidence_path),
                 registry=Registry(settings.models_path), client=client)


def create_app(settings: Settings | None = None, agent: Agent | None = None, *,
               autostart: bool = True) -> FastAPI:
    settings = settings or Settings()
    agent = agent or build_agent(settings)
    stop = threading.Event()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        threads: list[threading.Thread] = []
        if autostart:
            # load or train the model in the background so the API (and polling) come up at once
            threads.append(threading.Thread(target=agent.safe_bootstrap, daemon=True))
            if settings.is_replay:
                threads.append(threading.Thread(target=agent.run, args=(stop,), daemon=True))
            for thread in threads:
                thread.start()
        yield
        stop.set()

    app = FastAPI(title="NVDA market intelligence agent", lifespan=lifespan)
    app.state.agent = agent

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "roll_no": settings.roll_no}

    @app.get("/ready")
    def ready() -> JSONResponse:
        ok = agent.ready
        return JSONResponse({"ready": ok, "model_version": agent.model_version},
                            status_code=200 if ok else 503)

    @app.get("/prediction/latest")
    def prediction_latest() -> JSONResponse:
        latest = agent.latest_prediction()
        if latest is None:
            return JSONResponse({"detail": "no prediction attempted yet"}, status_code=404)
        return JSONResponse(latest)

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(agent.metrics.render(), media_type=PROMETHEUS_TYPE)

    @app.get("/agent/status")
    def agent_status() -> dict[str, Any]:
        return agent.status()

    return app

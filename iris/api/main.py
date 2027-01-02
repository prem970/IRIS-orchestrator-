"""
IRIS — FastAPI Backend
Provides REST endpoints and WebSocket streaming for the dashboard.
"""
from __future__ import annotations

import asyncio
import logging
import os
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware

from iris.api.routes import tasks, experiments, metrics as metrics_router
from iris.api.websocket import WebSocketManager

logger = logging.getLogger(__name__)

# Global WebSocket manager for real-time streaming
ws_manager = WebSocketManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize IRIS components on startup."""
    logging.basicConfig(level=os.getenv("IRIS_LOG_LEVEL", "INFO"))
    logger.info("IRIS API server starting up...")

    # Initialize global orchestrator
    from iris.orchestrator import IRISOrchestrator
    from iris.memory.store import ExperienceStore
    from iris.models.router import ModelRouter

    store = ExperienceStore(
        store_path=os.getenv("IRIS_EXPERIENCE_STORE_PATH", "./data/experience_store")
    )
    router = ModelRouter(
        primary_provider=os.getenv("IRIS_PRIMARY_PROVIDER", "nvidia")
    )

    async def event_callback(event: str, data: dict[str, Any]) -> None:
        await ws_manager.broadcast({"event": event, **data})

    orchestrator = IRISOrchestrator(
        model_router=router,
        experience_store=store,
        event_callback=event_callback,
    )

    app.state.orchestrator = orchestrator
    app.state.store = store
    app.state.ws_manager = ws_manager

    yield

    logger.info("IRIS API server shutting down.")


def create_app() -> FastAPI:
    app = FastAPI(
        title="IRIS API",
        description="Experience-Guided Multi-Objective Orchestration Framework",
        version="0.1.0",
        lifespan=lifespan,
    )

    # CORS for Next.js dashboard
    origins = os.getenv("IRIS_CORS_ORIGINS", "http://localhost:3000").split(",")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include routers
    app.include_router(tasks.router, prefix="/api/tasks", tags=["tasks"])
    app.include_router(experiments.router, prefix="/api/experiments", tags=["experiments"])
    app.include_router(metrics_router.router, prefix="/api/metrics", tags=["metrics"])

    # WebSocket endpoint
    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        await ws_manager.connect(websocket)
        try:
            while True:
                await websocket.receive_text()
        except Exception:
            ws_manager.disconnect(websocket)

    @app.get("/health")
    async def health():
        return {"status": "ok", "version": "0.1.0"}

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "iris.api.main:app",
        host=os.getenv("IRIS_API_HOST", "127.0.0.1"),
        port=int(os.getenv("IRIS_API_PORT", "8000")),
        reload=True,
    )

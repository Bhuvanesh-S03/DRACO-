from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from app.core.compare import SessionStore, stream_comparison
from app.core.experiments import get_experiment_store
from app.core.llm_client import GroqClient, load_settings

_LOGGER = logging.getLogger("draco")


class CompareRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=30000)
    session_id: str = Field(default="", max_length=128)

    @field_validator("prompt")
    @classmethod
    def prompt_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Prompt must not be blank.")
        return value


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()
    groq = GroqClient(settings)
    await groq.startup()
    app.state.groq = groq
    app.state.sessions = SessionStore(settings.session_ttl_seconds)
    if groq.catalog_error:
        _LOGGER.warning("%s", groq.catalog_error)
    yield
    await groq.close()


def create_app() -> FastAPI:
    app = FastAPI(
        title="DRACO",
        description="A direct answer compared with a rule-based optimized wrapper.",
        version="3.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            origin.strip()
            for origin in os.getenv(
                "CORS_ORIGINS",
                "http://localhost:5173,http://127.0.0.1:5173",
            ).split(",")
            if origin.strip()
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/experiments")
    async def list_experiments(limit: int = 25) -> dict:
        return {"experiments": get_experiment_store().list_recent(limit=limit)}

    @app.get("/api/ablation")
    async def get_ablation() -> dict:
        ablation_path = Path(__file__).resolve().parents[1] / "ablation_results.json"
        if ablation_path.is_file():
            return json.loads(ablation_path.read_text(encoding="utf-8"))
        return {"status": "not_run", "results": []}

    @app.post("/api/compare")
    async def compare(request: CompareRequest) -> StreamingResponse:
        session_id = request.session_id.strip() or str(uuid4())
        groq: GroqClient = app.state.groq
        sessions: SessionStore = app.state.sessions

        async def events():
            async for event, payload in stream_comparison(
                request.prompt,
                session_id,
                groq,
                sessions,
            ):
                encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                yield f"event: {event}\ndata: {encoded}\n\n"

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    # Serve built React frontend in production (single-service hosting on Render/Railway)
    dist_dir = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        async def serve_spa(full_path: str):
            candidate = (dist_dir / full_path).resolve()
            if full_path and candidate.is_file() and dist_dir.resolve() in candidate.parents:
                return FileResponse(str(candidate))
            return FileResponse(str(dist_dir / "index.html"))

    return app


app = create_app()

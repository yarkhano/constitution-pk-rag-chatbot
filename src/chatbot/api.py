"""FastAPI app: loads everything once at startup; /chat, /chat/stream, /health, /ready."""

import json
import logging
import os
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from typing import Any

from cachetools import TTLCache
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from chatbot.core import ChatRequest, ChatResponse, Settings, get_settings, setup_logging
from chatbot.online.guards import InputRejected, mask_pii

log = logging.getLogger("chatbot.api")


def create_app(
    settings: Settings | None = None,
    load_pipeline: Callable[[Settings], Any] | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    if load_pipeline is None:
        from chatbot.online.pipeline import Pipeline

        load_pipeline = Pipeline.load
    loader = load_pipeline
    limiter = Limiter(key_func=get_remote_address)
    cache: TTLCache = TTLCache(maxsize=256, ttl=3600)  # repeated questions without history

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        setup_logging()
        app.state.pipeline = loader(settings)  # all heavy loading, once
        yield

    app = FastAPI(title="Constitution of Pakistan 1973 Q&A", lifespan=lifespan)
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # type: ignore[arg-type]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[os.environ.get("UI_ORIGIN", "http://localhost:8501")],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

    @app.middleware("http")
    async def add_request_id(request: Request, call_next: Any) -> Any:
        request.state.request_id = uuid.uuid4().hex[:12]
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    @app.exception_handler(InputRejected)
    async def input_rejected(request: Request, exc: InputRejected) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled error")
        return JSONResponse(status_code=500, content={"detail": "Something went wrong."})

    def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
        if settings.api_key and x_api_key != settings.api_key:
            raise HTTPException(status_code=401, detail="Invalid or missing API key")

    def recent(body: ChatRequest) -> list:
        return body.history[-settings.api.history_turns * 2 :]  # last N user+assistant turns

    @app.post("/chat", response_model=ChatResponse, dependencies=[Depends(require_api_key)])
    @limiter.limit(settings.api.rate_limit)
    def chat(request: Request, body: ChatRequest) -> ChatResponse:
        key = body.question.strip().lower()
        if not body.history and key in cache:
            return cache[key]
        response = request.app.state.pipeline.answer(body.question, recent(body))
        if not body.history:
            cache[key] = response
        log.info(
            "chat",
            extra={
                "request_id": request.state.request_id,
                "steps_ms": response.latency_ms,
                "question": mask_pii(body.question),
            },
        )
        return response

    @app.post("/chat/stream", dependencies=[Depends(require_api_key)])
    @limiter.limit(settings.api.rate_limit)
    def chat_stream(request: Request, body: ChatRequest) -> StreamingResponse:
        sources, pieces = request.app.state.pipeline.stream_answer(body.question, recent(body))

        def events() -> Iterator[str]:
            yield f"data: {json.dumps({'sources': [s.model_dump() for s in sources]})}\n\n"
            for piece in pieces:
                yield f"data: {json.dumps({'token': piece})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/ready")
    def ready(request: Request) -> JSONResponse:
        pipeline = getattr(request.app.state, "pipeline", None)
        if pipeline is not None and pipeline.ready():
            return JSONResponse({"status": "ready"})
        return JSONResponse({"status": "not ready"}, status_code=503)

    return app


app = create_app()

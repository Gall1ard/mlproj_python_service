"""Application composition for the re-identification service."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Annotated, Any

import torch
from fastapi import FastAPI, File, Form, Request, Security, UploadFile
from fastapi.security import APIKeyHeader
from PIL import Image
from starlette.responses import JSONResponse, Response

from app.core import guard
from app.core.config import Config, load_config
from app.core.errors import AppError, RETRY_AFTER, install_error_handlers
from app.models.model import load_embedder
from app.services.image_service import ALLOWED_MIMES, decode


def _work(embedder: Any, fileobj: Any, mime: str, dimension: int) -> list[float]:
    image = decode(fileobj, mime)
    try:
        vector = embedder.embed(image)
    except AppError:
        raise
    except Exception:
        raise AppError(500, "inference_failed") from None
    if len(vector) != dimension:
        raise AppError(500, "inference_failed")
    values = torch.tensor(vector, dtype=torch.float32)
    if not bool(torch.isfinite(values).all()):
        raise AppError(500, "inference_failed")
    return [float(value) for value in vector]


def _warm_up(embedder: Any, dimension: int) -> None:
    vector = embedder.embed(Image.new("RGB", (64, 64), (120, 90, 60)))
    values = torch.tensor(vector, dtype=torch.float32)
    if len(vector) != dimension or not bool(torch.isfinite(values).all()):
        raise RuntimeError("invalid warm-up result")


def create_app(config: Config | None = None, embedder: Any | None = None) -> FastAPI:
    """Build the ASGI app and load one model instance during startup."""
    config = config or load_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.ready = False
        try:
            model = embedder or await asyncio.to_thread(load_embedder, config)
            await asyncio.to_thread(_warm_up, model, config.emb_dimension)
        except Exception:
            raise RuntimeError("model_load_failed") from None
        app.state.embedder = model
        app.state.ready = True
        app.state.semaphore = asyncio.Semaphore(config.emb_max_concur_reqs)
        try:
            yield
        finally:
            app.state.ready = False

    app = FastAPI(
        title="Pet re-identification embeddings service",
        docs_url="/docs" if config.emb_enable_docs else None,
        redoc_url="/redoc" if config.emb_enable_docs else None,
        openapi_url="/openapi.json" if config.emb_enable_docs else None,
        redirect_slashes=False,
        lifespan=lifespan,
    )
    app.state.ready = False
    install_error_handlers(app)

    app.add_middleware(guard.GuardMiddleware, config=config)

    @app.get("/health/ready")
    async def health_ready(request: Request) -> Response:
        if not request.app.state.ready:
            raise AppError(503, "model_unavailable", RETRY_AFTER)
        return JSONResponse({"status": "ready"})

    # Security только добавляет кнопку Authorize в /docs; проверяет токен GuardMiddleware.
    token_header = APIKeyHeader(name="X-Internal-Token", auto_error=False)

    @app.post("/v1/embeddings", dependencies=[Security(token_header)])
    async def create_embedding(
        request: Request,
        file: Annotated[UploadFile, File(description="JPEG, PNG or WebP image")],
        model_name: Annotated[str | None, Form()] = None,
    ) -> Response:
        # Form() превращает пустую строку в None, поэтому читаем поле из самой формы.
        form = await request.form()
        if "model_name" in form and form["model_name"] != config.emb_model_name:
            raise AppError(422, "invalid_model_name")
        if file.size is not None and file.size > guard.MAX_FILE_BYTES:
            raise AppError(413, "payload_too_large")
        if file.content_type not in ALLOWED_MIMES:
            raise AppError(415, "unsupported_media_type")

        task = asyncio.create_task(asyncio.to_thread(
            _work, request.app.state.embedder, file.file,
            file.content_type, config.emb_dimension))
        # Поток нельзя прервать, поэтому слот держится до его остановки.
        request.scope[guard.SLOT_SCOPE_KEY].hand_off(task)
        done, _ = await asyncio.wait({task}, timeout=config.emb_inference_to_sec)
        if not done:
            raise AppError(503, "inference_timeout", RETRY_AFTER)
        return JSONResponse({"model_name": config.emb_model_name, "embedding": task.result()})

    return app

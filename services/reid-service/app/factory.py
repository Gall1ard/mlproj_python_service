"""Application composition for the re-identification service."""
from __future__ import annotations

import asyncio
import secrets
from contextlib import asynccontextmanager
from typing import Any

import torch
from fastapi import FastAPI, Request, UploadFile
from PIL import Image
from starlette.responses import JSONResponse, Response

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

    app = FastAPI(title="Pet re-identification embeddings service", docs_url=None,
                  redoc_url=None, openapi_url=None, redirect_slashes=False,
                  lifespan=lifespan)
    app.state.ready = False
    install_error_handlers(app)

    @app.middleware("http")
    async def authenticate(request: Request, call_next):
        if config.emb_service_token and request.url.path == "/v1/embeddings":
            values = request.headers.getlist("x-internal-token")
            if len(values) != 1 or not secrets.compare_digest(values[0], config.emb_service_token):
                return JSONResponse({"error": {"code": "unauthorized"}}, status_code=401,
                                    headers={"Cache-Control": "no-store"})
        return await call_next(request)

    @app.get("/health/ready")
    async def health_ready(request: Request) -> Response:
        if not request.app.state.ready:
            raise AppError(503, "model_unavailable", RETRY_AFTER)
        return JSONResponse({"status": "ready"})

    @app.post("/v1/embeddings")
    async def create_embedding(request: Request) -> Response:
        if not request.app.state.ready:
            raise AppError(503, "model_unavailable", RETRY_AFTER)
        try:
            form = await request.form()
            file = form.get("file")
            model_name = form.get("model_name")
        except Exception:
            raise AppError(400, "invalid_multipart") from None
        if not isinstance(file, UploadFile):
            raise AppError(422, "invalid_fields")
        if model_name is not None and not isinstance(model_name, str):
            raise AppError(422, "invalid_fields")
        if model_name is not None and model_name != config.emb_model_name:
            raise AppError(422, "invalid_model_name")
        if file.content_type not in ALLOWED_MIMES:
            raise AppError(415, "unsupported_media_type")
        semaphore: asyncio.Semaphore = request.app.state.semaphore
        if semaphore.locked():
            raise AppError(429, "overloaded", RETRY_AFTER)
        await semaphore.acquire()
        try:
            try:
                vector = await asyncio.wait_for(asyncio.to_thread(
                    _work, request.app.state.embedder, file.file,
                    file.content_type, config.emb_dimension),
                    timeout=config.emb_inference_to_sec)
            except asyncio.TimeoutError:
                raise AppError(503, "inference_timeout", RETRY_AFTER) from None
            return JSONResponse({"model_name": config.emb_model_name, "embedding": vector})
        finally:
            semaphore.release()
            await file.close()

    return app

"""Единый формат ошибок: {"error":{"code":"..."}} и ничего больше

В тело ответа никогда не попадают ввод пользователя, текст исключений,
имя файла, заголовки и пути. Только фиксированный код.
"""
from __future__ import annotations

import json

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import Response

ERROR_CODE_SCOPE_KEY = "embeddings.error_code"  # для журнала: код ошибки запроса
RETRY_AFTER = {"Retry-After": "1"}


class AppError(Exception):
    """Ошибка приложения с HTTP-статусом и фиксированным кодом."""

    def __init__(self, status: int, code: str, headers: dict[str, str] | None = None):
        super().__init__(code)  # в сообщении только код
        self.status = status
        self.code = code
        self.headers = headers or {}


def error_response(status: int, code: str, headers: dict[str, str] | None = None) -> Response:
    body = json.dumps({"error": {"code": code}}, separators=(",", ":")).encode("utf-8")
    all_headers = {"Cache-Control": "no-store"}
    all_headers.update(headers or {})
    return Response(body, status_code=status, media_type="application/json", headers=all_headers)


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(request: Request, exc: AppError) -> Response:
        request.scope[ERROR_CODE_SCOPE_KEY] = exc.code
        return error_response(exc.status, exc.code, exc.headers)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException) -> Response:
        if exc.status_code == 404:
            status, code, headers = 404, "not_found", None
        elif exc.status_code == 405:
            status, code, headers = 405, "method_not_allowed", {"Allow": "POST"}
        elif exc.status_code == 413:
            status, code, headers = 413, "payload_too_large", None
        elif exc.status_code == 503:  # тело не получено вовремя
            status, code, headers = 503, "inference_timeout", RETRY_AFTER
        elif exc.status_code == 400:
            status, code, headers = 400, "invalid_multipart", None
        else:
            status, code, headers = 500, "inference_failed", None
        request.scope[ERROR_CODE_SCOPE_KEY] = code
        return error_response(status, code, headers)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> Response:
        # Стандартный ответ FastAPI отражает ввод, поэтому заменяем его.
        request.scope[ERROR_CODE_SCOPE_KEY] = "invalid_fields"
        return error_response(422, "invalid_fields")
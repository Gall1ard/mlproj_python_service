"""Проверки запроса на границе ASGI, до чтения и разбора тела.

Порядок: токен -> готовность -> заявленный размер -> свободный слот.
Слот занят с начала чтения тела и до фактического окончания инференса.
"""
from __future__ import annotations

import asyncio
import secrets

from starlette.exceptions import HTTPException

from app.core.config import Config
from app.core.errors import ERROR_CODE_SCOPE_KEY, RETRY_AFTER, error_response

EMBEDDINGS_PATH = "/v1/embeddings"
SLOT_SCOPE_KEY = "embeddings.slot"

MAX_FILE_BYTES = 160 * 1024 * 1024
MAX_BODY_BYTES = MAX_FILE_BYTES + 64 * 1024


class Slot:
    """Одно место обработки. Освобождается ровно один раз."""

    def __init__(self, semaphore: asyncio.Semaphore):
        self._semaphore = semaphore
        self.handed_off = False

    def release(self) -> None:
        self._semaphore.release()

    def hand_off(self, task: asyncio.Task) -> None:
        """Передаёт слот вычислению: он освободится, когда остановится поток."""
        self.handed_off = True

        def _done(finished: asyncio.Task) -> None:
            self.release()
            if not finished.cancelled():
                finished.exception()  # ошибка после таймаута уже никому не нужна

        task.add_done_callback(_done)


class GuardMiddleware:
    def __init__(self, app, config: Config):
        self.app = app
        self.config = config

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or _route_path(scope) != EMBEDDINGS_PATH:
            return await self.app(scope, receive, send)

        async def reject(status: int, code: str, headers: dict[str, str] | None = None):
            scope[ERROR_CODE_SCOPE_KEY] = code
            await error_response(status, code, headers)(scope, receive, send)

        if not self._authorized(scope):
            return await reject(401, "unauthorized")
        if scope["method"] != "POST":
            return await self.app(scope, receive, send)

        state = scope["app"].state
        if not state.ready:
            return await reject(503, "model_unavailable", RETRY_AFTER)
        if _content_length(scope) > MAX_BODY_BYTES:
            return await reject(413, "payload_too_large")

        semaphore: asyncio.Semaphore = state.semaphore
        if semaphore.locked():
            return await reject(429, "overloaded", RETRY_AFTER)
        await semaphore.acquire()
        slot = scope[SLOT_SCOPE_KEY] = Slot(semaphore)
        try:
            await self.app(scope, self._limited(receive), send)
        finally:
            if not slot.handed_off:
                slot.release()

    def _authorized(self, scope) -> bool:
        token = self.config.emb_service_token
        if not token:
            return True
        # Сравниваются байты: compare_digest падает на не-ASCII строках.
        values = [value for name, value in scope["headers"] if name == b"x-internal-token"]
        return len(values) == 1 and secrets.compare_digest(values[0], token.encode("utf-8"))

    def _limited(self, receive):
        """Ограничивает размер тела и общее время его приёма."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.config.emb_body_to_sec
        received = 0
        complete = False

        async def limited_receive():
            nonlocal received, complete
            if complete:
                return await receive()  # дальше только ожидание disconnect
            try:
                message = await asyncio.wait_for(receive(), max(0, deadline - loop.time()))
            except asyncio.TimeoutError:
                raise HTTPException(503) from None
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > MAX_BODY_BYTES:
                    raise HTTPException(413)
                complete = not message.get("more_body", False)
            return message

        return limited_receive


def _route_path(scope) -> str:
    """Путь без root_path, так же, как его видит роутер."""
    path, root = scope["path"], scope.get("root_path", "")
    if root and path.startswith(root + "/"):
        return path[len(root):]
    return path


def _content_length(scope) -> int:
    for name, value in scope["headers"]:
        if name == b"content-length" and value.isdigit():
            return int(value)
    return 0

"""Контрактные тесты с подменной моделью: веса не нужны."""
import asyncio
import io
import threading
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core import guard
from app.core.config import Config
from app.factory import create_app

URL = "/v1/embeddings"


class FakeModel:
    def __init__(self):
        self.gate = threading.Event()
        self.gate.set()
        self.lock = threading.Lock()
        self.running = self.peak = 0

    def embed(self, image):
        with self.lock:
            self.running += 1
            self.peak = max(self.peak, self.running)
        self.gate.wait(10)
        with self.lock:
            self.running -= 1
        return [0.6, 0.0, -0.8]


def make_app(model=None, **overrides):
    values = dict(emb_service_token=None, emb_model_name="fixture-v1", emb_dimension=3,
                  emb_model_path=Path("unused.pth"), emb_inference_to_sec=5,
                  emb_max_concur_reqs=1)
    values.update(overrides)
    return create_app(Config(**values), model or FakeModel())


def picture(fmt="JPEG", **options):
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), "red").save(buffer, fmt, **options)
    return buffer.getvalue()


def upload(data=None, mime="image/jpeg"):
    return {"file": ("image.jpg", data or picture(), mime)}


@pytest.fixture
def client():
    with TestClient(make_app()) as c:
        yield c


def code(response):
    return response.json()["error"]["code"]


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_success(client, fmt):
    response = client.post(URL, files=upload(picture(fmt), f"image/{fmt.lower()}"))
    assert response.status_code == 200
    assert response.json() == {"model_name": "fixture-v1", "embedding": [0.6, 0.0, -0.8]}


def test_animated_image_rejected(client):
    data = picture("PNG", save_all=True, append_images=[Image.new("RGB", (32, 32), "blue")])
    assert code(client.post(URL, files=upload(data, "image/png"))) == "invalid_image"


@pytest.mark.parametrize("name", ["", "other"])
def test_bad_model_name(client, name):
    response = client.post(URL, files=upload(), data={"model_name": name})
    assert (response.status_code, code(response)) == (422, "invalid_model_name")


@pytest.mark.parametrize("headers", [
    [], [("x-internal-token", "wrong")], [(b"x-internal-token", b"\xff")],
    [("x-internal-token", "secret"), ("x-internal-token", "secret")],
])
def test_unauthorized(headers):
    with TestClient(make_app(emb_service_token="secret")) as c:
        assert c.post(URL, files=upload(), headers=headers).status_code == 401


def test_token_checked_behind_root_path():
    with TestClient(make_app(emb_service_token="secret"), root_path="/api") as c:
        assert c.post("/api" + URL, files=upload()).status_code == 401


def test_file_limit(client, monkeypatch):
    data = picture()
    monkeypatch.setattr(guard, "MAX_FILE_BYTES", len(data))
    assert client.post(URL, files=upload(data)).status_code == 200
    response = client.post(URL, files=upload(data + b"\0"))
    assert (response.status_code, code(response)) == (413, "payload_too_large")


@pytest.mark.parametrize("chunked", [False, True])
def test_body_limit(client, monkeypatch, chunked):
    monkeypatch.setattr(guard, "MAX_BODY_BYTES", 100)
    body = b'--b\r\nContent-Disposition: form-data; name="file"; filename="a"\r\n\r\n' + b"x" * 200
    content = iter([body[:80], body[80:]]) if chunked else body
    response = client.post(URL, content=content,
                           headers={"content-type": "multipart/form-data; boundary=b"})
    assert (response.status_code, code(response)) == (413, "payload_too_large")
    assert client.post(URL, content=b"", headers={"content-type": "text/plain"}).status_code == 422


@pytest.mark.parametrize("enabled, status", [(False, 404), (True, 200)])
def test_docs_toggle(enabled, status):
    with TestClient(make_app(emb_enable_docs=enabled)) as c:
        for path in ("/docs", "/redoc", "/openapi.json"):
            assert c.get(path).status_code == status


def run_async(app, scenario):
    async def main():
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
                await scenario(c)
    asyncio.run(main())


def test_slot_held_until_timed_out_inference_stops():
    model = FakeModel()
    app = make_app(model, emb_inference_to_sec=1)

    async def scenario(c):
        model.gate.clear()
        first = await c.post(URL, files=upload())
        assert (first.status_code, code(first)) == (503, "inference_timeout")
        assert (await c.post(URL, files=upload())).status_code == 429
        model.gate.set()
        await asyncio.sleep(0.2)
        assert (await c.post(URL, files=upload())).status_code == 200
        assert model.peak == 1

    run_async(app, scenario)


def test_slow_upload_holds_slot_then_times_out():
    app = make_app(emb_body_to_sec=1)

    async def scenario(c):
        async def stalled():
            yield b"--b\r\n"
            await asyncio.sleep(3)

        slow = asyncio.create_task(c.post(
            URL, content=stalled(), headers={"content-type": "multipart/form-data; boundary=b"}))
        await asyncio.sleep(0.2)
        assert (await c.post(URL, files=upload())).status_code == 429
        started = time.monotonic()
        response = await slow
        assert (response.status_code, code(response)) == (503, "inference_timeout")
        assert time.monotonic() - started < 2
        assert (await c.post(URL, files=upload())).status_code == 200

    run_async(app, scenario)

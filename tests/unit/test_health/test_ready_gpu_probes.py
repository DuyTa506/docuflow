"""/health/ready also reports the OCR vLLM and the pipeline LLM.

Neither makes the API unready: reads, downloads and search work without the GPU,
and a 503 would pull the whole app out of rotation whenever vLLM reloads (~3 min).
A failure shows as ``status: degraded`` with HTTP 200; only Postgres, MinIO or
Temporal down gives 503.
"""

import asyncio
from unittest.mock import patch

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from serving import health
from serving.health import router

UP = {"ok": True}
DOWN = {"ok": False, "error": "ConnectError: connection refused to 127.0.0.1:8000"}


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def _ready(client, *, core=UP, ocr=UP, llm=UP):
    with (
        patch("serving.health._check_postgres", return_value=core),
        patch("serving.health._check_minio", return_value=UP),
        patch("serving.health._check_temporal", return_value=UP),
        patch("serving.health._check_ocr", return_value=ocr),
        patch("serving.health._check_llm", return_value=llm),
    ):
        return client.get("/health/ready")


def test_all_up_is_ok_and_lists_the_gpu_components(client):
    resp = _ready(client)
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["checks"]["ocr"] == {"ok": True}
    assert body["checks"]["llm"] == {"ok": True}


def test_ocr_down_is_degraded_but_still_ready(client):
    resp = _ready(client, ocr=DOWN)
    assert resp.status_code == 200
    assert resp.json()["status"] == "degraded"
    assert resp.json()["checks"]["ocr"] == {"ok": False}
    assert "127.0.0.1" not in resp.text  # the reason is logged, never served


def test_llm_down_is_degraded_but_still_ready(client):
    resp = _ready(client, llm=DOWN)
    assert resp.status_code == 200
    assert resp.json()["status"] == "degraded"


def test_core_down_is_still_503(client):
    resp = _ready(client, core=DOWN, ocr=DOWN)
    assert resp.status_code == 503


class _Transport(httpx.AsyncBaseTransport):
    def __init__(self, status=200, exc=None):
        self.status, self.exc, self.requests = status, exc, []

    async def handle_async_request(self, request):
        self.requests.append(request)
        if self.exc:
            raise self.exc
        return httpx.Response(self.status, json={})


def _probe(transport, url, headers=None):
    real = httpx.AsyncClient

    def client(**kwargs):
        assert kwargs["timeout"] <= 2.0
        return real(transport=transport, **kwargs)

    with patch("serving.health.httpx.AsyncClient", side_effect=client):
        return asyncio.run(health._probe(url, headers))


def test_probe_ok_on_2xx():
    assert _probe(_Transport(200), "http://127.0.0.1:8000/health") == {"ok": True}


def test_probe_fails_on_5xx_and_on_timeout():
    assert _probe(_Transport(503), "http://x/health")["ok"] is False
    slow = _Transport(exc=httpx.ReadTimeout("slow"))
    assert _probe(slow, "http://x/health")["ok"] is False


def test_ocr_probe_targets_the_vllm_health_route(monkeypatch):
    monkeypatch.setattr(health.settings, "vllm_server_url", "http://localhost:8000/v1")
    assert health._ocr_probe_url() == "http://localhost:8000/health"


def test_llm_probe_sends_the_key_but_never_logs_it(monkeypatch, caplog):
    monkeypatch.setattr(health.settings, "ai_provider", "openai")
    monkeypatch.setattr(health.settings, "ai_openai_base_url", "http://localhost:5011/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-very-secret")
    transport = _Transport(401)
    real = httpx.AsyncClient
    with patch(
        "serving.health.httpx.AsyncClient",
        side_effect=lambda **kw: real(transport=transport, **kw),
    ):
        result = asyncio.run(health._check_llm())

    (request,) = transport.requests
    assert str(request.url) == "http://localhost:5011/v1/models"
    assert request.headers["Authorization"] == "Bearer sk-very-secret"
    assert result["ok"] is False
    assert "sk-very-secret" not in str(result)
    assert "sk-very-secret" not in caplog.text


def test_llm_probe_skipped_for_hosted_openai(monkeypatch):
    """No base URL means api.openai.com: not ours to probe on every readiness check."""
    monkeypatch.setattr(health.settings, "ai_provider", "openai")
    monkeypatch.setattr(health.settings, "ai_openai_base_url", "")
    assert asyncio.run(health._check_llm()) == {"ok": True, "skipped": True}

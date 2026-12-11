"""Liveness, readiness, and host-capacity probes.

``/health/live`` is process-up. ``/health/ready`` checks PostgreSQL, MinIO and
Temporal so systemd/compose do not send traffic at a half-started API. It also
probes the OCR vLLM and the pipeline LLM, but those only turn the status to
``degraded`` (still HTTP 200): reads, downloads and search work without the GPU,
and vLLM reloading (~3 min) must not take the whole app out of rotation.
``/health/capacity`` is the operator view of GPU leases and admission slots.
"""

from __future__ import annotations

import asyncio
import logging
import os

import httpx
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import text

from api.dependencies import require_role
from config.settings import settings

logger = logging.getLogger(__name__)

router = APIRouter(tags=["health"])

# Readiness is polled; a hung GPU server must not hang the probe.
_PROBE_TIMEOUT_S = 2.0


@router.get("/health/live")
async def health_live():
    return {"status": "ok"}


def _check_postgres() -> dict:
    from data.database import get_db_manager

    try:
        with get_db_manager().session() as db:
            db.execute(text("SELECT 1"))
        return {"ok": True}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:200]}


def _check_minio() -> dict:
    try:
        from services.object_storage import get_object_storage

        storage = get_object_storage()
        storage.ensure_bucket()
        return {"ok": True}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:200]}


async def _check_temporal() -> dict:
    try:
        from temporalio.service import RPCError, RPCStatusCode

        from services.pipeline.temporal_client import get_temporal_client

        client = await get_temporal_client()
        handle = client.get_workflow_handle("__docuflow_health_probe__")
        try:
            await handle.describe()
        except RPCError as exc:
            if exc.status != RPCStatusCode.NOT_FOUND:
                return {"ok": False, "error": str(exc)[:200]}
        return {"ok": True}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:200]}


async def _probe(url: str, headers: dict | None = None) -> dict:
    """GET ``url``; any 2xx/3xx is up. The error names the URL, never the headers."""
    try:
        async with httpx.AsyncClient(timeout=_PROBE_TIMEOUT_S) as client:
            resp = await client.get(url, headers=headers or {})
        if resp.status_code < 400:
            return {"ok": True}
        return {"ok": False, "error": f"HTTP {resp.status_code} from {url}"}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__} from {url}: {str(exc)[:150]}"}


def _ocr_probe_url() -> str:
    """vLLM serves /health at the root, outside the API-key guard on /v1."""
    base = settings.vllm_server_url.rstrip("/")
    return f"{base.removesuffix('/v1')}/health"


async def _check_ocr() -> dict:
    return await _probe(_ocr_probe_url())


async def _check_llm() -> dict:
    if settings.ai_provider.strip().lower() == "ollama":
        return await _probe(f"{settings.ai_ollama_base_url.rstrip('/')}/api/tags")
    base = settings.ai_openai_base_url.rstrip("/")
    if not base:  # the hosted OpenAI API: not ours to probe on every readiness poll
        return {"ok": True, "skipped": True}
    # The openai client reads the same variable.
    key = os.environ.get("OPENAI_API_KEY")
    return await _probe(f"{base}/models", {"Authorization": f"Bearer {key}"} if key else None)


# Down → 503. The GPU servers are reported but only degrade the status (see top).
_CORE = ("postgres", "minio", "temporal")


@router.get("/health/ready")
async def health_ready():
    temporal, ocr, llm = await asyncio.gather(_check_temporal(), _check_ocr(), _check_llm())
    checks = {
        "postgres": _check_postgres(),
        "minio": _check_minio(),
        "temporal": temporal,
        "ocr": ocr,
        "llm": llm,
    }
    # Anyone who can reach the port may call this, so it says which dependency is
    # down but never why — the reason (hosts, ports, driver errors) is logged instead.
    for name, item in checks.items():
        if not item.get("ok"):
            logger.warning("Readiness: %s is down: %s", name, item.get("error"))
    public = {name: {"ok": bool(item.get("ok"))} for name, item in checks.items()}
    if not all(public[name]["ok"] for name in _CORE):
        raise HTTPException(status_code=503, detail={"status": "not_ready", "checks": public})
    status = "ok" if all(item["ok"] for item in public.values()) else "degraded"
    return {"status": status, "checks": public}


@router.get("/health/capacity", dependencies=[Depends(require_role("ADMIN"))])
def health_capacity():
    # Plain def: FastAPI threads it, so the nvidia-smi subprocess and the
    # admission query never block the event loop.
    from data.database import get_db_manager
    from services.gpu_lease import gpu_snapshot, lease_status
    from services.pipeline.admission import admission_snapshot

    with get_db_manager().session() as db:
        admission = admission_snapshot(db)
    return {
        "status": "ok",
        "admission": admission,
        "gpu": gpu_snapshot(),
        "leases": lease_status(),
        "host": {
            "api_port": settings.api_port,
            "ocr_use_temporal": settings.ocr_use_temporal,
            "max_upload_bytes": settings.max_upload_bytes,
        },
    }

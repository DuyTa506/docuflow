"""
DocuFlow API — application shell.

Instantiates the FastAPI app, registers all v2 routers,
and runs the startup initialisation.  No endpoint logic lives here.
"""

import logging
import os

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.dependencies import reviewer_write_guard
from config.settings import settings
from data.database import init_database
from services.pipeline.admission import AdmissionRejected, http_exception
from serving.health import router as health_router
from serving.security import (
    AuthStaleHeaderMiddleware,
    NulByteGuard,
    SecurityHeadersMiddleware,
    install_access_log_redaction,
)
from serving.routers import (
    auth_router,
    catalog_router,
    documents_router,
    events_router,
    keywords_router,
    main_content_router,
    pipeline_router,
    research_router,
    search_router,
    summarization_router,
    tasks_router,
    translation_router,
    tree_index_router,
)
from serving.routers.analysis_router import router as analysis_router
from serving.routers.digest_router import router as digest_router
from serving.routers.integration_router import router as integration_router
from serving.routers.review_router import router as review_router
from serving.spa import mount_spa

# ── Logging ─────────────────────────────────────────────────────────
# uvicorn configures only its own loggers, and they do not propagate; without a
# root handler every app logger.info was dropped. basicConfig leaves uvicorn's
# loggers alone and does nothing if a root handler already exists.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
install_access_log_redaction()

# ── Create FastAPI app ──────────────────────────────────────────────

def _flag(env, name: str) -> bool:
    return env.get(name, "").strip().lower() in ("1", "true", "yes")


def _api_docs_enabled(env=os.environ) -> bool:
    """Swagger is off in production; DOCUFLOW_API_DOCS=1 turns it back on."""
    return not _flag(env, "DOCUFLOW_PROD") or _flag(env, "DOCUFLOW_API_DOCS")


_docs = _api_docs_enabled()

workflow_app = FastAPI(
    title="DocuFlow API",
    description="OCR processing + library management AI services",
    version="2.0.0",
    docs_url="/docs" if _docs else None,
    redoc_url="/redoc" if _docs else None,
    openapi_url="/openapi.json" if _docs else None,
)


def _cors_origins() -> list[str]:
    raw = (settings.cors_allow_origins or "").strip()
    if raw == "*":
        return ["*"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


# ── CORS ─────────────────────────────────────────────────────────────
# The SPA is served from this origin, so by default no other origin is granted
# anything. CORS_ALLOW_ORIGINS opts specific origins in.

# Fe-Library's interceptor sends ngrok-skip-browser-warning on every request.
CORS_ALLOW_HEADERS = ["Authorization", "Content-Type", "X-API-Key", "ngrok-skip-browser-warning"]

_origins = _cors_origins()
if _origins:
    workflow_app.add_middleware(
        CORSMiddleware,
        allow_origins=_origins,
        allow_credentials=_origins != ["*"],
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=CORS_ALLOW_HEADERS,
        # A cross-origin FE can only read this header if it is exposed.
        expose_headers=["X-Auth-Stale"],
    )

workflow_app.add_middleware(NulByteGuard)
workflow_app.add_middleware(AuthStaleHeaderMiddleware)
# Added last, so it is outermost: it also stamps CORS preflights and error pages.
workflow_app.add_middleware(SecurityHeadersMiddleware)


# ── Register all routers ────────────────────────────────────────────

workflow_app.include_router(health_router)


@workflow_app.exception_handler(AdmissionRejected)
async def _admission_rejected_handler(_request: Request, exc: AdmissionRejected):
    http = http_exception(exc)
    return JSONResponse(
        status_code=http.status_code,
        content=http.detail,
        headers=dict(http.headers or {}),
    )


@workflow_app.exception_handler(ValueError)
async def _value_error_handler(_request: Request, exc: ValueError):
    """psycopg2 refuses a NUL byte with a bare ValueError; that is bad input, not a crash."""
    if "NUL" in str(exc):
        return JSONResponse(status_code=400, content={"detail": "Invalid character in request"})
    raise exc


for _router in [
    auth_router,
    documents_router,
    tasks_router,
    translation_router,
    summarization_router,
    main_content_router,
    keywords_router,
    research_router,
    catalog_router,
    search_router,
    tree_index_router,
    digest_router,
    analysis_router,
    pipeline_router,
    events_router,
    integration_router,
    review_router,
]:
    # Every router serving a document route gets the reviewer write guard, so a
    # reviewer's writes are refused unless services/document_access allows them.
    _serves_documents = any(
        getattr(r, "path", "").startswith("/api/v2/documents") for r in _router.routes
    )
    workflow_app.include_router(
        _router, dependencies=[Depends(reviewer_write_guard)] if _serves_documents else None
    )


# ── Startup ─────────────────────────────────────────────────────────


@workflow_app.on_event("startup")
async def startup_event():
    """Initialize database tables + seed sequences on startup."""
    init_database()

    # In-process asyncio tasks died with the previous process — fail their
    # DB rows now so documents don't sit at RUNNING/IN_PROGRESS forever.
    from data.database import get_db_manager
    from services.task_manager import fail_orphaned_tasks

    with get_db_manager().session() as db:
        swept = fail_orphaned_tasks(db)
    if swept:
        print(f"Failed {swept} orphaned task/translation row(s) from previous run")

    try:
        from services.pipeline.job_queue import drain_waiting_queues

        await drain_waiting_queues()
    except Exception as exc:
        print(f"WARNING: waiting-job drain skipped: {exc}")

    # Say so loudly at boot rather than letting a DOCX export quietly drop its
    # formulas weeks later.
    from utils.native_deps import log_native_dependency_warnings

    for message in log_native_dependency_warnings():
        print(f"WARNING: {message}")

    print("DocuFlow API initialized")


# ── Discovery endpoint ───────────────────────────────────────────────
# On /api rather than /, because / now belongs to the frontend: users type the
# server's address and expect the app, not a JSON index.


@workflow_app.get("/api")
def root():
    """API root — endpoint discovery."""
    return {
        "name": "DocuFlow API",
        "version": "2.0.0",
        "endpoints": {
            "auth": "/api/v2/auth/*",
            "documents": "/api/v2/documents/*",
            "tasks": "/api/v2/tasks/*",
            "translations": "/api/v2/documents/{id}/translations",
            "summaries": "/api/v2/documents/{id}/summaries",
            "main_content": "/api/v2/documents/{id}/main-content",
            "keywords": "/api/v2/documents/{id}/keywords",
            "research_directions": "/api/v2/documents/{id}/research-directions",
            "digest_json": "POST /api/v2/documents/{id}/digest",
            "digest_download": "GET  /api/v2/documents/{id}/digest/download",
            "analysis": "POST /api/v2/documents/{id}/analysis",
            "pipeline_status": "GET  /api/v2/documents/{id}/pipeline-status",
            "search": "/api/v2/search?q=...",
            "integration": "/api/v2/integration/* (X-API-Key; library systems)",
        },
    }


# ── Frontend ─────────────────────────────────────────────────────────
# Last, because it claims every path the routers above did not: one origin for
# app and API is what lets the frontend address the API relatively, and a
# relative URL is the only one that is correct from a LAN IP, a port-forward
# and a hostname at the same time.

mount_spa(workflow_app)


# Export app for uvicorn
app = workflow_app

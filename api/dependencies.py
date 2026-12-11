"""
API Dependencies — Dependency injection for FastAPI.

Provides reusable dependencies for:
- Database sessions
- JWT authentication
- Role-based access control
- LLM client factory
"""

from typing import Callable, Generator, Optional

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from config.settings import settings
from data.database import get_db_manager
from data.db_models import Document, Task, User
from services.document_access import REVIEWER, can_see, reviewer_may_call, visible_documents

# OAuth2 scheme — token URL matches the login endpoint
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v2/auth/login", auto_error=False)


# ── Database dependency ─────────────────────────────────────────────


def get_db() -> Generator:
    """Dependency for database session."""
    db_manager = get_db_manager()
    db = db_manager.SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ── Authentication dependencies ─────────────────────────────────────


def get_optional_admin(
    token: Optional[str] = Depends(oauth2_scheme),
    db: Session = Depends(get_db),
) -> Optional[User]:
    """The caller if they hold a valid token of an ACTIVE ADMIN, else None.

    For endpoints open to everyone that do more for an admin (``/auth/register``):
    a missing, bad or non-admin token is simply anonymous, never an error.
    """
    from services.auth_service import AuthService

    if not token:
        return None
    payload = AuthService().decode_token(token)
    if not payload or not payload.get("sub"):
        return None
    user = db.query(User).filter(User.id == payload["sub"]).first()
    if user is None or user.status != "ACTIVE" or user.role != "ADMIN":
        return None
    return user


def get_current_user(
    request: Request,
    token: str = Depends(oauth2_scheme),
    db: Session = Depends(get_db),
) -> User:
    """
    Decode JWT and return the authenticated User.

    Plain ``def``: FastAPI runs it in the threadpool, so the users-table lookup
    on every request never blocks the event loop.

    When the token's role/group claim no longer matches the DB (an admin changed
    it), ``request.state.auth_stale`` is set; ``AuthStaleHeaderMiddleware`` turns
    that into ``X-Auth-Stale: 1`` so the FE knows to call ``POST /auth/refresh``.

    Raises 401 if token is missing / invalid / user not found.
    """
    from services.auth_service import AuthService

    if token is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )

    auth = AuthService()
    payload = auth.decode_token(token)
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_id: str = payload.get("sub")
    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token payload",
        )

    user = db.query(User).filter(User.id == user_id).first()
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found",
        )

    if user.status != "ACTIVE":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Account is {user.status}",
        )

    if payload.get("role") != user.role or payload.get("group") != user.group:
        request.state.auth_stale = True

    return user


def get_authorized_document(document_id: str, user: User, db: Session) -> Document:
    """Return document if it exists and the user may access it (services/document_access)."""
    from data.repositories import DocumentRepository

    doc = DocumentRepository(db).get(document_id)
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    if not can_see(user, doc):
        # Same answer as a missing document: a 403 would confirm that the id exists
        # and let anyone enumerate other users' documents.
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    return doc


def sanitize_task_payload(payload: dict, user: User) -> dict:
    sanitized = dict(payload)
    # Always enforce the public structured allow-list; private estimator state
    # is never accepted from callers or serialized here.
    from services.eta import sanitize_eta, sanitize_progress_meta

    sanitized["progress_meta"] = sanitize_progress_meta(payload.get("progress_meta"))
    sanitized["eta"] = sanitize_eta(payload.get("eta"))
    if user.role != "ADMIN" and payload.get("error"):
        err = payload["error"]
        first_line = err.splitlines()[0] if err else ""
        sanitized["error"] = first_line[:500] if first_line else "Task failed"
    return sanitized


def list_authorized_tasks(
    db: Session,
    user: User,
    document_id: Optional[str] = None,
) -> list:
    """List tasks visible to the user."""
    query = db.query(Task)
    if document_id:
        get_authorized_document(document_id, user, db)
        query = query.filter(Task.document_id == document_id)
    elif visible_documents(user) is not None:
        query = query.join(Document, Task.document_id == Document.id).filter(
            visible_documents(user)
        )
    tasks = query.order_by(Task.created_at.desc()).all()
    from services.task_manager import TaskManager

    for task in tasks:
        TaskManager.refresh_eta_state(db, task)
    return [
        sanitize_task_payload(TaskManager.serialize_task(task, include_result=False), user)
        for task in tasks
    ]


def require_role(*roles: str) -> Callable:
    """
    Returns a dependency that ensures the current user has one of the
    specified roles.

    Usage::

        @router.get("/admin-only", dependencies=[Depends(require_role("ADMIN"))])
        async def admin_endpoint(): ...
    """

    async def _check_role(user: User = Depends(get_current_user)) -> User:
        if user.role not in roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user.role}' not authorized. Required: {', '.join(roles)}",
            )
        return user

    return _check_role


async def reviewer_write_guard(request: Request, user: User = Depends(get_current_user)) -> None:
    """Refuse a reviewer every document write except the digest, approval and library push.

    Mounted on every ``/api/v2/documents`` router (serving/workflow_api.py), so a
    new write route is closed to reviewers until it is added to the allow-list.
    """
    route = request.scope.get("route")
    if user.role == REVIEWER and not reviewer_may_call(request.method, getattr(route, "path", "")):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Người hiệu đính chỉ được sửa tổng thuật và phê duyệt",
        )


# ── LLM client dependency ───────────────────────────────────────────

_llm_cache: dict = {}


def get_llm_client():
    """
    Return a cached LLM client for AI services (translation, summarisation, etc.).

    The client is cached by (provider, model, ollama_base_url) so repeated calls
    within the same process never re-initialise the underlying HTTP session.
    """
    from core.pageindex.llm.client_factory import LLMClientFactory

    key = (
        settings.ai_provider,
        settings.ai_model,
        settings.ai_ollama_base_url,
        settings.ai_openai_base_url,
    )
    if key not in _llm_cache:
        _llm_cache[key] = LLMClientFactory.create_client(
            provider=settings.ai_provider,
            model=settings.ai_model,
            ollama_base_url=settings.ai_ollama_base_url,
            openai_base_url=settings.ai_openai_base_url,
            max_concurrent=settings.ai_max_concurrent_requests,
        )
    return _llm_cache[key]

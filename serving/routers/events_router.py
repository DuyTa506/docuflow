"""Server-Sent Events: push task status changes to the UI instantly.

GET /api/v2/events?token=<jwt>

A Postgres trigger (scripts/migrate_task_notify.py) NOTIFYs channel
'task_events' on every tasks INSERT/UPDATE — from ANY process (API or the
Temporal worker). This endpoint LISTENs and streams the payloads as SSE, so
the FE flips button states in <100ms instead of waiting for a polling tick.

Auth: EventSource cannot set headers, so the JWT rides a query parameter.
Non-admin users only receive events for documents they own.
"""

from __future__ import annotations

import asyncio
import json
import logging
import select as _select
import threading
import time
from typing import Callable, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse

from sqlalchemy.orm import Session

from api.dependencies import get_db
from config.settings import settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v2", tags=["events"])

_KEEPALIVE_SECONDS = 15
_QUEUE_MAX = 1000  # per stream; a client this far behind misses events, not memory
_RECONNECT_SECONDS = 1.0


def _authenticate(token: str, db: Session):
    """The account behind ``token``, as it is now — not as the token remembers it.

    A token outlives a demotion, a deactivation and a deletion; trusting its claims
    would keep an ex-admin's stream of every user's task events open until expiry.
    """
    from data.db_models import User
    from services.auth_service import AuthService

    payload = AuthService.decode_token(token)
    if not payload or not payload.get("sub"):
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    user = db.query(User).filter(User.id == payload["sub"]).first()
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    if user.status != "ACTIVE":
        raise HTTPException(status_code=403, detail="Account is not active")
    return user


def _event_visible_to(payload: dict, user_id: str, role: str, owner_cache: dict) -> bool:
    """ADMINs see everything; a REVIEWER tasks on LIBRARY-owned documents; others their own.

    ``owner_cache`` lives for one stream, so one role: it maps a document to its
    owner's id, or — for a reviewer — to the owner's group.
    """
    from services.document_access import REVIEWED_GROUP, REVIEWER

    if role == "ADMIN":
        return True
    document_id = payload.get("document_id")
    if not document_id:
        return False
    if document_id not in owner_cache:
        from data.database import get_db_manager
        from data.db_models import Document

        with get_db_manager().session() as db:
            doc = db.query(Document).filter(Document.id == document_id).first()
            if role == REVIEWER:
                owner_cache[document_id] = doc.user.group if doc and doc.user else None
            else:
                owner_cache[document_id] = doc.user_id if doc else None
    if role == REVIEWER:
        return owner_cache[document_id] == REVIEWED_GROUP
    return owner_cache[document_id] == user_id


def _sanitize_event(payload: dict) -> dict:
    from services.eta import sanitize_eta, sanitize_progress_meta

    allowed = {
        key: payload.get(key)
        for key in (
            "task_id",
            "document_id",
            "task_type",
            "status",
            "progress",
            "message",
            "started_at",
            "completed_at",
            "created_at",
            "updated_at",
        )
    }
    allowed["message"] = str(allowed.get("message") or "")[:500]
    allowed["progress_meta"] = sanitize_progress_meta(payload.get("progress_meta"))
    allowed["eta"] = sanitize_eta(payload.get("eta"))
    return allowed


def _pg_dsn() -> str:
    # SQLAlchemy URL → libpq DSN (strip the +driver suffix).
    return settings.database_url.replace("postgresql+psycopg2://", "postgresql://", 1)


def _listen_connection():
    import psycopg2
    import psycopg2.extensions

    conn = psycopg2.connect(_pg_dsn())
    conn.set_isolation_level(psycopg2.extensions.ISOLATION_LEVEL_AUTOCOMMIT)
    conn.cursor().execute("LISTEN task_events;")
    return conn


def _offer(queue: asyncio.Queue, item: Optional[dict]) -> None:
    try:
        queue.put_nowait(item)
    except asyncio.QueueFull:
        logger.warning("SSE stream %d events behind; dropping one", queue.qsize())


class TaskEventHub:
    """One LISTEN connection on one dedicated thread, shared by every SSE stream.

    Each stream used to park a blocking select() in the default executor, the
    pool every ``asyncio.to_thread`` shares, so 34 open tabs stalled
    exports/status for up to 15 s. The hub parses each notification once and
    fans it out to per-stream queues via ``loop.call_soon_threadsafe``. The
    thread closes the connection and exits once the last stream has gone.
    """

    def __init__(
        self,
        connect: Optional[Callable] = None,
        *,
        idle_check_seconds: float = 5.0,
    ):
        self._connect = connect or _listen_connection
        self._idle_check = idle_check_seconds
        self._lock = threading.Lock()
        self._subscribers: dict[asyncio.Queue, asyncio.AbstractEventLoop] = {}
        self._thread: Optional[threading.Thread] = None
        self.listening = False

    @property
    def running(self) -> bool:
        with self._lock:
            return self._thread is not None

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subscribers)

    def subscribe(self) -> asyncio.Queue:
        """A queue of payload dicts; ``None`` means the connection was lost."""
        queue: asyncio.Queue = asyncio.Queue(maxsize=_QUEUE_MAX)
        loop = asyncio.get_running_loop()
        with self._lock:
            self._subscribers[queue] = loop
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, name="sse-task-events", daemon=True
                )
                self._thread.start()
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        with self._lock:
            self._subscribers.pop(queue, None)

    def _stop_if_idle(self) -> bool:
        with self._lock:
            if self._subscribers:
                return False
            self._thread = None
            self.listening = False
            return True

    def _set_listening(self, value: bool) -> None:
        with self._lock:
            if self._thread is threading.current_thread():
                self.listening = value

    def _broadcast(self, item: Optional[dict]) -> None:
        with self._lock:
            targets = list(self._subscribers.items())
        for queue, loop in targets:
            try:
                loop.call_soon_threadsafe(_offer, queue, item)
            except RuntimeError:  # that stream's loop is closed
                pass

    def _run(self) -> None:
        while not self._stop_if_idle():
            try:
                conn = self._connect()
            except Exception:
                logger.exception("SSE: could not open the LISTEN connection")
                self._broadcast(None)
                time.sleep(_RECONNECT_SECONDS)
                continue
            try:
                self._set_listening(True)
                if self._pump(conn):
                    return
            except Exception:
                # End the streams: EventSource reconnects and the FE refetches.
                logger.exception("SSE: LISTEN connection lost")
                self._broadcast(None)
            finally:
                self._set_listening(False)
                try:
                    conn.close()
                except Exception:
                    pass

    def _pump(self, conn) -> bool:
        """Relay notifications until nobody listens (True) or the connection fails."""
        while True:
            ready, _, _ = _select.select([conn], [], [], self._idle_check)
            if not ready:
                if self._stop_if_idle():
                    return True
                continue
            conn.poll()
            while conn.notifies:
                note = conn.notifies.pop(0)
                try:
                    payload = json.loads(note.payload)
                except (ValueError, TypeError):
                    continue
                if isinstance(payload, dict):
                    self._broadcast(payload)


_hub = TaskEventHub()


async def _visible(payload: dict, user_id: str, role: str, owner_cache: dict) -> bool:
    document_id = payload.get("document_id")
    if role != "ADMIN" and document_id and document_id not in owner_cache:
        # A document's first event costs an owner lookup: keep it off the loop.
        return await asyncio.to_thread(_event_visible_to, payload, user_id, role, owner_cache)
    return _event_visible_to(payload, user_id, role, owner_cache)


async def _task_event_stream(user_id: str, role: str):
    queue = _hub.subscribe()
    owner_cache: dict = {}
    try:
        yield ": connected\n\n"
        while True:
            try:
                payload = await asyncio.wait_for(queue.get(), _KEEPALIVE_SECONDS)
            except asyncio.TimeoutError:
                yield ": keepalive\n\n"
                continue
            if payload is None:
                return  # LISTEN connection lost; the client reconnects
            if await _visible(payload, user_id, role, owner_cache):
                public = _sanitize_event(payload)
                yield f"event: task\ndata: {json.dumps(public, ensure_ascii=False)}\n\n"
    finally:
        _hub.unsubscribe(queue)


@router.get("/events")
def task_events(
    token: str = Query(..., description="JWT access token"),
    db: Session = Depends(get_db),
):
    user = _authenticate(token, db)
    if not settings.database_url.startswith("postgresql"):
        raise HTTPException(status_code=501, detail="SSE requires PostgreSQL")
    user_id, role = user.id, user.role
    db.close()  # the stream is long-lived; do not hold a pooled connection for it
    return StreamingResponse(
        _task_event_stream(user_id, role or ""),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

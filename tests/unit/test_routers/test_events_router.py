"""SSE events endpoint: token auth via query param (EventSource can't set
headers) and per-user event visibility (non-admins only see their own
documents' task events).
"""

from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

from serving.routers.events_router import _authenticate, _event_visible_to, _pg_dsn


class TestAuth:
    def test_valid_token_returns_the_current_account(self):
        db = MagicMock()
        db.query.return_value.filter.return_value.first.return_value = MagicMock(
            id="USR_001", status="ACTIVE", role="MEMBER"
        )
        with patch(
            "services.auth_service.AuthService.decode_token",
            return_value={"sub": "USR_001", "role": "ADMIN"},
        ):
            user = _authenticate("tok", db)
        assert user.id == "USR_001"
        assert user.role == "MEMBER"

    def test_invalid_token_401(self):
        with patch("services.auth_service.AuthService.decode_token", return_value=None):
            with pytest.raises(HTTPException) as exc:
                _authenticate("bad", MagicMock())
        assert exc.value.status_code == 401


class TestVisibility:
    def test_admin_sees_everything(self):
        assert _event_visible_to({"document_id": "DOC_9"}, "USR_1", "ADMIN", {})

    def test_owner_sees_own_document(self):
        cache = {"DOC_9": "USR_1"}
        assert _event_visible_to({"document_id": "DOC_9"}, "USR_1", "MEMBER", cache)

    def test_non_owner_blocked(self):
        cache = {"DOC_9": "USR_2"}
        assert not _event_visible_to({"document_id": "DOC_9"}, "USR_1", "MEMBER", cache)

    def test_owner_lookup_cached_from_db(self):
        fake_doc = MagicMock()
        fake_doc.user_id = "USR_1"
        session = MagicMock()
        session.__enter__ = MagicMock(return_value=session)
        session.__exit__ = MagicMock(return_value=False)
        session.query.return_value.filter.return_value.first.return_value = fake_doc

        cache: dict = {}
        with patch("data.database.get_db_manager") as mock_dbm:
            mock_dbm.return_value.session.return_value = session
            assert _event_visible_to({"document_id": "DOC_5"}, "USR_1", "MEMBER", cache)
        assert cache == {"DOC_5": "USR_1"}
        # second call hits the cache — no new session
        assert _event_visible_to({"document_id": "DOC_5"}, "USR_1", "MEMBER", cache)


def test_pg_dsn_strips_driver_suffix():
    with patch("serving.routers.events_router.settings") as mock_settings:
        mock_settings.database_url = "postgresql+psycopg2://u:p@h:5433/db"
        assert _pg_dsn() == "postgresql://u:p@h:5433/db"


# ── One LISTEN connection for the whole process ──────────────────────
#
# Each stream used to park a blocking select() in the default executor — the
# pool every asyncio.to_thread shares — so 34 open tabs starved exports/status
# for up to 15 s. The hub listens once, on its own thread, and fans out.

import asyncio
import json
import socket
import threading
from types import SimpleNamespace


class _FakeListenConn:
    """A psycopg2-like LISTEN connection backed by a socketpair."""

    def __init__(self):
        self._r, self._w = socket.socketpair()
        self.notifies: list = []
        self.closed = False

    def fileno(self):
        return self._r.fileno()

    def poll(self):
        data = self._r.recv(65536).decode()
        for line in filter(None, data.split("\n")):
            self.notifies.append(SimpleNamespace(payload=line))

    def notify(self, payload: str):
        self._w.sendall((payload + "\n").encode())

    def close(self):
        self.closed = True
        self._r.close()
        self._w.close()


def _hub_with_fake():
    from serving.routers.events_router import TaskEventHub

    conns: list[_FakeListenConn] = []

    def _connect():
        conn = _FakeListenConn()
        conns.append(conn)
        return conn

    return TaskEventHub(connect=_connect, idle_check_seconds=0.05), conns


async def _wait_for(predicate, timeout=2.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        assert asyncio.get_running_loop().time() < deadline, "timed out"
        await asyncio.sleep(0.01)


class TestTaskEventHub:
    def test_every_subscriber_gets_each_notification_over_one_connection(self):
        async def scenario():
            hub, conns = _hub_with_fake()
            queues = [hub.subscribe() for _ in range(40)]
            await _wait_for(lambda: len(conns) == 1 and hub.listening)
            conns[0].notify(json.dumps({"task_id": "T1", "document_id": "DOC_1"}))
            got = [await asyncio.wait_for(q.get(), 2) for q in queues]
            for q in queues:
                hub.unsubscribe(q)
            return got, conns

        got, conns = asyncio.run(scenario())
        assert len(conns) == 1
        assert all(item == {"task_id": "T1", "document_id": "DOC_1"} for item in got)

    def test_unparseable_payloads_are_dropped(self):
        async def scenario():
            hub, conns = _hub_with_fake()
            q = hub.subscribe()
            await _wait_for(lambda: hub.listening)
            conns[0].notify("not json")
            conns[0].notify(json.dumps({"task_id": "T2"}))
            item = await asyncio.wait_for(q.get(), 2)
            hub.unsubscribe(q)
            return item

        assert asyncio.run(scenario()) == {"task_id": "T2"}

    def test_the_listener_stops_and_closes_once_nobody_listens(self):
        async def scenario():
            hub, conns = _hub_with_fake()
            q = hub.subscribe()
            await _wait_for(lambda: hub.listening)
            hub.unsubscribe(q)
            await _wait_for(lambda: not hub.running)
            return conns

        conns = asyncio.run(scenario())
        assert conns[0].closed

    def test_streams_do_not_use_the_shared_executor(self):
        """Opening streams must not start one worker per stream anywhere."""
        before = threading.active_count()

        async def scenario():
            hub, _ = _hub_with_fake()
            queues = [hub.subscribe() for _ in range(40)]
            await _wait_for(lambda: hub.listening)
            during = threading.active_count()
            for q in queues:
                hub.unsubscribe(q)
            return during

        assert asyncio.run(scenario()) - before == 1


class TestTaskEventStream:
    def _collect(self, role, sends, *, chunks, keepalive=5.0):
        import importlib

        events_router = importlib.import_module("serving.routers.events_router")
        hub, conns = _hub_with_fake()

        async def scenario():
            out = []
            with (
                patch.object(events_router, "_hub", hub),
                patch.object(events_router, "_KEEPALIVE_SECONDS", keepalive),
            ):
                stream = events_router._task_event_stream("USR_1", role)
                out.append(await stream.__anext__())
                await _wait_for(lambda: hub.listening)
                for payload in sends:
                    conns[0].notify(json.dumps(payload))
                while len(out) < chunks:
                    out.append(await asyncio.wait_for(stream.__anext__(), 2))
                await stream.aclose()
            return out

        return asyncio.run(scenario()), hub

    def test_stream_sends_visible_events_and_keepalives_in_the_same_format(self):
        out, hub = self._collect(
            "ADMIN",
            [{"task_id": "T1", "document_id": "DOC_1", "status": "RUNNING", "progress": 5}],
            chunks=3,
            keepalive=0.2,
        )
        assert out[0] == ": connected\n\n"
        assert out[1].startswith("event: task\ndata: ")
        body = json.loads(out[1][len("event: task\ndata: ") :].strip())
        assert body["task_id"] == "T1" and body["status"] == "RUNNING"
        assert out[2] == ": keepalive\n\n"
        assert not hub.subscriber_count

    def test_stream_hides_other_users_documents(self):
        with patch(
            "serving.routers.events_router._event_visible_to",
            side_effect=lambda payload, *_a: payload["document_id"] == "MINE",
        ):
            out, _ = self._collect(
                "MEMBER",
                [
                    {"task_id": "T1", "document_id": "OTHER", "status": "RUNNING"},
                    {"task_id": "T2", "document_id": "MINE", "status": "RUNNING"},
                ],
                chunks=2,
            )
        assert '"task_id": "T2"' in out[1]

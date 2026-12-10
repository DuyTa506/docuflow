"""Route handlers must not run sync SQLAlchemy / MinIO / JSON work on the event loop.

FastAPI runs a plain ``def`` handler in its threadpool; an ``async def`` handler
runs on the loop, so one slow sync call there stalls every other request (6
translation previews took /auth/me from 3 ms to 177 ms median).
"""

import ast
import asyncio
import importlib
import inspect
import pathlib
from unittest.mock import MagicMock, patch

import pytest

from api.dependencies import get_current_user

# serving.routers re-exports each module's ``router`` under the module's own name.
auth_router = importlib.import_module("serving.routers.auth_router")
digest_router = importlib.import_module("serving.routers.digest_router")
documents_router = importlib.import_module("serving.routers.documents_router")
search_router = importlib.import_module("serving.routers.search_router")
tasks_router = importlib.import_module("serving.routers.tasks_router")
translation_router = importlib.import_module("serving.routers.translation_router")

ROOT = pathlib.Path(__file__).resolve().parents[3]

HOT_HANDLERS = [
    documents_router.list_documents,
    documents_router.get_document,
    documents_router.get_document_text,
    documents_router.get_document_pages,
    documents_router.get_page_image,
    documents_router.export_cache_status,
    documents_router.view_document_text_page,
    translation_router.list_translations,
    translation_router.get_translation,
    translation_router.view_translation_page,
    digest_router.get_digest,
    digest_router.get_digest_admin,
    digest_router.get_digest_termbase,
    digest_router.get_digest_kind,
    tasks_router.list_tasks,
    auth_router.login,
    auth_router.me,
    auth_router.list_users,
    search_router.search,
]


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


@pytest.mark.parametrize("handler", HOT_HANDLERS, ids=lambda h: h.__name__)
def test_hot_handler_is_sync_so_fastapi_threads_it(handler):
    assert not inspect.iscoroutinefunction(handler)


def test_current_user_dependency_runs_in_the_threadpool():
    """It queries the users table on every authenticated request."""
    assert not inspect.iscoroutinefunction(get_current_user)


def test_no_async_route_handler_without_an_await():
    """An ``async def`` handler that never awaits gains nothing and blocks the loop."""
    files = sorted((ROOT / "serving" / "routers").glob("*.py")) + [
        ROOT / "serving" / "workflow_api.py",
        ROOT / "serving" / "spa.py",
    ]
    offenders = []
    for path in files:
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.AsyncFunctionDef):
                continue
            routed = any(
                isinstance(d, ast.Call)
                and isinstance(d.func, ast.Attribute)
                and d.func.attr in {"get", "post", "put", "patch", "delete", "api_route"}
                for d in node.decorator_list
            )
            awaits = any(
                isinstance(n, (ast.Await, ast.AsyncFor, ast.AsyncWith)) for n in ast.walk(node)
            )
            if routed and not awaits:
                offenders.append(f"{path.name}:{node.lineno} {node.name}")
    assert offenders == []


def test_translation_preview_reads_the_row_off_the_event_loop(client):
    seen = []
    row = MagicMock(
        id="TRANS_001",
        document_id="DOC_001",
        target_language="vi",
        translated_content="Trang 1",
        translation_mode="flat",
        status="COMPLETED",
        created_at=None,
        updated_at=None,
    )

    def _get(*_a, **_k):
        seen.append(_on_event_loop())
        return row

    with (
        patch("serving.routers.translation_router.TranslationRepository") as MockRepo,
        patch("serving.routers.translation_router.DocumentRepository") as MockDocRepo,
    ):
        MockRepo.return_value.get.side_effect = _get
        MockDocRepo.return_value.count_pages.return_value = 1
        resp = client.get("/api/v2/documents/DOC_001/translations/TRANS_001?preview_pages=5")
    assert resp.status_code == 200
    assert seen == [False]


def test_documents_list_queries_off_the_event_loop(client):
    seen = []

    def _list(*_a, **_k):
        seen.append(_on_event_loop())
        return []

    with patch("serving.routers.documents_router.DocumentRepository") as MockRepo:
        MockRepo.return_value.list_for_user.side_effect = _list
        MockRepo.return_value.count_for_user.return_value = 0
        resp = client.get("/api/v2/documents")
    assert resp.status_code == 200
    assert seen == [False]


def test_task_status_reads_off_the_event_loop(client):
    """``get_task`` must await the Temporal reconcile, so its DB part goes to a thread."""
    seen = []

    def _status(*_a, **_k):
        seen.append(_on_event_loop())
        return {
            "task_id": "T1",
            "document_id": "DOC_001",
            "task_type": "EXTRACT",
            "status": "COMPLETED",
            "progress": 100,
        }

    with patch("serving.routers.tasks_router.task_manager") as mock_tm:
        mock_tm.get_status.side_effect = _status
        resp = client.get("/api/v2/tasks/T1")
    assert resp.status_code == 200
    assert seen == [False]

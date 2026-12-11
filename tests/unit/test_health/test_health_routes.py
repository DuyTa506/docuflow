from fastapi import FastAPI
from fastapi.testclient import TestClient

from serving.health import router


def test_live_returns_ok():
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    response = client.get("/health/live")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_capacity_runs_nvidia_smi_and_db_off_the_event_loop():
    """nvidia-smi (2 s timeout) and the admission query used to block every request."""
    import asyncio
    from unittest.mock import MagicMock, patch

    from api.dependencies import get_current_user

    def _on_loop() -> bool:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return False
        return True

    seen = {}

    def _gpu():
        seen["gpu"] = _on_loop()
        return {"available": False}

    def _admission(_db):
        seen["admission"] = _on_loop()
        return {}

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_current_user] = lambda: MagicMock(role="ADMIN")
    manager = MagicMock()
    with (
        patch("data.database.get_db_manager", return_value=manager),
        patch("services.gpu_lease.gpu_snapshot", side_effect=_gpu),
        patch("services.gpu_lease.lease_status", return_value={}),
        patch("services.pipeline.admission.admission_snapshot", side_effect=_admission),
    ):
        response = TestClient(app).get("/health/capacity")
    assert response.status_code == 200
    assert seen == {"gpu": False, "admission": False}

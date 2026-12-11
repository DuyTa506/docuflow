"""Tier 2 (API + workers in Docker) must reach the host GPU services.

vLLM (:8000) and llama.cpp (:5011) listen on 127.0.0.1 only, so a bridged
container calling host.docker.internal gets nothing back. The app services share
the host network instead and dial loopback, which keeps both GPU ports off the
LAN: only the API's 8022 listens beyond 127.0.0.1.
"""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
APP_SERVICES = ("api", "worker", "worker-extraction")


def _compose() -> dict:
    return yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))


def test_app_services_share_the_host_network():
    services = _compose()["services"]
    for name in APP_SERVICES:
        svc = services[name]
        assert svc.get("network_mode") == "host", name
        # Published ports and extra_hosts are meaningless (or rejected) on the host network.
        assert "ports" not in svc, name
        assert "extra_hosts" not in svc, name


def test_app_services_dial_loopback_for_every_dependency():
    services = _compose()["services"]
    for name in APP_SERVICES:
        env = services[name]["environment"]
        assert "@127.0.0.1:5433/" in env["DATABASE_URL"], name
        assert env["MINIO_ENDPOINT"] == "127.0.0.1:9000", name
        assert env["TEMPORAL_HOST"] == "127.0.0.1:7233", name
        assert "http://127.0.0.1:8000/v1" in env["VLLM_SERVER_URL"], name
        assert "http://127.0.0.1:5011/v1" in env["AI_OPENAI_BASE_URL"], name


def test_database_url_names_the_installed_driver():
    # requirements.txt ships psycopg2; a bare postgresql:// resolves to psycopg (v3) under
    # SQLAlchemy 2.1, which a freshly built image pulls in, and readiness then fails.
    services = _compose()["services"]
    for name in APP_SERVICES:
        assert services[name]["environment"]["DATABASE_URL"].startswith("postgresql+psycopg2://")
    example = (ROOT / "deploy/docker.env.example").read_text(encoding="utf-8")
    assert "DATABASE_URL=postgresql+psycopg2://" in example


def test_nothing_points_at_host_docker_internal():
    for rel in ("docker-compose.yml", "deploy/docker.env.example"):
        assert "host.docker.internal" not in (ROOT / rel).read_text(encoding="utf-8"), rel


def test_infra_ports_stay_on_loopback():
    for name, svc in _compose()["services"].items():
        for mapping in svc.get("ports", []):
            assert str(mapping).startswith("127.0.0.1:"), (name, mapping)


def test_api_container_listens_on_the_api_port():
    command = _compose()["services"]["api"]["command"]
    assert "--port ${API_PORT:-8022}" in command


def test_build_context_leaves_out_secrets_and_bulk_data():
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    for entry in (".env*", "backups", "SETUPS", "datasets", "E2E_Test", "*.rar"):
        assert entry in ignored, entry


def test_temporal_keeps_workflow_history_a_week():
    env = _compose()["services"]["temporal"]["environment"]
    assert env["DEFAULT_NAMESPACE_RETENTION"] == "168h"


def test_llama_compose_takes_its_api_key_from_the_environment():
    """The tracked llama compose file must not carry a key, not even as a fallback."""
    llms = yaml.safe_load((ROOT / "SETUPS/llms/docker-compose.yml").read_text(encoding="utf-8"))
    required = "${LLAMA_API_KEY:?"
    for name, svc in llms["services"].items():
        command = svc.get("command") or ""
        if "--api-key" in command:
            assert f"--api-key {required}" in command, name
        for entry in svc.get("environment") or []:
            if entry.startswith("LLAMA_API_KEY="):
                assert entry.startswith(f"LLAMA_API_KEY={required}"), name

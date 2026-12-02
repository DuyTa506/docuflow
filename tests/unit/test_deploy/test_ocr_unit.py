"""OCR runs as its own systemd unit, so a backend restart no longer kills it.

When start.sh spawned vLLM itself, every API restart (deploy, crash, reboot
race) took OCR down too and cost a 3-minute model reload.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEPLOY = ROOT / "deploy"


def _unit(name: str) -> str:
    return (DEPLOY / f"{name}.service").read_text(encoding="utf-8")


def test_ocr_unit_restarts_itself():
    unit = _unit("docuflow-ocr")
    assert "ExecStart=@@DOCUFLOW_ROOT@@/serve_deepseek_ocr.sh" in unit
    assert "Restart=always" in unit
    # vLLM's EngineCore child holds the VRAM; stopping must take the whole group.
    assert "KillMode=control-group" in unit


def test_backend_leaves_ocr_to_its_unit():
    unit = _unit("docuflow-backend")
    assert "Environment=DOCUFLOW_OCR_EXTERNAL=1" in unit
    assert "docuflow-ocr.service" in unit
    # Wants, not Requires: the API must stay up while OCR reloads.
    assert "Requires=docuflow-ocr" not in unit


def test_start_sh_skips_spawn_and_watchdog_when_external():
    script = (ROOT / "start.sh").read_text(encoding="utf-8")
    assert 'DOCUFLOW_OCR_EXTERNAL:-0}" == "1"' in script


def test_every_autostart_script_knows_the_ocr_unit():
    for name in ("install-autostart.sh", "start-autostart.sh", "stop-autostart.sh", "uninstall-autostart.sh"):
        assert "docuflow-ocr" in (DEPLOY / name).read_text(encoding="utf-8"), name

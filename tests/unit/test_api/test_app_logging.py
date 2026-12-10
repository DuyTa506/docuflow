"""The API must emit its own INFO logs.

uvicorn configures only its own loggers (which do not propagate), so with no root
handler every `logger.info` in services/ and serving/ was silently dropped.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

PROBE = """
import logging
import serving.workflow_api
logging.getLogger("services.some_service").info("app-info-reaches-the-journal")
"""


def test_app_info_logs_reach_stderr_with_a_timestamped_format():
    proc = subprocess.run(
        [sys.executable, "-c", PROBE], cwd=ROOT, capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    line = next(l for l in proc.stderr.splitlines() if "app-info-reaches-the-journal" in l)
    assert " INFO services.some_service: app-info-reaches-the-journal" in line


def test_uvicorn_keeps_its_own_log_config():
    """basicConfig must not take over loggers uvicorn configured before the import."""
    probe = (
        "import logging, logging.config\n"
        "from uvicorn.config import LOGGING_CONFIG\n"
        "logging.config.dictConfig(LOGGING_CONFIG)\n"
        "import serving.workflow_api\n"
        "logging.getLogger('uvicorn.error').info('uvicorn-line')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe], cwd=ROOT, capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    lines = [l for l in proc.stderr.splitlines() if "uvicorn-line" in l]
    assert len(lines) == 1  # not duplicated through the root handler
    assert lines[0].startswith("INFO:")  # uvicorn's own formatter

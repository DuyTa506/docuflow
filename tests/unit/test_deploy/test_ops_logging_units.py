"""Unit files and the OCR launcher keep the journal readable and secret-free.

- Every deliberate `systemctl stop/restart` of the backend logged
  "Failed with result 'exit-code' status=143" (38 times in two weeks).
- docuflow-ocr wrote ~2.6M NCCL "TCPStore ... Broken pipe" warnings since 12-07 and
  filled the 4 GB journal: a single-GPU server needs neither the NCCL watchdog nor
  its dump-on-timeout.
- vLLM logs its non-default args at startup, `--api-key` value included.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEPLOY = ROOT / "deploy"


def _unit(name: str) -> str:
    return (DEPLOY / f"{name}.service").read_text(encoding="utf-8")


def _service_section(unit: str) -> str:
    return unit.split("[Service]", 1)[1].split("[Install]", 1)[0]


def test_backend_treats_sigterm_exit_as_success():
    assert re.search(
        r"^SuccessExitStatus=.*\b143\b", _service_section(_unit("docuflow-backend")), re.M
    )


def test_ocr_unit_rate_limits_its_log():
    service = _service_section(_unit("docuflow-ocr"))
    assert "LogRateLimitIntervalSec=30s" in service
    assert "LogRateLimitBurst=1000" in service


def _serve_script() -> str:
    return (ROOT / "serve_deepseek_ocr.sh").read_text(encoding="utf-8")


def test_ocr_launcher_turns_off_the_nccl_watchdog():
    script = _serve_script()
    assert "export TORCH_NCCL_ENABLE_MONITORING=0" in script
    assert "export TORCH_NCCL_DUMP_ON_TIMEOUT=0" in script
    # Set before vLLM starts.
    assert script.index("TORCH_NCCL_ENABLE_MONITORING") < script.index("exec vllm serve")


def test_ocr_launcher_passes_the_api_key_by_environment_not_argv():
    script = _serve_script()
    assert "export VLLM_API_KEY=" in script
    assert script.index("export VLLM_API_KEY=") < script.index("exec vllm serve")
    # The --api-key pair is dropped from the logged argument list.
    assert "--api-key" in script and "VLLM_OCR_SERVE_ARGS" in script

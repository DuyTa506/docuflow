#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "$ROOT/scripts/conda_env.sh"
activate_docuflow_conda

# shellcheck disable=SC1091
source "$ROOT/scripts/vllm_ocr_config.sh"
vllm_ocr_build_serve_args

# vLLM logs its non-default args at startup, so the key goes by environment
# (vLLM reads VLLM_API_KEY) and the --api-key pair leaves the argument list.
export VLLM_API_KEY="$DOCUFLOW_VLLM_OCR_API_KEY"
args=()
skip_next=0
for arg in "${VLLM_OCR_SERVE_ARGS[@]}"; do
  if (( skip_next )); then skip_next=0; continue; fi
  if [[ "$arg" == "--api-key" ]]; then skip_next=1; continue; fi
  args+=("$arg")
done

# Single GPU: no peer for the NCCL watchdog to talk to. It logged a TCPStore
# "Broken pipe" warning per poll (~2.6M lines from 12-07, journal at its cap).
export TORCH_NCCL_ENABLE_MONITORING=0
export TORCH_NCCL_DUMP_ON_TIMEOUT=0

exec vllm serve "${args[@]}"

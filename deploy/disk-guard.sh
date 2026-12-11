#!/usr/bin/env bash
# Keep the NVMe root from filling up. Run hourly by docuflow-disk-guard.timer.
#
# With DISK_GUARD_MIN_FREE_GB or more free it does nothing, so the app keeps its
# hot set on the fast disk. Below that it reclaims, cheapest loss first:
#   1. temp files left by killed exports/extractions (tmp* older than a day);
#   2. documents idle for DISK_GUARD_ARCHIVE_DAYS go to the HDD archive now,
#      instead of after CACHE_ARCHIVE_DAYS (restored on the next read);
#   3. rebuildable package and build caches.
# Still low afterwards: a warning in the journal (journalctl -p warning).
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MIN_FREE_GB="${DISK_GUARD_MIN_FREE_GB:-30}"
ARCHIVE_DAYS="${DISK_GUARD_ARCHIVE_DAYS:-3}"
CHECK_PATH="${DISK_GUARD_PATH:-/}"
TMP_DIR="${DISK_GUARD_TMP:-/tmp}"
PYTHON="${DISK_GUARD_PYTHON:-$ROOT/.venv/bin/python}"

free_gb() { df -BG --output=avail "$CHECK_PATH" | tail -1 | tr -dc 0-9; }

before="$(free_gb)"
if (( before >= MIN_FREE_GB )); then
  echo "free ${before}G >= ${MIN_FREE_GB}G on $CHECK_PATH: nothing to do"
  exit 0
fi
echo "free ${before}G < ${MIN_FREE_GB}G on $CHECK_PATH: reclaiming"

find "$TMP_DIR" -maxdepth 1 -type f -user "$(id -un)" -name 'tmp*' -mmin +1440 -print -delete

"$PYTHON" "$ROOT/scripts/archive_cache.py" --days "$ARCHIVE_DAYS"

command -v uv >/dev/null && uv cache prune
command -v conda >/dev/null && conda clean --all -y -q
command -v docker >/dev/null && docker builder prune -f

after="$(free_gb)"
if (( after < MIN_FREE_GB )); then
  echo "<4>free still ${after}G < ${MIN_FREE_GB}G on $CHECK_PATH after reclaiming: needs a person"
else
  echo "free ${before}G -> ${after}G"
fi

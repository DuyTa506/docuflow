#!/usr/bin/env bash
# Off-host-capable backup: PostgreSQL dump + MinIO prefix copy + checksums.
#
# Usage:
#   bash scripts/backup.sh [BACKUP_ROOT]
#
# Writes BACKUP_ROOT/YYYYMMDD_HHMMSS (default root ./backups) and keeps the
# newest BACKUP_KEEP (default 7) such directories. Copy them off the GPU host
# (NAS, second disk, another LAN machine) — a backup that lives only on the
# same disk as postgres_data is not a backup.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STAMP="$(date +%Y%m%d_%H%M%S)"
# The systemd unit passes the backups root; writing straight into it overwrote
# one postgres.sql every night and left no history.
BACKUP_ROOT="${1:-$ROOT/backups}"
DEST="$BACKUP_ROOT/$STAMP"
mkdir -p "$DEST"

if [[ -f "$ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT/.env"
  set +a
fi

echo "Backing up to $DEST"

if docker ps --format '{{.Names}}' | grep -qx docuflow-postgres; then
  docker exec docuflow-postgres pg_dump -U "${POSTGRES_USER:-docuflow}" \
    "${POSTGRES_DB:-docuflow}" > "$DEST/postgres.sql"
else
  echo "docuflow-postgres is not running — skipping pg_dump" >&2
  exit 1
fi

# systemd has no `python` on PATH (the 12-01..12-03 runs died here).
PYTHON="$ROOT/.venv/bin/python"
[[ -x "$PYTHON" ]] || PYTHON="$(command -v python3)"
"$PYTHON" "$ROOT/scripts/backup_minio.py" "$DEST/minio"

(
  cd "$DEST"
  find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
)

# Keep the newest BACKUP_KEEP stamped directories; touch nothing else in the root.
find "$BACKUP_ROOT" -mindepth 1 -maxdepth 1 -type d -regextype posix-extended \
  -regex '.*/[0-9]{8}_[0-9]{6}' -printf '%f\n' | sort -r |
  tail -n +"$(( ${BACKUP_KEEP:-7} + 1 ))" |
  while read -r old; do rm -rf -- "${BACKUP_ROOT:?}/$old"; done

echo "Backup complete: $DEST"
echo "Copy this directory off-host, then: bash scripts/restore.sh $DEST"

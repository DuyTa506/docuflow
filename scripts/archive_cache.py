"""Move idle documents' files from MinIO to CACHE_ARCHIVE_DIR (services/cache_archive.py).

Run nightly by deploy/docuflow-cache-archive.timer. A document qualifies when none of
its files changed, and it was not read (its last_access marker), for CACHE_ARCHIVE_DAYS,
and no task of it is PENDING/RUNNING.

    python scripts/archive_cache.py            # archive what qualifies
    python scripts/archive_cache.py --dry-run  # only list it
    python scripts/archive_cache.py --restore DOC_003
"""

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import settings  # noqa: E402
from data.database import session_scope  # noqa: E402
from data.db_models import Task  # noqa: E402
from services.cache_archive import (  # noqa: E402
    archive_document,
    restore_document,
    stale_documents,
)
from services.object_storage import get_object_storage  # noqa: E402


def busy_documents() -> set:
    with session_scope() as db:
        rows = db.query(Task.document_id).filter(Task.status.in_(("PENDING", "RUNNING"))).all()
    return {r[0] for r in rows if r[0]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=float, default=settings.cache_archive_days)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--restore", metavar="DOC_ID")
    args = parser.parse_args()
    if not settings.cache_archive_dir:
        sys.exit("CACHE_ARCHIVE_DIR is not set")

    storage = get_object_storage()
    if args.restore:
        print(f"{args.restore}: {restore_document(storage, args.restore)} objects restored")
        return

    cutoff = datetime.now(timezone.utc) - timedelta(days=args.days)
    stale = stale_documents(
        storage.list_with_mtime("documents/"), cutoff=cutoff, busy=busy_documents()
    )
    print(f"{len(stale)} document(s) idle for {args.days:g} days: {' '.join(stale) or '-'}")
    if args.dry_run:
        return
    for doc_id in stale:
        try:
            print(f"{doc_id}: {archive_document(storage, doc_id)} objects archived")
        except Exception as exc:  # one bad document must not stop the rest
            print(f"{doc_id}: FAILED {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build the exports a renderer-version bump left cold, in the background.

Export PDF keys carry RENDERER_VERSION (core/pdf_render/geometry.py), so after a bump
every OCR/translation PDF is missing and the first downloader waits while the whole book
renders. This lists, for every EXTRACTED document and completed translation, the exports
post-extraction/-translation prebuild keeps (ExportService.warm_targets: the keys an
"auto" download reads) and builds those missing one at a time, at idle CPU/IO priority.
Run nightly by deploy/docuflow-warm-exports.timer; when nothing is missing it only lists.

Skipped: documents in the HDD archive (warming would restore them and undo the archive
every night) and documents with a PENDING/RUNNING task (a re-extraction drops exports;
one built from the old text must not outlive it).

    python scripts/warm_exports.py                        # dry run: list what is missing
    python scripts/warm_exports.py --apply                # build it
    python scripts/warm_exports.py --apply --doc DOC_015  # one document
"""

import argparse
import logging
import os
import shutil
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.pdf_render.geometry import RENDERER_VERSION  # noqa: E402
from data.database import session_scope  # noqa: E402
from data.db_models import DigitizedText, Document, Task, Translation  # noqa: E402
from services import cache_archive  # noqa: E402
from services.export_service import WarmTarget, export_service  # noqa: E402
from services.object_storage import get_object_storage  # noqa: E402
from utils.storage_keys import other_version_keys  # noqa: E402

logger = logging.getLogger("warm_exports")


@dataclass
class DocPlan:
    doc_id: str
    pages: int
    skip: str = ""  # archived | busy
    missing: list = field(default_factory=list)  # [[WarmTarget, estimated bytes or None]]


def lower_priority() -> None:
    """nice 19 plus the idle I/O class; threads and soffice started later inherit both."""
    os.nice(19)
    if shutil.which("ionice"):
        subprocess.run(["ionice", "-c", "3", "-p", str(os.getpid())], check=False)


def is_archived(doc_id: str) -> bool:
    """Whether the document's files sit in the HDD archive. Checks the archive file only:
    any MinIO read of an archived document's key would restore all of it."""
    path = cache_archive._archive_file(doc_id)
    return path is not None and path.exists()


@contextmanager
def archive_held(doc_id: str):
    """Hold the archive's per-document lock, so the nightly archive cannot move the
    document while we list or build it; yields whether it is archived already."""
    with cache_archive._doc_lock(doc_id):
        yield is_archived(doc_id)


def busy_documents(db) -> set:
    rows = db.query(Task.document_id).filter(Task.status.in_(("PENDING", "RUNNING"))).all()
    return {r[0] for r in rows if r[0]}


def source_stamp(db, doc_id: str, target: WarmTarget) -> tuple:
    """Changes when the text a target is built from does (re-extraction, uploaded fix)."""
    status = db.query(Document.processing_status).filter(Document.id == doc_id).scalar()
    if target.translation_id:
        q = db.query(Translation.updated_at).filter(Translation.id == target.translation_id)
    else:
        q = db.query(DigitizedText.updated_at).filter(DigitizedText.document_id == doc_id)
    return status, q.limit(1).scalar()


def human(n: float) -> str:
    for unit in ("B", "KB", "MB"):
        if n < 1024:
            return f"{int(n)} B" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def scan(storage) -> list:
    """Every EXTRACTED document's missing exports, each with an estimated size: its
    other-version copy if one is left, else pages x the median bytes/page of the same
    kind (then format) among exports already present."""
    plans, rates = [], defaultdict(list)
    with session_scope() as db:
        busy = busy_documents(db)
        docs = (
            db.query(Document)
            .filter(Document.processing_status == "EXTRACTED")
            .order_by(Document.id)
            .all()
        )
        for doc in docs:
            plan = DocPlan(doc.id, max(1, doc.total_pages or 0))
            plans.append(plan)
            if doc.id in busy:
                plan.skip = "busy"
                continue
            with archive_held(doc.id) as archived:
                if archived:
                    plan.skip = "archived"
                    continue
                # Listing never restores; only keys seen here are stat'ed.
                present = set(storage.list_keys(f"documents/{doc.id}/exports/"))
                present |= set(storage.list_keys(f"documents/{doc.id}/translations/"))
                for target in export_service.warm_targets(db, doc):
                    hit = next((k for k in (target.key, *target.alt_keys) if k in present), None)
                    if hit:
                        per_page = storage.stat_size(hit) / plan.pages
                        rates[target.kind].append(per_page)
                        rates[target.fmt].append(per_page)
                        continue
                    old = other_version_keys(target.key, present)
                    plan.missing.append([target, storage.stat_size(old[0]) if old else None])
    for plan in plans:
        for item in plan.missing:
            target, est = item
            if est is None:
                sample = rates.get(target.kind) or rates.get(target.fmt)
                item[1] = statistics.median(sample) * plan.pages if sample else None
    return plans


def report(plans: list) -> None:
    missing = [(p, t, est) for p in plans for t, est in p.missing]
    total = sum(est for _p, _t, est in missing if est)
    docs = len({p.doc_id for p, _t, _e in missing})
    print(
        f"Renderer {RENDERER_VERSION}: {len(missing)} export(s) missing in {docs} "
        f"document(s), est. {human(total)}"
    )
    for p, t, est in missing:
        size = f"~{human(est)}" if est else "~?"
        print(f"  {p.doc_id:<8} {p.pages:>4} p  {t.kind:<17} {size:>10}  {t.key}")
    for p in plans:
        if p.skip:
            print(f"  {p.doc_id:<8} skipped: {p.skip}")


def warm_one(doc_id: str, target: WarmTarget) -> bool:
    """Build one export and store it unless it went stale or appeared meanwhile."""
    start = time.monotonic()
    try:
        with session_scope() as db:
            before = source_stamp(db, doc_id, target)
            doc = db.get(Document, doc_id)
            key, media, data = export_service.build_warm_target(db, doc, target)
        took = time.monotonic() - start
        if data is None:
            print(f"  {doc_id} {target.kind}: already cached")
            return True
        with session_scope() as db:
            stale = source_stamp(db, doc_id, target) != before or doc_id in busy_documents(db)
        if stale:
            print(f"  {doc_id} {target.kind}: source changed while building; discarded")
            return True
        stored = export_service.put_export_if_absent(key, data, content_type=media)
        note = "" if stored else " (a download stored it first; kept that copy)"
        print(f"  {doc_id} {target.kind}: {human(len(data))} in {took:.1f}s -> {key}{note}")
        return True
    except Exception:
        logger.exception("Warming %s %s failed", doc_id, target.key)
        return False


def apply(plans: list) -> int:
    """Build every missing export, one at a time; returns how many failed."""
    failed = 0
    for plan in plans:
        if plan.skip or not plan.missing:
            continue
        with archive_held(plan.doc_id) as archived:
            if archived:
                print(f"  {plan.doc_id} skipped: archived meanwhile")
                continue
            for target, _est in plan.missing:
                failed += not warm_one(plan.doc_id, target)
    return failed


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--apply", action="store_true", help="build (default: dry run)")
    parser.add_argument("--doc", metavar="DOC_ID", help="only this document")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.apply:
        lower_priority()

    plans = scan(get_object_storage())
    if args.doc:
        plans = [p for p in plans if p.doc_id == args.doc]
        if not plans:
            print(f"{args.doc}: no such EXTRACTED document")
            return 1
    report(plans)
    if not args.apply:
        print("Dry run: nothing built. Re-run with --apply to build.")
        return 0
    failed = apply(plans)
    print(f"Done: {failed} failed." if failed else "Done.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

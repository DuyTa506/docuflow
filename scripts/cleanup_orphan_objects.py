#!/usr/bin/env python3
"""List MinIO documents/<DOC_ID>/ prefixes whose DOC_ID is not in the DB; --apply deletes them.

Extraction that kept running after its document was deleted left page images behind
(documents/DOC_038/pages/0001.jpg). Deleting goes through ObjectStorage, which also
drops the document's HDD archive, and each id is re-checked in the DB just before.

    python scripts/cleanup_orphan_objects.py            # dry run (default): list only
    python scripts/cleanup_orphan_objects.py --apply    # delete
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.database import get_db_manager  # noqa: E402
from data.db_models import Document  # noqa: E402
from services.object_storage import get_object_storage  # noqa: E402
from services.storage_lifecycle import list_orphan_prefixes  # noqa: E402


def document_exists(doc_id: str) -> bool:
    with get_db_manager().session() as db:
        return db.query(Document.id).filter(Document.id == doc_id).first() is not None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="List only (the default).")
    mode.add_argument("--apply", action="store_true", help="Delete the listed prefixes.")
    args = parser.parse_args(argv)

    storage = get_object_storage()
    with get_db_manager().session() as db:
        prefixes = list_orphan_prefixes(db)
    if not prefixes:
        print("No orphan document prefixes.")
        return 0

    print(f"{len(prefixes)} orphan prefix(es):")
    for prefix in prefixes:
        keys = storage.list_keys(prefix)
        print(f"  {prefix}  ({len(keys)} object(s))")
        for key in keys[:5]:
            print(f"    {key}")
        if len(keys) > 5:
            print(f"    … +{len(keys) - 5}")
    if not args.apply:
        print("Dry run: nothing deleted. Re-run with --apply to delete.")
        return 0

    for prefix in prefixes:
        doc_id = prefix.rstrip("/").split("/")[-1]
        if document_exists(doc_id):
            print(f"Skipped {prefix}: {doc_id} is in the DB now")
            continue
        count = len(storage.list_keys(prefix))
        storage.delete_prefix(prefix)
        print(f"Deleted {prefix} ({count} object(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

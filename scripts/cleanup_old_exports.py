"""List or delete exports built by an older PDF renderer version.

Export keys carry RENDERER_VERSION (core/pdf_render/geometry.py) and only the current
version is ever read, so older copies are dead weight: translation layout PDFs
``<tid>.v3.layout.pdf`` … and OCR facsimiles ``ocr_layout_facsimile_v3.pdf`` …, plus
their ``.quality.json`` manifests. Originals, page images, crops, export backgrounds,
unversioned exports and the translation unit cache never match.

New exports drop their own older versions when stored (ExportService.put_export);
this clears what piled up before that. Documents archived to CACHE_ARCHIVE_DIR are
not in MinIO and are not looked at.

    python scripts/cleanup_old_exports.py           # dry run: list per document
    python scripts/cleanup_old_exports.py --apply   # delete them
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.pdf_render.geometry import RENDERER_VERSION  # noqa: E402
from services.object_storage import get_object_storage  # noqa: E402
from utils.storage_keys import stale_export_keys  # noqa: E402


def _mb(n: int) -> str:
    return f"{n / 1_000_000:.1f} MB"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--apply", action="store_true", help="delete (default: dry run)")
    args = parser.parse_args(argv)

    storage = get_object_storage()
    stale = stale_export_keys(storage.list_keys("documents/"), current=RENDERER_VERSION)
    by_doc: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for key in stale:
        by_doc[key.split("/")[1]].append((key, storage.stat_size(key)))

    mode = "Deleting" if args.apply else "Dry run, would delete"
    print(f"{mode}: exports of renderer versions other than {RENDERER_VERSION}")
    total = 0
    for doc_id in sorted(by_doc):
        doc_bytes = sum(size for _, size in by_doc[doc_id])
        total += doc_bytes
        print(f"{doc_id}: {len(by_doc[doc_id])} object(s), {doc_bytes} bytes ({_mb(doc_bytes)})")
        for key, size in by_doc[doc_id]:
            print(f"  {size:>12}  {key}")
            if args.apply:
                storage.delete(key)
    verb = "freed" if args.apply else "to free"
    print(f"Total: {len(stale)} object(s), {total} bytes ({_mb(total)}) {verb}")
    if not args.apply:
        print("Dry run: nothing deleted. Re-run with --apply to delete.")


if __name__ == "__main__":
    main()

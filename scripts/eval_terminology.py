"""Term accuracy of documents' translations against the terminology dictionaries (read-only).

python scripts/eval_terminology.py DOC_001 DOC_002 ... [--json out.json] [--missed 8]

Strict = the preferred rendering, lenient = any accepted rendering, consistency =
share of a term's occurrences using its most frequent rendering. The sense scored is
the one the document's termbase chose (``termbase[src]["sense"]``), else the first.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import services  # noqa: F401,E402  (resolves the utils.tree_payload <-> services import cycle)
from data.database import get_db_manager  # noqa: E402
from data.db_models import Document, LayoutElement, Page, Translation  # noqa: E402
from utils.term_eval import score_terms, summarise  # noqa: E402
from utils.terminology import load_dictionaries  # noqa: E402
from utils.translation_elements import deserialize_translated_elements  # noqa: E402


def unit_pairs(db, document_id: str) -> list:
    tr = (
        db.query(Translation)
        .filter(Translation.document_id == document_id, Translation.target_language == "vi")
        .first()
    )
    if tr is None:
        return []
    source = {
        (p.page_number, e.sequence_order): e.text_content or ""
        for e, p in db.query(LayoutElement, Page)
        .join(Page, LayoutElement.page_id == Page.id)
        .filter(Page.document_id == document_id)
        .all()
    }
    pairs = []
    for el in deserialize_translated_elements(tr.translated_elements):
        key = (int(el.get("page_number") or 0), int(el.get("sequence_order") or 0))
        if key in source:
            pairs.append((source[key], el.get("text_content") or ""))
    return pairs


def chosen_senses(termbase) -> dict:
    return {
        src: int(row["sense"])
        for src, row in (termbase or {}).items()
        if isinstance(row, dict) and str(row.get("sense", "")).isdigit()
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("documents", nargs="+")
    ap.add_argument("--json")
    ap.add_argument("--missed", type=int, default=6)
    args = ap.parse_args()
    dictionaries = load_dictionaries()
    rows = []
    with get_db_manager().session() as db:
        for document_id in args.documents:
            doc = db.get(Document, document_id)
            pairs = unit_pairs(db, document_id)
            chosen = chosen_senses(doc.termbase if doc else None)
            for d in dictionaries:
                score = score_terms(pairs, d, chosen=chosen)
                rows.append({"document": document_id, "dictionary": d.name, **score})
    for r in rows:
        if not r["occurrences"]:
            continue
        print(
            f"{r['document']}  n={r['occurrences']:5d}  strict={r['strict']:.3f}  "
            f"lenient={r['lenient']:.3f}  consistency={(r['consistency'] or 0):.3f}  "
            f"untranslated_units={r['untranslated_units']}"
        )
        for m in r["missed"][: args.missed]:
            print(f"    miss {m['count']:4d}  {m['term']} → {m['expected']}  | {m['seen'][0][:90]}")
    total = summarise([r for r in rows if r["occurrences"]])
    print("TOTAL", json.dumps(total, ensure_ascii=False))
    if args.json:
        Path(args.json).write_text(
            json.dumps({"total": total, "documents": rows}, ensure_ascii=False, indent=1)
        )


if __name__ == "__main__":
    main()

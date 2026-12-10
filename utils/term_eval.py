"""Score how a translation renders the terms of a sense-level dictionary.

- strict: the unit contains the sense's preferred rendering;
- lenient: it contains any rendering a specialist accepts for that sense;
- consistency: per term with 2+ occurrences, the share using its most frequent
  rendering ("none of them" counts as one more rendering), weighted by occurrences —
  the lexical translation consistency ratio of document-level MT.

A term whose rendering is the source form itself (MOSFET → MOSFET) is not scored.
Each term counts once per unit.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

from utils.terminology import Dictionary, Sense, _plain, find_terms, looks_vietnamese, renders


def _rendering(target: str, sense: Sense) -> Optional[str]:
    for form in sense.forms:
        if renders(target, [form]):
            return form
    return None


def score_terms(
    pairs: Iterable[Tuple[str, str]],
    dictionary: Dictionary,
    chosen: Optional[Dict[str, int]] = None,
    examples: int = 1,
) -> dict:
    """``pairs`` are (source unit, translated unit); ``chosen`` maps an entry's first
    source form to the sense index the document uses (default: the first sense)."""
    chosen = chosen or {}
    strict = lenient = total = untranslated = 0
    used: Dict[str, Counter] = defaultdict(Counter)
    missed: Dict[str, dict] = {}
    for source, target in pairs:
        if not source or not target:
            continue
        entries = {id(e): e for e in map(dictionary.lookup, find_terms(source, dictionary.sources))}
        if entries and not looks_vietnamese(target):
            untranslated += 1
            continue
        for entry in entries.values():
            sense = entry.senses[chosen.get(entry.src[0], 0)]
            if _plain(sense.vi) in {_plain(s) for s in entry.src}:
                continue
            total += 1
            form = _rendering(target, sense)
            used[entry.src[0]][form] += 1
            if form is not None:
                lenient += 1
                strict += form == sense.vi
                continue
            row = missed.setdefault(
                entry.src[0], {"term": entry.src[0], "expected": sense.vi, "count": 0, "seen": []}
            )
            row["count"] += 1
            if len(row["seen"]) < examples:
                row["seen"].append(target[:160])
    repeated = [c for c in used.values() if sum(c.values()) >= 2]
    consistent = sum(max(c.values()) for c in repeated)
    occurrences = sum(sum(c.values()) for c in repeated)
    return {
        "occurrences": total,
        "strict": strict / total if total else None,
        "lenient": lenient / total if total else None,
        "consistency": consistent / occurrences if occurrences else None,
        "untranslated_units": untranslated,
        "missed": sorted(missed.values(), key=lambda r: -r["count"]),
    }


def summarise(rows: List[dict]) -> dict:
    """Occurrence-weighted totals over several documents' ``score_terms`` results."""
    total = sum(r["occurrences"] for r in rows)
    if not total:
        return {"occurrences": 0}

    def weighted(key: str) -> float:
        return sum((r[key] or 0) * r["occurrences"] for r in rows) / total

    return {
        "occurrences": total,
        "untranslated_units": sum(r.get("untranslated_units", 0) for r in rows),
        "strict": weighted("strict"),
        "lenient": weighted("lenient"),
        "consistency": weighted("consistency"),
    }

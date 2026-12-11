#!/usr/bin/env python3
"""Numeric quality snapshot of every document (read-only), to compare before/after a fix.

python scripts/quality_snapshot.py --out /tmp/qs [--docs DOC_001 DOC_002] [--skip-search]

Writes ``snapshot.json`` and ``snapshot.md`` (tables) to ``--out``:

- OCR: pages, empty pages, OCR-failed pages, average characters per page, script mix;
- translation: share of units still in the source language (math, references, names,
  links, TOC lines, code and too-short units are left out), Cyrillic/Han residue,
  leaked TeX command names (in the translation and in the OCR source), caption labels
  left in the source language, ``degraded_units``;
- digest: sections present, §2.2 coverage, keywords and research directions against
  ``utils.digest_format.digest_targets``, termbase size;
- search: phrases drawn from early to late in the text must find their document
  through ``GET /api/v2/search`` (admin login from ``--credentials``, first line
  ``user / password``).

Nothing is written to the database or to object storage.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterable, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.math_omml import inline_math_to_plain  # noqa: E402

# ── Text helpers ──────────────────────────────────────────────────────────────

_MATH_RE = re.compile(
    r"\$\$.*?\$\$|\$[^$\n]*\$|\\\(.*?\\\)|\\\[.*?\\\]|\\begin\{(\w+\*?)\}.*?\\end\{\1\}", re.S
)
_TAG_RE = re.compile(r"<[^<>]{1,200}>|\(img_content\)\[\w+\]")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.I)
_EMAIL_RE = re.compile(r"\S+@\S+\.\w+")
_LETTERS_RE = re.compile(r"[^\W\d_]+")
_HAN_RANGES = ((0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF))


def _strip_markup(text: str) -> str:
    return _TAG_RE.sub(" ", _MATH_RE.sub(" ", text or ""))


def _script_of(ch: str) -> str:
    cp = ord(ch)
    if any(lo <= cp <= hi for lo, hi in _HAN_RANGES):
        return "han"
    if 0x0400 <= cp <= 0x052F:
        return "cyrillic"
    if cp < 0x0250 or 0x1E00 <= cp <= 0x1EFF:
        return "latin"
    return "other"


def script_mix(text: str) -> dict:
    """Share of letters per script (Latin incl. Vietnamese, Cyrillic, Han), math and tags out."""
    counts = Counter(_script_of(ch) for ch in _strip_markup(text) if ch.isalpha())
    total = sum(counts.values())
    return {k: (counts[k] / total if total else 0.0) for k in ("latin", "cyrillic", "han", "other")}


def is_empty_page(markdown: str) -> bool:
    """No letter or digit once tags and comments are gone (a title-only page is not empty)."""
    return not any(ch.isalnum() for ch in _TAG_RE.sub("", markdown or ""))


def is_failed_ocr_page(markdown: str) -> bool:
    """The placeholder ``degenerate_ocr_placeholder`` writes for a page OCR could not read."""
    return "OCR không đọc được" in (markdown or "")


# ── Translation: is a unit still in its source language? ─────────────────────

# Letters only Vietnamese writes among the sources here; French shares à â è é ê ô ù,
# so those count only when the source is not French.
_VI_LETTERS = set("ăđơưĩũãõìíòóúýáĂĐƠƯĨŨÃÕÌÍÒÓÚÝÁ") | {chr(c) for c in range(0x1EA0, 0x1EFA)}
_FRENCH_SHARED = set("àâèéêôùÀÂÈÉÊÔÙ")
# Common Vietnamese words written with letters French shares (và, trên, …).
_VI_WORDS = {
    "và",
    "là",
    "này",
    "nào",
    "vào",
    "mà",
    "trong",
    "cho",
    "khi",
    "theo",
    "nên",
    "trên",
    "thì",
}
_SKIP_LABELS = {"equation", "formula", "image"}
_CONNECTORS = {
    "and", "và", "of", "de", "du", "des", "la", "le", "von", "van", "der", "und", "et", "и",
    "sur", "del", "di", "da",
}  # fmt: skip
_REF_START_RE = re.compile(
    r"^\s*(?:\[\d{1,4}(?:\.\d+)*\.?\]|\[[A-Z][A-Za-z]{1,8}\d{2}[a-z]?\]|"
    r"\d{1,4}\.\s+[A-ZА-Я][\w-]+,?\s+[A-ZА-Я]\.\s?[A-ZА-Я]?\.?|"
    r"[A-ZА-Я][\w'-]+,\s+(?:[A-ZА-Я]\.\s?){1,3}[;,]|"
    r"(?:[A-Z]\.[\s-]?){1,3}(?:[A-Z][\w'-]+\s){0,2}[A-Z][\w'-]+(?:,|\s+et al))"
)
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
# "(Publisher, City, 1994)." closing the line.
_PUBLISHER_YEAR_END_RE = re.compile(r"\([^()]*\b(?:19|20)\d{2}\)\.?\s*$")
_REF_HINT_RE = re.compile(
    r"\b(?:pp?\.|vol\.|no\.|et al\.?|doi|ISBN|Proc\.|Trans\.|Conf\.|Journal|In:|Press|"
    r"Springer|Wiley|Elsevier|IEEE|Transactions|Thesis|Hall|Verlag|Edition|т\.|с\.|изд)|[“”«»]",
    re.I,
)
_TOC_LINE_RE = re.compile(
    r"(?:\.{3,}|…{2,}|(?:\.\s){3,}|\s{3,})\s*\d{1,4}\s*$|"
    r"^\s*(?:\d{1,2}\.)+\d{0,2}\.?\s+[^\d\s].{5,160}\s\d{1,4}\s*$"
)
_CODE_CHARS = set("{};=<>()[]#*/\\+")


_GREEK_RE = re.compile(r"[\u0370-\u03ff]")


def _words(text: str) -> list[str]:
    """Word tokens that carry language: letters only, 2+ long, not an all-caps acronym,
    no Greek (a symbol)."""
    return [
        w
        for w in _LETTERS_RE.findall(text)
        if len(w) >= 2 and not w.isupper() and not _GREEK_RE.search(w)
    ]


def _is_vi_word(word: str, source_lang: str = "en") -> bool:
    word = unicodedata.normalize("NFC", word)
    letters = _VI_LETTERS if source_lang == "fr" else _VI_LETTERS | _FRENCH_SHARED
    return word.lower() in _VI_WORDS or any(ch in letters for ch in word)


def _is_formula_text(text: str) -> bool:
    """Undelimited formula: most whitespace tokens are not words."""
    tokens = text.split()
    words = [
        t for t in tokens if _PURE_WORD_RE.match(t.strip(".,;:()")) and not _GREEK_RE.search(t)
    ]
    return len(tokens) >= 6 and len(words) / len(tokens) < 0.35


def _is_reference_line(line: str) -> bool:
    return bool(_REF_START_RE.match(line) or _PUBLISHER_YEAR_END_RE.search(line)) or (
        bool(_YEAR_RE.search(line)) and len(_REF_HINT_RE.findall(line)) >= 2
    )


def _is_name_line(text: str) -> bool:
    tokens = [t for t in _LETTERS_RE.findall(text) if t.lower() not in _CONNECTORS]
    return 2 <= len(tokens) <= 15 and all(t[0].isupper() for t in tokens)


def excluded_reason(text: str, label: str = "text") -> Optional[str]:
    """Why a unit is not scored for language, or None when it is."""
    if (label or "").lower() in _SKIP_LABELS:
        return "math"
    raw = text or ""
    plain = _strip_markup(raw)
    if not _LETTERS_RE.search(plain):
        return "math" if _MATH_RE.search(raw) else "short"
    unlinked = _EMAIL_RE.sub(" ", _URL_RE.sub(" ", plain))
    if unlinked != plain and len(_words(unlinked)) < 3:
        return "link"
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if lines and sum(bool(_TOC_LINE_RE.search(ln)) for ln in lines) * 2 >= len(lines):
        return "toc"
    dense = [ch for ch in unlinked if not ch.isspace() and ch != "|"]
    if len(dense) >= 15 and sum(ch in _CODE_CHARS for ch in dense) / len(dense) >= 0.2:
        return "code"
    if _is_formula_text(unlinked):
        return "math"
    if lines and sum(_is_reference_line(ln) for ln in lines) * 2 >= len(lines):
        return "reference"
    if len(_words(unlinked)) < 3:
        return "short"
    if _is_name_line(unlinked):
        return "name"
    return None


def is_source_text(text: str, source_lang: str = "en") -> bool:
    """Under a fifth of the words are Vietnamese (no exclusions applied)."""
    words = _words(_EMAIL_RE.sub(" ", _URL_RE.sub(" ", _strip_markup(text))))
    vi = sum(_is_vi_word(w, (source_lang or "en").lower()) for w in words)
    return bool(words) and vi / len(words) < 0.2


def unit_language_status(text: str, label: str = "text", source_lang: str = "en") -> str:
    """``translated``, ``source`` (not Vietnamese) or ``excluded:<reason>`` for one unit."""
    reason = excluded_reason(text, label)
    if reason:
        return f"excluded:{reason}"
    return "source" if is_source_text(text, source_lang) else "translated"


def source_lines(text: str, source_lang: str = "en", min_words: int = 6) -> int:
    """Lines of ``min_words``+ words still in the source language inside one unit — a block
    merged from several elements can be mostly Vietnamese and still carry one."""
    return sum(
        len(_words(line)) >= min_words
        and unit_language_status(line, "text", source_lang) == "source"
        for line in (text or "").splitlines()
    )


_FOREIGN_RUN_RE = re.compile(r"[Ѐ-ԯ]{2,}|[㐀-䶿一-鿿豈-﫿]+")


def foreign_residue_words(text: str) -> int:
    """Cyrillic words and Han runs left in a Vietnamese unit."""
    return len(_FOREIGN_RUN_RE.findall(_strip_markup(text)))


# ── Translation: leaked TeX command names ─────────────────────────────────────

_CMD_RE = re.compile(r"\\([A-Za-z]+)")
# Commands that legitimately print their own name.
_SELF_NAMED = {
    "sin", "cos", "tan", "cot", "sec", "csc", "sinh", "cosh", "tanh", "coth", "arcsin",
    "arccos", "arctan", "log", "ln", "lg", "exp", "lim", "max", "min", "sup", "inf", "det",
    "arg", "deg", "dim", "ker", "gcd", "hom", "Pr", "mod", "bmod", "pmod",
    "tg", "ctg", "arctg", "arcctg", "sh", "ch", "th", "cth",
}  # fmt: skip


def latex_leaks(text: str) -> dict:
    """Command names that show up as letters in the printed (plain) text of a unit.

    A name counts when the plain rendering holds it more often than the text with its
    commands removed: words already in the prose ("pin" next to ``\\pi``) do not move.
    """
    names = {n for n in _CMD_RE.findall(text or "") if len(n) >= 2} - _SELF_NAMED
    if not names:
        return {}
    plain = inline_math_to_plain(text)
    # Self-named commands print their name, which may hold another name ("sin" ⊃ "in").
    base = _CMD_RE.sub(lambda m: m.group(1) if m.group(1) in _SELF_NAMED else " ", text)
    leaks = {n: plain.count(n) - base.count(n) for n in sorted(names)}
    return {n: k for n, k in leaks.items() if k > 0}


# ── Translation: caption labels ────────────────────────────────────────────────

_CAPTION_NUMBER = r"\s*(?:\d|[A-Z]{1,3}\s?[.\d]|[IVX]+\b)"
_SOURCE_CAPTION_RE = re.compile(
    r"^(?:Figure|Fig\.?|Tableau|Table|Tab\.|Рисунок|Рис\.?|Таблица|Табл\.?|Abbildung|Abb\.|"
    r"Tabelle|Schéma|Graphique|图|表)" + _CAPTION_NUMBER
)
_VI_CAPTION_RE = re.compile(r"^(?:Hình|Bảng|Sơ đồ|Biểu đồ|Đồ thị)" + _CAPTION_NUMBER)


def caption_lines(text: str) -> dict:
    """Caption lines in a translated unit, and how many still carry the source label."""
    captions = untranslated = 0
    for line in (text or "").splitlines():
        line = unicodedata.normalize("NFC", line.lstrip(" #*>\t"))
        if _SOURCE_CAPTION_RE.match(line):
            captions += 1
            untranslated += 1
        elif _VI_CAPTION_RE.match(line):
            captions += 1
    return {"captions": captions, "untranslated": untranslated}


# ── Search phrases ─────────────────────────────────────────────────────────────

_PURE_WORD_RE = re.compile(r"^[^\W\d_]{2,}$")
_PHRASE_SKIP_RE = re.compile(r"[$\\|<>@]|https?:|www\.")


def _phrase_in_line(line: str, words: int) -> Optional[tuple[str, int]]:
    if _PHRASE_SKIP_RE.search(line):
        return None
    tokens = [(m.group(), m.start()) for m in re.finditer(r"\S+", line)]
    for i in range(len(tokens) - words + 1):
        window = tokens[i : i + words]
        texts = [t for t, _ in window]
        if not all(_PURE_WORD_RE.match(t) for t in texts):
            continue
        if sum(map(len, texts)) >= 20 and max(map(len, texts)) >= 6:
            return " ".join(texts), window[0][1]
    return None


def pick_phrases(text: str, count: int = 5, words: int = 4) -> list[dict]:
    """``count`` distinct plain-word phrases, scanning forward from evenly spaced points."""
    text = text or ""
    picked: list[dict] = []
    seen: set[str] = set()
    for i in range(count):
        offset = int(len(text) * (i + 0.5) / count)
        start = text.rfind("\n", 0, offset) + 1
        pos = start
        for line in text[start:].splitlines(keepends=True):
            found = _phrase_in_line(line, words)
            if found and found[0] not in seen:
                seen.add(found[0])
                at = pos + found[1]
                picked.append({"phrase": found[0], "position": round(at / max(len(text), 1), 3)})
                break
            pos += len(line)
    return sorted(picked, key=lambda p: p["position"])


# ── Markdown report ────────────────────────────────────────────────────────────


def _pct(value: Optional[float]) -> str:
    return "–" if value is None else f"{value * 100:.1f}%"


def _table(headers: list[str], rows: Iterable[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def render_markdown(snapshot: dict) -> str:
    docs = snapshot.get("documents") or []
    parts = ["### OCR", ""]
    rows = []
    for d in docs:
        o = d.get("ocr") or {}
        mix = o.get("script_mix") or {}
        rows.append(
            [
                d["id"],
                d.get("source_language") or "",
                o.get("pages", 0),
                o.get("empty_pages", 0),
                o.get("failed_pages", 0),
                o.get("avg_chars_per_page", 0),
                " / ".join(_pct(mix.get(k)) for k in ("latin", "cyrillic", "han")),
                ", ".join(f"{k} {v}" for k, v in sorted((o.get("ocr_quality") or {}).items()))
                or "–",
            ]
        )
    parts.append(
        _table(
            ["Tài liệu", "Ngôn ngữ", "Trang", "Trang trống", "Trang OCR lỗi", "Ký tự/trang",
             "Latin / Cyrillic / Hán", "pages.ocr_quality"],
            rows,
        )
    )  # fmt: skip
    parts += ["", "### Bản dịch", ""]
    rows = []
    for d in docs:
        t = d.get("translation")
        if not t:
            rows.append([d["id"], "chưa dịch"] + ["–"] * 9)
            continue
        rows.append(
            [
                d["id"],
                t["mode"],
                t["scored_units"],
                f"{t['source_units']} ({_pct(t['source_share'])})",
                t["source_lines_in_translated_units"],
                f"{t['toc_source_lines']}/{t['toc_lines']}",
                t["foreign_residue_units"],
                t["latex_leaks"],
                t["latex_leaks_in_ocr"],
                f"{t['caption_untranslated']}/{t['caption_lines']}",
                t["degraded_units"] if t["degraded_units"] is not None else "–",
            ]
        )
    parts.append(
        _table(
            ["Tài liệu", "Chế độ", "Đơn vị chấm", "Đơn vị chưa sang tiếng Việt",
             "Dòng nguyên ngữ trong đơn vị đã dịch", "Dòng mục lục nguyên ngữ",
             "Đơn vị sót chữ Nga/Hán",
             "Lệnh TeX lộ (bản dịch)", "Lệnh TeX lộ (OCR)", "Nhãn chú thích chưa dịch",
             "degraded_units"],
            rows,
        )
    )  # fmt: skip
    parts += ["", "### Tổng thuật", ""]
    rows = []
    for d in docs:
        g = d.get("digest")
        if not g:
            rows.append([d["id"], "chưa chạy", "–", "–", "–", "–", "–", "–"])
            continue
        rows.append(
            [
                d["id"],
                ", ".join(g["missing"]) or "đủ",
                _pct(g["coverage_ratio"]),
                g["chapters"],
                f"{g['keywords_shown']}/{g['keyword_target']}",
                f"{g['research_directions']}/{g['direction_target']}",
                g["termbase_size"],
                g["warnings"],
            ]
        )
    parts.append(
        _table(
            ["Tài liệu", "Mục thiếu", "Bao phủ §2.2", "Số mục §2.2", "Từ khóa/mục tiêu",
             "Hướng NC/mục tiêu", "Termbase", "Cảnh báo"],
            rows,
        )
    )  # fmt: skip
    parts += ["", "### Tìm kiếm", ""]
    rows = []
    for d in docs:
        s = d.get("search")
        if not s:
            rows.append([d["id"], "–", "–"])
            continue
        rows.append(
            [d["id"]]
            + [
                f"{s[f]['found']}/{s[f]['asked']}" if s.get(f) else "–"
                for f in ("content", "translations")
            ]
        )
    parts.append(_table(["Tài liệu", "Nội dung gốc", "Bản dịch"], rows))
    return "\n".join(parts) + "\n"


# ── Collection (database, object storage reads, live API) ─────────────────────


def _ocr_stats(db, doc) -> dict:
    from sqlalchemy import inspect

    from data.db_models import Page

    # Named columns only: a column added to the model before its migration ran
    # must not break a read-only snapshot. Per-page OCR quality is read when present.
    has_quality = "ocr_quality" in {c["name"] for c in inspect(db.get_bind()).get_columns("pages")}
    columns = [Page.page_type, Page.markdown_content] + ([Page.ocr_quality] if has_quality else [])
    pages = db.query(*columns).filter(Page.document_id == doc.id).order_by(Page.page_number).all()
    texts = [p.markdown_content or "" for p in pages]
    failures = ((doc.quality_report or {}).get("ocr_failures") or {}).get("pages") or []
    return {
        "pages": len(pages),
        "total_pages": doc.total_pages,
        "page_types": dict(Counter(p.page_type or "unknown" for p in pages)),
        "ocr_quality": (
            dict(Counter(p.ocr_quality or "unknown" for p in pages)) if has_quality else None
        ),
        "empty_pages": sum(is_empty_page(t) for t in texts),
        "failed_pages": sum(is_failed_ocr_page(t) for t in texts),
        "recorded_ocr_failures": len(failures),
        "avg_chars_per_page": round(sum(len(t.strip()) for t in texts) / max(len(texts), 1)),
        "script_mix": {k: round(v, 4) for k, v in script_mix("\n".join(texts)).items()},
    }


def translation_metrics(elements: Iterable[dict], source_lang: str = "en") -> dict:
    """Language, TeX-leak and caption-label counts over translated elements."""
    status: Counter = Counter()
    residue = partial = toc_lines = toc_source = 0
    leaks: Counter = Counter()
    captions: Counter = Counter()
    samples: list[str] = []
    for el in elements:
        text = el.get("text_content") or ""
        label = el.get("label") or "text"
        verdict = unit_language_status(text, label, source_lang)
        status[verdict] += 1
        if verdict == "source" and len(samples) < 15:
            samples.append(f"p{el.get('page_number')}: {text[:140]}")
        if verdict == "translated":
            residue += foreign_residue_words(text) >= 3
            partial += source_lines(text, source_lang)
        if verdict == "excluded:toc":
            entries = [ln for ln in text.splitlines() if len(_words(ln)) >= 2]
            toc_lines += len(entries)
            toc_source += sum(is_source_text(ln, source_lang) for ln in entries)
        if label.lower() not in _SKIP_LABELS:
            leaks.update(latex_leaks(text))
        captions.update(caption_lines(text))
    scored = status["translated"] + status["source"]
    return {
        "units": sum(status.values()),
        "scored_units": scored,
        "source_units": status["source"],
        "source_share": round(status["source"] / scored, 4) if scored else None,
        "excluded": {k.split(":", 1)[1]: v for k, v in status.items() if k.startswith("excluded")},
        "source_lines_in_translated_units": partial,
        "toc_lines": toc_lines,
        "toc_source_lines": toc_source,
        "foreign_residue_units": residue,
        "latex_leaks": sum(leaks.values()),
        "latex_leak_names": dict(leaks.most_common(10)),
        "caption_lines": captions["captions"],
        "caption_untranslated": captions["untranslated"],
        "source_samples": samples,
    }


def _translation_stats(db, doc) -> Optional[dict]:
    from data.db_models import LayoutElement, Page, Translation
    from utils.translation_elements import deserialize_translated_elements

    tr = (
        db.query(Translation)
        .filter(Translation.document_id == doc.id, Translation.target_language == "vi")
        .first()
    )
    if tr is None or not tr.translated_elements:
        return None
    metrics = translation_metrics(
        deserialize_translated_elements(tr.translated_elements), doc.source_language or "en"
    )
    source_leaks: Counter = Counter()
    for text, label in (
        db.query(LayoutElement.text_content, LayoutElement.label)
        .join(Page, LayoutElement.page_id == Page.id)
        .filter(Page.document_id == doc.id)
    ):
        if (label or "").lower() not in _SKIP_LABELS:
            source_leaks.update(latex_leaks(text or ""))
    degraded = tr.degraded_units
    return {
        "mode": tr.translation_mode,
        "status": tr.status,
        "updated_at": str(tr.updated_at),
        **metrics,
        "latex_leaks_in_ocr": sum(source_leaks.values()),
        "degraded_units": (degraded or {}).get("count") if isinstance(degraded, dict) else degraded,
    }


def _digest_stats(db, doc) -> Optional[dict]:
    from data.db_models import DocumentResearchDirection
    from services.digest_service import DigestService
    from utils.digest_format import (
        digest_targets,
        drop_bibliographic_keywords,
        drop_heading_keywords,
    )

    if not doc.quality_report and (doc.pipeline_state or "IDLE") == "IDLE":
        return None
    digest = DigestService().assemble(db, doc.id)
    keyword_target, direction_target = digest_targets(doc.total_pages)
    shown = drop_heading_keywords(
        drop_bibliographic_keywords(
            [
                {"display": k.display, "keyword": k.keyword, "weight": k.weight}
                for k in digest.keywords
            ],
            digest.bibliographic or {},
        ),
        [t for c in digest.chapters for t in (c.title_vi, c.title_original)],
    )[:keyword_target]
    report = doc.quality_report or {}
    directions = (
        db.query(DocumentResearchDirection)
        .filter(DocumentResearchDirection.document_id == doc.id)
        .count()
    )
    return {
        "pipeline_state": doc.pipeline_state,
        "missing": list(digest.missing),
        "coverage_ratio": report.get("coverage_ratio"),
        "chapters": len(digest.chapters),
        "keyword_pool": len(digest.keywords),
        "keywords_shown": len(shown),
        "keyword_target": keyword_target,
        "research_directions": directions,
        "direction_target": direction_target,
        "termbase_size": len(doc.termbase or {}),
        "warnings": len(report.get("warnings") or []),
        "warning_texts": list(report.get("warnings") or []),
    }


def _texts_for_search(db, doc) -> dict:
    from data.db_models import DigitizedText, Translation
    from utils.content_storage import read_text_field

    out = {}
    dt = db.query(DigitizedText).filter(DigitizedText.document_id == doc.id).first()
    if dt:
        out["content"] = read_text_field(
            inline=dt.normalized_content, key=dt.normalized_content_key
        ) or read_text_field(inline=dt.ocr_content, key=dt.ocr_content_key)
    tr = (
        db.query(Translation)
        .filter(Translation.document_id == doc.id, Translation.target_language == "vi")
        .first()
    )
    if tr:
        out["translations"] = read_text_field(
            inline=tr.translated_content, key=tr.translated_content_key
        )
    return out


def _login(api: str, credentials: Path):
    import httpx

    user, password = (
        s.strip() for s in credentials.read_text(encoding="utf-8").splitlines()[0].split("/", 1)
    )
    resp = httpx.post(f"{api}/api/v2/auth/login", json={"username": user, "password": password})
    resp.raise_for_status()
    return httpx.Client(
        base_url=api,
        headers={"Authorization": f"Bearer {resp.json()['access_token']}"},
        timeout=60,
    )


def _search_stats(client, doc_id: str, texts: dict, count: int) -> dict:
    out = {}
    for field, text in texts.items():
        phrases = pick_phrases(text or "", count=count)
        for p in phrases:
            resp = client.get(
                "/api/v2/search", params={"q": p["phrase"], "search_in": field, "limit": 100}
            )
            ids = [it["id"] for it in resp.json().get("items", [])] if resp.is_success else []
            p["found"] = doc_id in ids
            p["hits"] = len(ids)
            p["http"] = resp.status_code
        out[field] = {
            "asked": len(phrases),
            "found": sum(p["found"] for p in phrases),
            "phrases": phrases,
        }
    return out


def collect(doc_ids: Optional[list[str]], client=None, phrases: int = 5) -> dict:
    import services  # noqa: F401  (resolves the utils.tree_payload <-> services import cycle)
    from data.database import get_db_manager
    from data.db_models import Document

    documents = []
    with get_db_manager().session() as db:
        query = db.query(Document).order_by(Document.id)
        if doc_ids:
            query = query.filter(Document.id.in_(doc_ids))
        for doc in query.all():
            row = {
                "id": doc.id,
                "source_language": doc.source_language,
                "ocr": _ocr_stats(db, doc),
                "translation": _translation_stats(db, doc),
                "digest": _digest_stats(db, doc),
                "search": None,
            }
            if client is not None:
                row["search"] = _search_stats(client, doc.id, _texts_for_search(db, doc), phrases)
            documents.append(row)
            print(f"{doc.id} done", file=sys.stderr)
    return {"documents": documents}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--docs", nargs="*")
    ap.add_argument("--skip-search", action="store_true")
    ap.add_argument("--phrases", type=int, default=5)
    ap.add_argument("--api", default="http://localhost:8022")
    ap.add_argument("--credentials", type=Path, default=Path.home() / "docuflow_credentials.txt")
    args = ap.parse_args()
    client = None if args.skip_search else _login(args.api, args.credentials)
    snapshot = collect(args.docs, client=client, phrases=args.phrases)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "snapshot.json").write_text(
        json.dumps(snapshot, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (args.out / "snapshot.md").write_text(render_markdown(snapshot), encoding="utf-8")
    print(args.out / "snapshot.md")


if __name__ == "__main__":
    main()

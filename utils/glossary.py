"""Document glossary for translation: source term → established Vietnamese term.

Built from the digest's bilingual keywords (``DocumentKeyword.display`` is
"Tiếng Việt (source term)"), so the same term reads the same in every unit.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, Optional

_DISPLAY_RE = re.compile(r"^\s*(?P<vi>[^()]+?)\s*\((?P<src>[^()]+)\)\s*$")
GLOSSARY_PROMPT_MAX_TERMS = 20


def parse_glossary(displays: Iterable[Optional[str]]) -> Dict[str, str]:
    glossary: Dict[str, str] = {}
    for display in displays:
        matched = _DISPLAY_RE.match(display or "")
        if not matched:
            continue
        src, vi = matched.group("src").strip(), matched.group("vi").strip()
        if src and vi and src.casefold() != vi.casefold():
            glossary[src] = vi
    return glossary


def glossary_clause(
    glossary: Dict[str, str], text: str, max_terms: int = GLOSSARY_PROMPT_MAX_TERMS
) -> str:
    """Prompt lines for the glossary terms that occur in ``text`` (or "")."""
    if not glossary or not text:
        return ""
    folded = text.casefold()
    hits = [(src, vi) for src, vi in glossary.items() if src.casefold() in folded]
    if not hits:
        return ""
    lines = "\n".join(f"- {src} → {sentence_case_term(src, vi)}" for src, vi in hits[:max_terms])
    return (
        "GLOSSARY (use exactly these translations for these terms; they are written as\n"
        "inside a sentence: capitalise one only where it starts a sentence or a title):\n"
        f"{lines}\n"
    )


_WORD_RE = re.compile(r"\w+")


def _is_capitalised(word: str) -> bool:
    return word[:1].isupper() and (len(word) == 1 or word[1:].islower())


def sentence_case_term(src: str, vi: str) -> str:
    """A term as it reads inside a sentence: "Bán dẫn công suất" → "bán dẫn công suất".

    Kept as written: an acronym or mixed-case word (MOSFET, dsPIC), a name carried over
    from the source (Fourier), and a Vietnamese proper name, which capitalises its
    later words too (Bộ Giáo dục)."""
    words = _WORD_RE.findall(vi)
    if not words or not _is_capitalised(words[0]):
        return vi
    kept = {w.casefold() for w in _WORD_RE.findall(src)}
    if words[0].casefold() in kept:
        return vi
    if any(_is_capitalised(w) and w.casefold() not in kept for w in words[1:]):
        return vi
    start = vi.index(words[0])
    return vi[:start] + vi[start].lower() + vi[start + 1 :]


def settle_terms(text: str, glossary: Dict[str, str]) -> str:
    """Lower a glossary term the model capitalised mid-sentence, as English Title Case
    does ("Thiết kế Bộ biến đổi Cộng hưởng" → "Thiết kế bộ biến đổi cộng hưởng").
    A term opening the text, a sentence or a numbered heading ("3.10 Bộ băm xung"), and
    an all-caps line, are left alone."""
    if not text or not glossary:
        return text
    for src, vi in glossary.items():
        low = sentence_case_term(src, vi)
        if not low[:1].islower():
            continue
        pattern = re.compile(
            r"(?<=[^\W\d_]|[,;)])(\s+)(" + re.escape(low) + r")(?!\w)", re.IGNORECASE
        )

        def _lower(m: re.Match, low: str = low) -> str:
            found = m.group(2)
            return m.group(1) + (found if found.isupper() else low)

        text = pattern.sub(_lower, text)
    return text

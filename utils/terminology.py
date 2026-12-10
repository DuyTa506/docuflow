"""Terminology: sense-level dictionaries per specialty, finding terms in a source text,
and checking that a translation renders them.

A dictionary (``config/terminology/*.json``) holds, per source term, one sense or
several — "topology" is a circuit configuration in a converter book and a network
layout in a grid paper — each with its established Vietnamese rendering and the other
renderings a specialist accepts. A document picks one sense per term (one sense per
discourse) into its termbase; translation then only has to follow that termbase.

Terms are matched on light stems, so plural and case forms count: "Diodes" finds
"diode", "запираемых тиристоров" finds "запираемый тиристор". English and French only
lose their plural ending: a full stemmer makes "module", "modulation" and "modulator"
one word. Formulas and markup are not text and are skipped.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

DICTIONARY_DIR = Path(__file__).resolve().parent.parent / "config" / "terminology"

_TOKEN_RE = re.compile(r"[^\W_]+")
_CYRILLIC_RE = re.compile(r"[Ѐ-ӿ]")
_LATIN_RE = re.compile(r"[A-Za-zÀ-ɏ]")
_DASHES_RE = re.compile(r"[-‐-―/]")
# A letter only Vietnamese writes: text without one was left in its source language.
_VIETNAMESE_RE = re.compile("[\u0111\u0103\u01a1\u01b0\u0129\u0169\u1ea0-\u1ef9]", re.I)


def looks_vietnamese(text: str) -> bool:
    return bool(_VIETNAMESE_RE.search(unicodedata.normalize("NFC", text or "")))


_NOT_TEXT_RE = re.compile(r"\$\$.*?\$\$|\$[^$\n]*\$|\\\(.*?\\\)|\\\[.*?\\\]|<[^>]{1,200}>", re.S)


def strip_math(text: str) -> str:
    """Text without LaTeX formulas and markup tags."""
    return _NOT_TEXT_RE.sub(" ", text or "")


def _plural(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("sses", "ches", "shes", "xes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


@lru_cache(maxsize=None)
def _stemmer(language: str):
    from nltk.stem.snowball import SnowballStemmer

    return SnowballStemmer(language)


@lru_cache(maxsize=1 << 16)
def _stem(token: str) -> str:
    low = token.casefold()
    if _CYRILLIC_RE.search(low):
        return _stemmer("russian").stem(low)
    if _LATIN_RE.search(low):
        return _plural(low)
    return low


def stems(text: str) -> Tuple[str, ...]:
    return tuple(_stem(t) for t in _TOKEN_RE.findall(strip_math(text)))


@lru_cache(maxsize=256)
def _index(terms: Tuple[str, ...]) -> Dict[str, List[Tuple[Tuple[str, ...], str]]]:
    index: Dict[str, List[Tuple[Tuple[str, ...], str]]] = {}
    for term in terms:
        key = stems(term)
        if key:
            index.setdefault(key[0], []).append((key, term))
    for candidates in index.values():
        candidates.sort(key=lambda kt: -len(kt[0]))
    return index


def find_terms(text: str, terms: Iterable[str]) -> Dict[str, int]:
    """Occurrences of each term in ``text``, longest match first: the words of
    "inverting buck-boost converter" are not counted again as "converter"."""
    index = _index(tuple(terms))
    tokens = stems(text)
    found: Dict[str, int] = {}
    i = 0
    while i < len(tokens):
        for key, term in index.get(tokens[i], ()):
            if tokens[i : i + len(key)] == key:
                found[term] = found.get(term, 0) + 1
                i += len(key)
                break
        else:
            i += 1
    return found


def _plain(text: str) -> str:
    folded = unicodedata.normalize("NFC", strip_math(text)).casefold()
    return " ".join(_TOKEN_RE.findall(_DASHES_RE.sub(" ", folded)))


def renders(text: str, forms: Iterable[str]) -> bool:
    """Whether a translation contains one of a term's renderings, as whole words
    (case, hyphens and Unicode composition ignored)."""
    haystack = f" {_plain(text)} "
    return any(f" {p} " in haystack for p in map(_plain, forms) if p)


@dataclass(frozen=True)
class Sense:
    vi: str
    alt: Tuple[str, ...] = ()
    when: str = ""

    @property
    def forms(self) -> Tuple[str, ...]:
        return (self.vi, *self.alt)


@dataclass(frozen=True)
class Entry:
    src: Tuple[str, ...]
    senses: Tuple[Sense, ...]
    # The preferred rendering is still debated among specialists: listed for review.
    review: bool = False


@dataclass(frozen=True)
class Dictionary:
    name: str
    entries: Tuple[Entry, ...]
    specialty: str = ""

    @cached_property
    def _by_key(self) -> Dict[Tuple[str, ...], Entry]:
        return {stems(src): e for e in self.entries for src in e.src}

    @cached_property
    def sources(self) -> Tuple[str, ...]:
        return tuple(src for e in self.entries for src in e.src)

    def lookup(self, phrase: str) -> Optional[Entry]:
        return self._by_key.get(stems(phrase))

    def hits(self, text: str) -> int:
        """How many distinct entries occur in ``text``."""
        return len({id(self.lookup(src)) for src in find_terms(text, self.sources)})


def _parse(payload: dict, name: str) -> Dictionary:
    entries = tuple(
        Entry(
            src=tuple(row["src"]),
            senses=tuple(
                Sense(vi=s["vi"], alt=tuple(s.get("alt") or ()), when=s.get("when") or "")
                for s in row["senses"]
            ),
            review=bool(row.get("review")),
        )
        for row in payload.get("entries", [])
    )
    return Dictionary(name=name, entries=entries, specialty=payload.get("specialty", ""))


@lru_cache(maxsize=4)
def load_dictionaries(directory: Path = DICTIONARY_DIR) -> Tuple[Dictionary, ...]:
    return tuple(
        _parse(json.loads(path.read_text(encoding="utf-8")), path.stem)
        for path in sorted(Path(directory).glob("*.json"))
    )

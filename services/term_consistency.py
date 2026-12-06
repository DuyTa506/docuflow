"""One rewrite pass that makes a digest text use the termbase's Vietnamese for its terms.

The termbase is already in every generating prompt, and the model still wrote «nội đạn
học» beside «Đạn đạo trong nòng» about half the time. A regex cannot fix that safely
(the deviating phrase has no fixed length), so a separate, narrow call does — and its
answer is only accepted when nothing but wording changed.
"""

import logging
import re
from typing import Dict

logger = logging.getLogger(__name__)

# The rewrite may differ in length by this much: a term swap changes a few words.
_LENGTH_RATIO = (0.85, 1.15)

# A 2–4 word phrase followed by itself capitalised: a term pasted after its own
# head ("hai chế độ Chế độ dẫn gián đoạn"). Single syllables are left alone —
# "kết nối nối tiếp", "Khoa Khoa học" are compound boundaries, not echoes.
_ECHO_RE = re.compile(r"\b([^\W\d_][\w]*(?:\s+\w+){1,3})\s+(\1)\b", re.IGNORECASE)

_WORD_RE = re.compile(r"[^\s.,;:!?()\[\]\"'«»]+")
_FOREIGN_RE = re.compile(r"[\u0e00-\u0e7f\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_LATIN_RE = re.compile(r"[A-Za-zÀ-ỹ]")


def _mixed_script_words(text: str) -> list:
    """Words gluing Latin/Vietnamese letters to Hangul/CJK/Thai ("điện압").

    Never a real word — unlike a source term quoted on its own, which is left alone.
    """
    return [
        w for w in _WORD_RE.findall(text or "") if _FOREIGN_RE.search(w) and _LATIN_RE.search(w)
    ]


def collapse_term_echo(text: str) -> str:
    """Drop the capitalised copy in "hệ thống Hệ thống truyền tải"."""

    def fix(m: re.Match) -> str:
        first, second = m.group(1), m.group(2)
        return first if first[0].islower() and second[0].isupper() else m.group(0)

    return _ECHO_RE.sub(fix, text or "")


def safe_revision(original: str, revised: str) -> bool:
    """True when ``revised`` can stand in for ``original``: same numbers, similar length."""
    if not revised.strip() or not original.strip():
        return False
    low, high = _LENGTH_RATIO
    if not low <= len(revised) / len(original) <= high:
        return False
    return re.findall(r"\d+(?:[.,]\d+)?", original) == re.findall(r"\d+(?:[.,]\d+)?", revised)


async def enforce_termbase(llm, text: str, glossary: Dict[str, str]) -> str:
    """``text`` with every occurrence of a glossary term worded as the glossary says.

    Never fatal: any failure, or an answer that changes more than wording, keeps the
    original text.
    """
    folded = (text or "").casefold()
    hits = [(src, vi) for src, vi in glossary.items() if src.casefold() in folded]
    if not hits:
        return text

    terms = "\n".join(f"- {src} → {vi}" for src, vi in hits)
    prompt = (
        "You are a terminology editor for a library catalogue.\n\n"
        "TASK: Rewrite the text below so that each term in the list is written with "
        "exactly the Vietnamese given for it, everywhere it appears.\n\n"
        "CONSTRAINTS:\n"
        "- The text may name a term in another Vietnamese wording or leave it in the "
        "source language — replace that wording with the one in the list.\n"
        "- Keep the source-language term in parentheses where the text already has it.\n"
        "- Change NOTHING else: same sentences, same order, same numbers, same names.\n"
        "- Do not add, remove or reorder information.\n\n"
        f"TERMS (source → required Vietnamese):\n{terms}\n\n"
        f"TEXT:\n{text}\n\n"
        "OUTPUT: the rewritten text only, no comments.\n"
    )
    try:
        revised = (await llm.chat_completion(prompt, max_tokens=max(512, len(text)))).strip()
    except Exception as exc:
        logger.warning("Term consistency pass failed (%s) — keeping the text", exc)
        return text
    if not safe_revision(text, revised):
        logger.warning("Term consistency pass changed more than wording — keeping the text")
        return text
    return collapse_term_echo(revised)


async def fix_stray_script(llm, text: str) -> str:
    """``text`` with words like «điện압» (a model glitch) written in Vietnamese.

    Never fatal: kept as-is unless the answer changes only those words and is clean.
    """
    bad = _mixed_script_words(text)
    if not bad:
        return text
    words = ", ".join(dict.fromkeys(bad))
    prompt = (
        "You are a Vietnamese copy editor.\n\n"
        "TASK: These words in the text below contain Korean, Chinese, Japanese or Thai "
        f"characters by mistake: {words}\n"
        "Replace each with the Vietnamese word it was meant to be, judging from the "
        "context (e.g. «điện압» → «điện áp», «song렬» → «song song»).\n\n"
        "CONSTRAINTS:\n"
        "- Change NOTHING else: same sentences, same order, same numbers, same names.\n\n"
        f"TEXT:\n{text}\n\n"
        "OUTPUT: the corrected text only, no comments.\n"
    )
    try:
        revised = (await llm.chat_completion(prompt, max_tokens=max(512, len(text)))).strip()
    except Exception as exc:
        logger.warning("Stray-script fix failed (%s) — keeping the text", exc)
        return text
    if not safe_revision(text, revised) or _mixed_script_words(revised):
        logger.warning("Stray-script fix not clean (%s) — keeping the text", words)
        return text
    return revised

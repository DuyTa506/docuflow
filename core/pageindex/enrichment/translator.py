"""
Structured Document Translator.

Translates document structure while preserving hierarchy and organization.
"""

import asyncio
import logging
import re
import unicodedata
from typing import Any, Callable, Dict, List, Optional

from config.settings import lang_name, normalize_lang_code
from utils.glossary import glossary_clause, sentence_case_term, settle_terms
from utils.terminology import find_terms, looks_vietnamese, renders, strip_math
from utils.toc_text import looks_like_toc_text

from .base import BaseEnricher

logger = logging.getLogger(__name__)

# Table cells go to the model as "⟦k⟧ text" lines and come back keyed by k, so a
# dropped or reordered line cannot shift every cell after it.
_CELL_BATCH_SIZE = 40
_CELL_LINE_RE = re.compile(r"^\s*⟦(\d+)⟧\s?(.*)$")

# Shared with the PDF-overlay adapter (core/pdf_overlay/llm_adapter.py) so
# every translation path carries the same domain terminology guidance.
DOMAIN_INSTRUCTIONS = {
    "military": (
        "You are a professional military and defense translator. "
        "Use precise military terminology, ranks, unit designations, and tactical vocabulary. "
        "Preserve acronyms (NATO, etc.) and weapon/equipment designations exactly."
    ),
    "education": (
        "You are a professional academic and educational translator. "
        "Use clear pedagogical language appropriate for educational materials. "
        "Preserve curriculum terms, subject-area vocabulary, and academic conventions."
    ),
    "science": (
        "You are a professional scientific and technical translator. "
        "Use precise scientific terminology, SI units, and field-specific vocabulary. "
        "Preserve chemical formulas, mathematical notation, and technical abbreviations exactly."
    ),
    "general": (
        "You are a professional translator. "
        "Preserve the original meaning, tone, and style of the text."
    ),
}

# Shared with block/element/tree paths and the PDF-overlay adapter.
TRANSLATION_CONSTRAINTS = """\
TRANSLATE into the target language ALL readable content: body prose, headings,
section titles, table-of-contents entries, captions, blurbs, and imprint
descriptive sentences.

KEEP UNCHANGED only these identifiers (copy verbatim):
- Person names (authors, editors, photographers)
- Publisher / imprint house names
- ISBNs, library catalog codes (e.g. УДК, ББК, CIP), pure alphanumeric IDs
- Acronyms and technical identifiers (optional short target-language gloss once)
- Mathematical formulas, variable names, code spans
- Place names that are proper nouns (cities, streets)

Do NOT leave whole sentences, TOC lines, or descriptive phrases in the source
language. If a line mixes a proper noun with descriptive words, translate the
descriptive words and keep the proper noun.

PUBLISHING TERMS (covers, title pages, imprint) — use exactly these renderings:
- Revised edition → Tái bản có sửa đổi; 3rd edition → Tái bản lần thứ 3
- Fully updated → Cập nhật toàn diện
- Application manual → Sổ tay ứng dụng; Reference manual → Sổ tay tham khảo
- Handbook → Sổ tay; Engineer's guide → Cẩm nang kỹ sư; Course material → Tài liệu giảng dạy
- Proceedings → Kỷ yếu; Edited by / Editor → Chủ biên
- Special issue → Số chuyên đề; Printed edition → Bản in
- Thesis submitted for the degree of Doctor of Philosophy → Luận án tiến sĩ
- For private circulation only → Lưu hành nội bộ; All rights reserved → Bảo lưu mọi quyền"""


# Figure words are drawn back in place of the source: short, and every word translated.
_LABEL_PROMPT = """{system}

TASK: Translate each label below, read from a technical figure (axis titles,
legends, block and arrow names), from {src} to {tgt}.
{glossary}
RULES:
- One output line per label, starting with the same ⟦k⟧ marker.
- Translate every ordinary word, even a single one ("Start", "Diode", "Load").
- OCR often dropped the spaces between words ("Faulttolerantcontrolenabled" is
  "Fault tolerant control enabled"): translate those words too.
- Keep variable names, symbols, units and part numbers as written (Vout, Rload,
  Tj(max), kHz, SEMiX50), and keep acronyms short (DUT, PWM, THD): never expand them.
- About as short as the label: the translation is drawn in the label's place.

LABELS:
{listing}

TRANSLATED LABELS:"""

# Second chance for a unit whose answer was unusable: stricter and cooler.
_STRICT_PROMPT = """ROLE: {system}

TASK: Translate the SOURCE TEXT below from {src} into {tgt}. A previous answer
was rejected because {why}.

CONSTRAINTS:
- Write {tgt} only: no sentence, heading, caption or phrase may stay in {src}.
- Copy numbers, units, dates, person names, formulas, variable names, code and
  citation markers verbatim.
- Keep markdown markers and line breaks where the source has them.
- Translate each sentence exactly once; never repeat a phrase.
{shape}{glossary}
OUTPUT FORMAT: The {tgt} translation only — no preamble, notes, quotes, or the
source text.

SOURCE TEXT:
{text}

{tgt} TRANSLATION:"""

_STRICT_WHY = {
    "wrong_language": "it was not in {tgt}",
    "untranslated": "it was not in {tgt}",
    "degenerate": "it repeated the same words over and over",
    "empty": "it was empty",
    "length_ratio": "its length did not match the source (text dropped or invented)",
}


_ECHOED_LABEL_RE = re.compile(
    r"^\s*(?:translated (?:title|text|labels?|cells?)|corrected translation)\s*:\s*", re.I
)


def _has_letters(text: str) -> bool:
    return any(ch.isalpha() for ch in text)


# Accents Vietnamese shares with French: Vietnamese when no French word comes with them.
_SHARED_ACCENT_RE = re.compile("[àáâãèéêìíòóôõùúý]", re.I)
_FRENCH_WORD_RE = re.compile(
    r"\b(?:le|la|les|des|du|de|et|est|sont|pour|par|avec|une|un|dans|sur|au|aux)\b", re.I
)
_URL_EMAIL_RE = re.compile(r"https?://\S+|www\.\S+|\S+@\S+\.\w+")
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_CITATION_RE = re.compile(r"\[[\d,\s–-]+\]")
_PROSE_WORD_RE = re.compile(r"[^\W\d_]{3,}")
# Bibliography entries keep their source wording on purpose.
_REFERENCE_RE = re.compile(
    r"^\s*\[\d+(?:\.\d+)*\]|^\s*\d{1,3}\.\s+[^\W\d_][\w'-]*,\s*[^\W\d_]\."
    r"|\bet al\b|\bdoi\b|\bpp?\.\s*\d|\bvol\.|\bIn:\s|\bProc\.|\(\d{4}\)|,\s*\d{4}\s*[.,;]"
    r"|\b(?:19|20)\d{2}\s*[,;]\s*\d+\s*[,;]|\bISBN\b|\bISSN\b",
    re.I,
)
_INITIAL_RE = re.compile(r"\b[A-ZА-ЯЁ]\.")
_NAME_LIST_SEP_RE = re.compile(r"[,;•\n]")
_NAME_CONNECTORS = frozenset({"and", "und", "the", "for", "von", "van", "der", "del", "des"})
_TOC_LINE_RE = re.compile(r"(?:\.{3,}|…+)\s*\d{1,4}\s*$")
_PROSE_MIN_WORDS = 4


def _reads_vietnamese(text: str) -> bool:
    if looks_vietnamese(text):
        return True
    return bool(_SHARED_ACCENT_RE.search(text)) and not _FRENCH_WORD_RE.search(text)


def _latin_or_cyrillic(ch: str) -> bool:
    return ch.isascii() or "À" <= ch <= "ɏ" or "Ѐ" <= ch <= "ӿ"


def left_in_source_language(text: str) -> bool:
    """True when ``text`` is prose in a Latin or Cyrillic source language with no
    Vietnamese in it. Formulas, references, author lines, URLs/e-mails, TOC lines
    and short codes are not prose and never count."""
    raw = unicodedata.normalize("NFC", text or "")
    if _REFERENCE_RE.search(raw):
        return False
    plain = _CITATION_RE.sub(" ", _URL_EMAIL_RE.sub(" ", strip_math(_MD_IMAGE_RE.sub(" ", raw))))
    if "=" in plain or _reads_vietnamese(plain):
        return False
    words = _PROSE_WORD_RE.findall(plain)
    if len(words) < _PROSE_MIN_WORDS:
        return False
    letters = [ch for ch in plain if ch.isalpha()]
    if len(letters) < 0.6 * sum(not ch.isspace() for ch in plain):
        return False
    if sum(_latin_or_cyrillic(ch) for ch in letters) < 0.9 * len(letters):
        return False
    lines = [ln for ln in plain.splitlines() if ln.strip()]
    if looks_like_toc_text(plain) or 2 * sum(bool(_TOC_LINE_RE.search(ln)) for ln in lines) > len(
        lines
    ):
        return False
    # "A. Charoy, CERN, Geneva" / "Paul Scherrer Institute, Villigen": author and
    # affiliation lines are proper nouns, kept as written.
    lower = [w for w in words if not w[0].isupper() and w.lower() not in _NAME_CONNECTORS]
    listed = (
        _INITIAL_RE.search(plain) or _NAME_LIST_SEP_RE.search(plain) or _URL_EMAIL_RE.search(raw)
    )
    return not (listed and len(lower) <= 0.25 * len(words))


class StructuredTranslator(BaseEnricher):
    """
    Translates document structure from source to target language.

    Preserves hierarchical organization while translating:
    - Titles
    - Text content
    - Summaries
    - Other textual fields
    """

    _DOMAIN_INSTRUCTIONS = DOMAIN_INSTRUCTIONS

    # Texts longer than this skip the per-run memo cache — duplicates are
    # rare past header/footer scale and the dict would just hold memory.
    _MEMO_MAX_CHARS = 500

    # A degraded run keeps its count in full but only this many example units.
    _DEGRADED_SAMPLE_LIMIT = 20
    _DEGRADED_SAMPLE_CHARS = 200

    # An unusable answer gets this many more tries with _STRICT_PROMPT before the
    # unit falls back to its source text.
    _STRICT_RETRIES = 2
    _STRICT_TEMPERATURE = 0.2

    def __init__(
        self,
        llm_client,
        source_lang: str,
        target_lang: str,
        chunk_size: int = 8000,
        domain: str = "general",
    ):
        """
        Initialize translator.

        Args:
            llm_client: LLM client for translations
            source_lang: Source language code (e.g., 'en', 'vi')
            target_lang: Target language code (e.g., 'en', 'vi')
            chunk_size: Maximum tokens per translation chunk
            domain: Translation domain hint — 'general', 'military', 'education', 'science'
        """
        super().__init__(llm_client)
        self.source_lang = normalize_lang_code(source_lang)
        self.target_lang = normalize_lang_code(target_lang)
        self.chunk_size = chunk_size
        self.domain = domain
        # Units whose output failed validation after retries and fell back
        # to source text — surfaced in the task result for transparency.
        self.degraded_units = 0
        self.degraded_samples: List[Dict[str, str]] = []
        # Set by the caller so a degraded unit can be traced back to its run.
        self.document_id: Optional[str] = None
        self.translation_id: Optional[str] = None
        # Per-run translation memo: (kind, normalized_text) → asyncio.Future.
        # Instance is created per translation run, so scope/invalidations
        # are automatic.
        self._memo: dict = {}
        # Optional persistent unit cache (services/translators/_cache.py) —
        # when set, completed units survive crashes/retries so a re-run only
        # translates what's missing.
        self.unit_cache = None
        # Source term → Vietnamese term (utils/glossary.py), set by the caller.
        self.glossary: Dict[str, str] = {}
        # Source term → renderings a specialist accepts (the termbase); a unit that
        # renders none of them gets one targeted repair (see _enforce_terms).
        self.term_forms: Dict[str, List[str]] = {}
        self.term_repairs = 0
        self._repaired: Dict[tuple, str] = {}
        self._system_instruction = self._DOMAIN_INSTRUCTIONS.get(
            domain, self._DOMAIN_INSTRUCTIONS["general"]
        )

    def _output_budget(self, text: str) -> int:
        """max_tokens for a translation call — whatever slot budget remains
        after the source text and prompt scaffold. Without this the model
        default applies and long chunks are silently truncated mid-slot."""
        from config.settings import settings

        source_tokens = self.count_tokens(text)
        return max(
            256,
            settings.ai_chunk_tokens - source_tokens - settings.translation_prompt_overhead_tokens,
        )

    async def _with_memo(self, kind: str, text: str, produce) -> str:
        """Share one in-flight/completed translation per (kind, text) —
        repeated short strings (page headers/footers) recur on every page of
        a large book. Concurrent duplicates await the same future."""
        key = (kind, text)
        fut = self._memo.get(key)
        if fut is not None:
            return await fut
        fut = asyncio.get_running_loop().create_future()
        self._memo[key] = fut
        try:
            result = await produce()
        except BaseException as exc:
            self._memo.pop(key, None)
            fut.set_exception(exc)
            raise
        fut.set_result(result)
        return result

    async def _cached(self, kind: str, text: str, produce) -> str:
        """Consult/populate the persistent unit cache around `produce`.
        Degraded results (fell back to source after failed validation) are
        never cached — freezing a bad output would survive retries."""
        cache = self.unit_cache
        if cache is not None:
            hit = cache.get(kind, text)
            if hit is not None:
                return hit
        degraded_before = self.degraded_units
        result = await produce()
        if cache is not None and self.degraded_units == degraded_before:
            cache.put(kind, text, result)
        return result

    def _validate(self, source: str, out: str, finish_reason):
        """validate_translation, plus (into Vietnamese) prose answered in the source
        language — too short for language-id, so the generic check lets it pass."""
        from .validation import ValidationResult, validate_translation

        result = validate_translation(source, out, self.target_lang, finish_reason)
        if (
            result.ok
            and self.target_lang == "vi"
            and left_in_source_language(out)
            and left_in_source_language(source)
        ):
            return ValidationResult(False, "untranslated")
        return result

    async def _translate_validated(self, prompt: str, source: str, kind: str):
        """One try with ``prompt``; an unusable answer (not truncated) gets up to
        _STRICT_RETRIES more tries of this unit alone with _STRICT_PROMPT at a
        lower temperature. Returns ``(output, reason)`` like process_validated."""
        budget = self._output_budget(source)

        def validator(out, finish):
            return self._validate(source, out, finish)

        output, reason = await self.process_validated(
            prompt, validator=validator, max_retries=1, max_tokens=budget
        )
        if reason is None or reason == "truncated":
            return output, reason
        strict, strict_reason = await self.process_validated(
            self._strict_prompt(source, kind, reason),
            validator=validator,
            max_retries=self._STRICT_RETRIES,
            max_tokens=budget,
            temperature=self._STRICT_TEMPERATURE,
        )
        if strict_reason is None:
            # The prompt ends "Vietnamese TRANSLATION:"; drop it if echoed back.
            tgt = re.escape(lang_name(self.target_lang))
            return re.sub(rf"^\s*{tgt} translation\s*:\s*", "", strict, flags=re.I), None
        return strict or output, strict_reason

    def _strict_prompt(self, source: str, kind: str, reason: str) -> str:
        tgt = lang_name(self.target_lang)
        why = _STRICT_WHY.get(reason, "it could not be used").format(tgt=tgt)
        shape = (
            "- It is a title or caption: keep it about as short as the source.\n"
            if kind == "title"
            else ""
        )
        return _STRICT_PROMPT.format(
            system=self._system_instruction,
            src=lang_name(self.source_lang),
            tgt=tgt,
            why=why,
            shape=shape,
            glossary=glossary_clause(self.glossary, source),
            text=source,
        )

    async def translate_text(self, text: str, _split_depth: int = 0) -> str:
        out = settle_terms(await self._translate_text_any(text, _split_depth), self.glossary)
        return await self._enforce_terms("text", text, out)

    async def _translate_text_any(self, text: str, _split_depth: int = 0) -> str:
        """
        Translate a piece of text, validating the output (empty / truncated /
        degenerate / wrong-language completions are retried, a truncated
        chunk is split in half deterministically, and after retries the unit
        degrades to source text instead of failing the document).

        Args:
            text: Text to translate

        Returns:
            Translated text
        """
        if not text or not text.strip():
            return text
        if self.source_lang == self.target_lang:
            return text
        if not _has_letters(text):
            return text  # "(" or "12.5 %": nothing to translate, the LLM only asks back

        # TOC pages are usually one fat layout element (dozens of leader-dot
        # lines). Even when under the token chunk budget, a single LLM call
        # truncates or leaves the source language — translate line batches.
        if _split_depth == 0:
            if looks_like_toc_text(text):
                return await self._translate_toc_lines(text)

        # Long TOC / imprint blocks must chunk first — a single call leaves a
        # tiny output budget, truncates, then degrades to source (still Russian).
        if _split_depth == 0 and self.count_tokens(text) > self.chunk_size:
            return await self.translate_text_chunked(text)

        if _split_depth == 0 and len(text) <= self._MEMO_MAX_CHARS:
            return await self._with_memo(
                "text",
                text.strip(),
                lambda: self._cached("text", text, lambda: self._translate_text_impl(text)),
            )
        if _split_depth == 0:
            return await self._cached("text", text, lambda: self._translate_text_impl(text))
        return await self._translate_text_impl(text, _split_depth)

    async def _translate_text_impl(self, text: str, _split_depth: int = 0) -> str:
        src = lang_name(self.source_lang)
        tgt = lang_name(self.target_lang)
        prompt = f"""{self._system_instruction}

TASK: Translate the following text from {src} to {tgt}.

{TRANSLATION_CONSTRAINTS}
{glossary_clause(self.glossary, text)}
STRUCTURE PRESERVATION:
- Preserve all markdown formatting: **bold**, *italic*, `code`, links, headers, lists.
- Preserve paragraph breaks and section boundaries.
- Preserve numbered lists, bullet structures, and TOC leader dots (.....).
- Do NOT translate content inside code blocks or inline code spans.

OUTPUT: Return ONLY the translated text. No preamble, no commentary, no explanation.

SOURCE TEXT:
{text}

TRANSLATED TEXT:"""

        output, reason = await self._translate_validated(prompt, text, "text")
        if reason is None:
            return output.strip()

        # Truncated chunk → deterministic fix: split in half and recurse.
        if reason == "truncated" and _split_depth < 3 and self.count_tokens(text) > 512:
            halves = self.chunk_text(text, max_tokens=max(256, self.count_tokens(text) // 2))
            if len(halves) > 1:
                parts = await asyncio.gather(
                    *(self.translate_text(h, _split_depth + 1) for h in halves)
                )
                return "\n\n".join(parts)

        self._note_degraded(reason, text)
        return (output or text).strip()

    def _note_degraded(self, reason: str, source: str) -> None:
        logger.warning(
            "Translation unit degraded to source text after retries (%s) doc=%s translation=%s",
            reason,
            self.document_id,
            self.translation_id,
        )
        self.degraded_units += 1
        if len(self.degraded_samples) < self._DEGRADED_SAMPLE_LIMIT:
            self.degraded_samples.append(
                {"reason": reason, "text": source.strip()[: self._DEGRADED_SAMPLE_CHARS]}
            )

    def degraded_report(self) -> Optional[Dict[str, Any]]:
        """{"count", "samples"} for the Translation row; None when nothing degraded."""
        if not self.degraded_units:
            return None
        return {"count": self.degraded_units, "samples": list(self.degraded_samples)}

    async def _translate_toc_lines(self, text: str) -> str:
        """Translate a TOC/index block as small line batches (order preserved)."""
        from utils.toc_text import split_toc_line_batches

        batches = split_toc_line_batches(text)
        if len(batches) <= 1:
            # Still one unit — fall through to normal path with depth>0 so we
            # do not re-enter TOC detection.
            return await self.translate_text(text, _split_depth=1)

        from config.settings import settings as _settings

        semaphore = asyncio.Semaphore(max(1, _settings.translation_parallelism))

        async def _one(batch: str) -> str:
            async with semaphore:
                return await self.translate_text(batch, _split_depth=1)

        parts = await asyncio.gather(*(_one(b) for b in batches))
        return "\n".join(parts)

    async def translate_text_chunked(self, text: str) -> str:
        """
        Translate long text by chunking.

        Args:
            text: Long text to translate

        Returns:
            Translated text
        """
        if not text or not text.strip():
            return text

        # Check if chunking needed
        if self.count_tokens(text) <= self.chunk_size:
            return await self.translate_text(text)

        # Split into chunks
        chunks = self.chunk_text(text, max_tokens=self.chunk_size)

        # Translate chunks concurrently (bounded), preserving order
        from config.settings import settings as _settings

        semaphore = asyncio.Semaphore(max(1, _settings.translation_parallelism))

        async def _translate_chunk(chunk: str) -> str:
            async with semaphore:
                return await self.translate_text(chunk)

        translated_chunks = await asyncio.gather(*(_translate_chunk(chunk) for chunk in chunks))

        # Combine chunks
        return "\n\n".join(translated_chunks)

    async def translate_labels(self, labels: List[str]) -> List[str]:
        """Translate the words of a figure (axis titles, legends, block names)."""
        return await self.translate_cells(labels, kind="label")

    async def translate_cells(self, cells: List[str], kind: str = "cell") -> List[str]:
        """Translate short table cells in marked batches; order and duplicates kept."""
        if self.source_lang == self.target_lang:
            return list(cells)
        done: Dict[str, str] = {}
        pending: List[str] = []
        for cell in dict.fromkeys(c for c in cells if c and c.strip()):
            hit = self.unit_cache.get(kind, cell) if self.unit_cache is not None else None
            if hit is not None:
                done[cell] = hit
            else:
                pending.append(cell)
        batches = [
            pending[i : i + _CELL_BATCH_SIZE] for i in range(0, len(pending), _CELL_BATCH_SIZE)
        ]
        results = await asyncio.gather(*(self._translate_cell_batch(b, kind) for b in batches))
        for batch, translated in zip(batches, results):
            done.update(zip(batch, translated))
        return [done.get(cell, cell) for cell in cells]

    async def _translate_cell_batch(self, batch: List[str], kind: str = "cell") -> List[str]:
        src = lang_name(self.source_lang)
        tgt = lang_name(self.target_lang)
        listing = "\n".join(f"⟦{k}⟧ {' '.join(c.split())}" for k, c in enumerate(batch, 1))
        if kind == "label":
            prompt = _LABEL_PROMPT.format(
                system=self._system_instruction,
                src=src,
                tgt=tgt,
                glossary=glossary_clause(self.glossary, listing),
                listing=listing,
            )
        else:
            prompt = f"""{self._system_instruction}

TASK: Translate each table cell below from {src} to {tgt}.

{TRANSLATION_CONSTRAINTS}
{glossary_clause(self.glossary, listing)}
RULES:
- One output line per cell, starting with the same ⟦k⟧ marker.
- Keep numbers, units, symbols, part numbers and code unchanged.

CELLS:
{listing}

TRANSLATED CELLS:"""
        try:
            raw = await self.llm_client.chat_completion(
                prompt, max_tokens=self._output_budget(listing)
            )
        except Exception as exc:
            logger.warning("Table cell batch failed (%s) — translating cells one by one", exc)
            raw = ""
        parsed: Dict[int, str] = {}
        for line in str(raw or "").splitlines():
            matched = _CELL_LINE_RE.match(line)
            if matched and matched.group(2).strip():
                parsed[int(matched.group(1))] = matched.group(2).strip()

        out: List[str] = []
        for k, cell in enumerate(batch, 1):
            translated = parsed.get(k)
            if translated is None:
                translated = await self.translate_title(cell)
            elif self.unit_cache is not None:
                self.unit_cache.put(kind, cell, translated)
            out.append(translated)
        return out

    async def translate_title(self, title: str) -> str:
        """
        Translate a title/heading.

        Args:
            title: Title to translate

        Returns:
            Translated title
        """
        if not title or not title.strip():
            return title
        if self.source_lang == self.target_lang:
            return title
        if not _has_letters(title):
            return title

        if len(title) <= self._MEMO_MAX_CHARS:
            out = await self._with_memo(
                "title",
                title.strip(),
                lambda: self._cached("title", title, lambda: self._translate_title_impl(title)),
            )
        else:
            out = await self._cached("title", title, lambda: self._translate_title_impl(title))
        # The prompt ends "Translated title:"; cached answers may still carry the echo.
        out = settle_terms(_ECHOED_LABEL_RE.sub("", out or "", count=1), self.glossary)
        return await self._enforce_terms("title", title, out)

    # The repair may change only the term's words: a much shorter or longer answer
    # rewrote the unit.
    _REPAIR_LENGTH = (0.7, 1.4)

    async def _enforce_terms(self, kind: str, source: str, out: str) -> str:
        """Check a unit (fresh or cached) against the termbase; when it renders a term
        none of the accepted ways, ask once for a repair of just those terms."""
        if not self.term_forms or self.target_lang != "vi" or not looks_vietnamese(out):
            return out
        found = find_terms(source, tuple(self.term_forms))
        missing = {
            src: self.term_forms[src] for src in found if not renders(out, self.term_forms[src])
        }
        if not missing:
            return out
        key = (kind, source)
        if key not in self._repaired:
            fixed = await self._repair_terms(source, out, missing)
            self._repaired[key] = fixed or out
            if fixed:
                self.term_repairs += 1
                if self.unit_cache is not None:
                    self.unit_cache.put(kind, source, fixed)
        return self._repaired[key]

    async def _repair_terms(self, source: str, out: str, missing: Dict[str, List[str]]):
        terms = "\n".join(
            f"- {src} → {sentence_case_term(src, forms[0])}" for src, forms in missing.items()
        )
        prompt = f"""{self._system_instruction}

TASK: Correct the terminology of a {lang_name(self.target_lang)} translation. These source terms must be rendered exactly as given:
{terms}

RULES: Change only the words that render these terms, and the grammar right around them. Keep everything else exactly as it is: wording, numbers, formulas, markdown and line breaks. Output only the corrected translation.

SOURCE TEXT:
{source}

TRANSLATION:
{out}

CORRECTED TRANSLATION:"""
        from .validation import validate_translation

        output, reason = await self.process_validated(
            prompt,
            validator=lambda o, finish: validate_translation(source, o, self.target_lang, finish),
            max_tokens=self._output_budget(out),
        )
        fixed = _ECHOED_LABEL_RE.sub("", (output or "").strip(), count=1).strip()
        low, high = self._REPAIR_LENGTH
        if reason is not None or not fixed or not low <= len(fixed) / max(len(out), 1) <= high:
            return None
        if all(not renders(fixed, forms) for forms in missing.values()):
            return None
        return settle_terms(fixed, self.glossary)

    async def _translate_title_impl(self, title: str) -> str:
        src = lang_name(self.source_lang)
        tgt = lang_name(self.target_lang)
        prompt = f"""{self._system_instruction}

TASK: Translate this title/heading from {src} to {tgt}.
{glossary_clause(self.glossary, title)}Keep it concise. Preserve any markdown formatting markers (#, ##, **, etc.).
Translate descriptive words; keep only person names / publisher names / codes unchanged.

Title: {title}

Translated title:"""

        output, reason = await self._translate_validated(prompt, title, "title")
        if reason is not None:
            self._note_degraded(reason, title)
            return (output or title).strip()
        return output.strip()

    async def translate_node(self, node: Dict, depth: int = 0) -> Dict:
        """
        Translate a single node recursively.

        Args:
            node: Node dictionary to translate
            depth: Current depth (for progress display)

        Returns:
            Translated node
        """
        indent = "  " * depth
        title = node.get("title", "Untitled")
        logger.debug("%sTranslating: %s...", indent, title[:50])

        # Create copy to avoid modifying original
        translated_node = node.copy()

        # Translate title
        if "title" in node and node["title"]:
            translated_node["title"] = await self.translate_title(node["title"])

        # Translate text content if present
        if "text" in node and node["text"]:
            logger.debug("%s  → Translating text content...", indent)
            translated_node["text"] = await self.translate_text_chunked(node["text"])

        # Translate summary if present
        if "summary" in node and node["summary"]:
            logger.debug("%s  → Translating summary...", indent)
            translated_node["summary"] = await self.translate_text(node["summary"])

        # Recursively translate child nodes
        if "nodes" in node and node["nodes"]:
            logger.debug("%s  → Translating %d child nodes...", indent, len(node["nodes"]))
            translated_children = []
            for child in node["nodes"]:
                translated_child = await self.translate_node(child, depth + 1)
                translated_children.append(translated_child)
            translated_node["nodes"] = translated_children

        return translated_node

    async def translate_structure(
        self,
        structure: List[Dict],
        *,
        on_progress: Optional[Callable[[int, str], Any]] = None,
    ) -> List[Dict]:
        """
        Translate entire document structure.

        Every (node, field) unit across the whole tree is independent, so
        they are collected in one DFS pass and translated with bounded
        concurrency instead of one awaited call per node (the old serial
        walk left the LLM idle between nodes on large trees).

        Args:
            structure: List of root nodes
            on_progress: optional callback fired as units complete, so callers
                on very large trees (hours-long runs) get incremental progress
                instead of silence until the very end.

        Returns:
            Translated structure (deep copy — source nodes untouched)
        """
        import copy

        from config.settings import settings as _settings
        from services.translators._parallel import run_parallel

        logger.info(
            "Starting translation: %s → %s (%d root nodes)",
            self.source_lang,
            self.target_lang,
            len(structure),
        )

        translated_structure = copy.deepcopy(structure)

        units: List[tuple] = []  # (node_ref, field, translate_fn)

        def collect(node: Dict) -> None:
            if node.get("title"):
                units.append((node, "title", self.translate_title))
            if node.get("text"):
                units.append((node, "text", self.translate_text_chunked))
            if node.get("summary"):
                units.append((node, "summary", self.translate_text))
            for child in node.get("nodes") or []:
                collect(child)

        for root in translated_structure:
            collect(root)

        async def worker(_idx: int, unit: tuple) -> None:
            node, field, translate = unit
            node[field] = await translate(node[field])

        await run_parallel(
            units,
            worker,
            parallelism=max(1, _settings.translation_parallelism),
            on_progress=on_progress,
            progress_label="Unit",
        )

        logger.info("Translation complete (%d units)", len(units))
        return translated_structure

"""DOMAIN_PROFILE — name the document's specialty and pin its recurring terms.

Runs once after the tree is built. Every later digest stage reads the result
(``Document.domain_profile`` / ``Document.termbase``), so the title, keywords,
summary and chapters speak one specialist Vietnamese instead of each translating
word by word on its own.
"""

import logging
import re
from typing import Any, Dict, List, Optional

from core.spatial.zone_classifier import split_chapter_heading
from data.database import get_db_manager
from services.base_service import BaseTaskService
from utils.domain_profile import domain_clause, merge_termbase, parse_profile, parse_termbase
from utils.terminology import find_terms, load_dictionaries, renders, stems

logger = logging.getLogger(__name__)

EXCERPT_CHARS = 6000
OUTLINE_MAX_TITLES = 150
TERMBASE_MAX_TERMS = 150
TERM_MAX_WORDS = 6
# A dictionary applies to a document where this many of its entries occur.
MIN_DICTIONARY_HITS = 5
TEXT_MAX_CHARS = 3_000_000
SENSE_SCAN_CHARS = 600_000
SENSE_EXAMPLES = 2
HEADING_MIN_WORDS = 4
_ARTICLES = {"the", "a", "an"}
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_NUMBERING_RE = re.compile(r"^\s*\d+(?:\.\d+)*\.?\s+")


def outline_titles(tree: Any, depth: int = 2) -> List[str]:
    """Heading titles of the top ``depth`` levels, without «Chapter N» / «1.2» labels."""
    titles: List[str] = []
    seen = set()

    def walk(node: Dict[str, Any], level: int) -> None:
        for child in node.get("children") or []:
            if not isinstance(child, dict):
                continue
            raw = str(child.get("title") or "").strip()
            title = _NUMBERING_RE.sub("", split_chapter_heading(raw)[1] or raw).strip()
            if title and title.casefold() not in seen:
                seen.add(title.casefold())
                titles.append(title)
            if level < depth:
                walk(child, level + 1)

    if isinstance(tree, dict):
        walk(tree, 1)
    return titles[:OUTLINE_MAX_TITLES]


def _is_heading(src: str, headings: set) -> bool:
    """A whole heading of 4+ words, or a phrase opening with an article, is not a term."""
    key = stems(src)
    first = src.split()[0].casefold() if src.split() else ""
    return (key in headings and len(key) >= HEADING_MIN_WORDS) or first in _ARTICLES


def _agrees_with(dictionaries, src: str, vi: str) -> bool:
    """A proposed term built on dictionary terms must render each of them as the
    dictionary accepts («quasi-resonant» inside it may not become «cộng hưởng giả»)."""
    for d in dictionaries:
        for form in find_terms(src, d.sources):
            entry = d.lookup(form)
            if not renders(vi, [f for sense in entry.senses for f in sense.forms]):
                return False
    return True


class DomainProfileService(BaseTaskService):
    async def run_for_pipeline(
        self, document_id: str, task_id: Optional[str] = None
    ) -> Dict[str, Any]:
        from api.dependencies import get_llm_client

        llm = get_llm_client()
        self._progress(task_id, 10, "Đang đọc mục lục và phần đầu tài liệu")
        inputs = self._load_inputs(document_id)

        self._progress(task_id, 30, "Đang xác định lĩnh vực, ngành, chuyên ngành")
        profile = await self._profile(llm, inputs)

        self._progress(task_id, 60, "Đang lập bảng thuật ngữ")
        termbase = await self._termbase(llm, inputs, profile)

        self._progress(task_id, 90, "Đang lưu hồ sơ lĩnh vực")
        self._save(document_id, profile, termbase)
        self._progress(task_id, 100, "Hoàn tất")
        return {"profile": profile, "terms": len(termbase)}

    # ── LLM calls ────────────────────────────────────────────────────

    async def _profile(self, llm, inputs: Dict[str, Any]) -> Dict[str, Any]:
        from utils.doc_kind import resolve_doc_kind_async

        prompt = (
            "You are a senior librarian classifying a document for a military technical "
            "academy's catalogue.\n\n"
            "TASK: From the title, contents and opening text, state the document's FIELD "
            "(lĩnh vực), DISCIPLINE (ngành) and SPECIALTY (chuyên ngành), each in Vietnamese "
            "(the standard name used in Vietnamese textbooks) and in English.\n"
            "If the document is a volume of independent papers covering several areas, also "
            'list those areas in "clusters".\n\n'
            "RULES: Judge only from the text below, which may be in any language. Give the "
            "specialty its established Vietnamese name, not a literal translation "
            "(e.g. Ballistics → Đạn đạo học).\n\n"
            "OUTPUT: JSON only —\n"
            '{"field": {"vi": "", "en": ""}, "discipline": {"vi": "", "en": ""}, '
            '"specialty": {"vi": "", "en": ""}, "clusters": [{"vi": "", "en": ""}], '
            '"summary_en": "one sentence"}\n\n'
            f"TITLE: {inputs['title']}\n\n"
            f"CONTENTS:\n{chr(10).join(inputs['outline'])}\n\n"
            f"OPENING TEXT:\n{inputs['excerpt'][:EXCERPT_CHARS]}\n\nJSON:"
        )
        profile: Dict[str, Any] = {}
        try:
            profile = parse_profile(llm.extract_json(await llm.chat_completion(prompt)))
        except Exception as exc:
            logger.warning("domain profile: model answer unusable (%s)", exc)

        kind = await resolve_doc_kind_async(
            llm, inputs.get("explicit_kind"), title=inputs["title"], text=inputs["excerpt"]
        )
        return {**profile, "doc_kind": kind["doc_kind"]}

    async def _termbase(
        self, llm, inputs: Dict[str, Any], profile: Dict[str, Any]
    ) -> Dict[str, Dict[str, Any]]:
        """Dictionary terms first (checked knowledge), then the model's proposals for the
        rest, each reviewed by a second pass before it is kept."""
        text = inputs.get("text") or "\n".join([*inputs["outline"], inputs.get("excerpt", "")])
        dictionaries = [d for d in load_dictionaries() if d.hits(text) >= MIN_DICTIONARY_HITS]
        pinned = await self._dictionary_terms(llm, text, inputs["outline"], profile, dictionaries)
        covered = {stems(src) for d in dictionaries for src in d.sources}
        headings = {stems(h) for h in inputs["outline"]}
        proposed = {
            src: row
            for src, row in (await self._proposed_terms(llm, inputs, profile)).items()
            if stems(src) not in covered
            and len(stems(src)) <= TERM_MAX_WORDS
            and not _is_heading(src, headings)
            and _agrees_with(dictionaries, src, row["vi"])
        }
        return {**await self._reviewed(llm, proposed, profile), **pinned}

    async def _dictionary_terms(
        self, llm, text: str, outline: List[str], profile: Dict[str, Any], dictionaries
    ) -> Dict[str, Dict[str, Any]]:
        """The document's terms the dictionaries know: those found twice in the text or
        once in a heading, each in the sense the document uses."""
        headings = "\n".join(outline)
        found = []
        for d in dictionaries:
            in_headings = find_terms(headings, d.sources)
            for src, count in find_terms(text, d.sources).items():
                if count >= 2 or src in in_headings:
                    found.append((src, d.lookup(src)))
        ambiguous = {e.src[0]: e for _, e in found if len(e.senses) > 1}
        chosen = await self._choose_senses(llm, ambiguous, text, profile)
        pinned: Dict[str, Dict[str, Any]] = {}
        for src, entry in found:
            index = chosen.get(entry.src[0], 0)
            sense = entry.senses[index]
            pinned[src] = {
                "vi": sense.vi,
                "en": entry.src[0],
                "alt": list(sense.alt),
                "sense": index,
                "origin": "dictionary",
            }
        return pinned

    async def _choose_senses(self, llm, ambiguous: Dict[str, Any], text: str, profile) -> Dict:
        """One sense per term for the whole document (one sense per discourse), picked
        by the model from the dictionary's senses and the document's own sentences."""
        if not ambiguous:
            return {}
        examples: Dict[str, List[str]] = {src: [] for src in ambiguous}
        forms = {form: src for src, e in ambiguous.items() for form in e.src}
        for sentence in _SENTENCE_RE.split(text[:SENSE_SCAN_CHARS]):
            for form in find_terms(sentence, tuple(forms)):
                bucket = examples[forms[form]]
                if len(bucket) < SENSE_EXAMPLES:
                    bucket.append(" ".join(sentence.split())[:300])
        blocks = []
        for src, entry in ambiguous.items():
            meanings = "\n".join(f"  {n}. {s.when}" for n, s in enumerate(entry.senses, 1))
            shown = "\n".join(f"  - {e}" for e in examples[src]) or "  (none)"
            blocks.append(f'TERM "{src}":\n{meanings}\n  EXAMPLES:\n{shown}')
        prompt = (
            "You are a terminologist for Vietnamese technical publishing.\n\n"
            f"{domain_clause(profile)}\n"
            "TASK: Each term below has several meanings. From the examples taken from this "
            "document, say which meaning the document uses.\n\n"
            + "\n\n".join(blocks)
            + '\n\nOUTPUT: JSON object only — {"term": meaning number}\n\nJSON:'
        )
        try:
            answer = llm.extract_json(await llm.chat_completion(prompt, max_tokens=500))
        except Exception as exc:
            logger.warning("domain profile: sense choice unusable (%s)", exc)
            return {}
        chosen = {}
        for src, number in (answer if isinstance(answer, dict) else {}).items():
            entry = ambiguous.get(src)
            if entry and str(number).isdigit() and 1 <= int(number) <= len(entry.senses):
                chosen[src] = int(number) - 1
        return chosen

    async def _proposed_terms(
        self, llm, inputs: Dict[str, Any], profile: Dict[str, Any]
    ) -> Dict[str, Dict[str, Any]]:
        if not inputs["outline"]:
            return {}
        prompt = (
            "You are a terminologist for Vietnamese technical publishing.\n\n"
            f"{domain_clause(profile)}\n"
            "TASK: From the headings below pick the specialist terms (not generic words) "
            f"that recur in the document, at most {TERMBASE_MAX_TERMS}. For each give the "
            "standard Vietnamese term used by specialists in this field and the English "
            "term.\n\n"
            "RULES: One Vietnamese term per source term. Keep the source term exactly as "
            "written in the headings. Do not invent terms that are not in the headings. "
            f"A term is a noun phrase of at most {TERM_MAX_WORDS} words naming a device, "
            "quantity, phenomenon or method — never a whole heading or a sentence. Keep "
            "product, software and company names as written. Where there is no settled "
            "Vietnamese term and specialists write the source word, give the source term "
            "itself as vi rather than coining a word-by-word translation.\n\n"
            'OUTPUT: JSON array only — [{"src": "", "vi": "", "en": ""}]\n\n'
            f"HEADINGS:\n{chr(10).join(inputs['outline'])}\n\nJSON:"
        )
        try:
            rows = llm.extract_json(await llm.chat_completion(prompt, max_tokens=4000))
        except Exception as exc:
            logger.warning("domain profile: termbase answer unusable (%s)", exc)
            return {}
        return {src: {**row, "origin": "model"} for src, row in parse_termbase(rows).items()}

    async def _reviewed(
        self, llm, proposed: Dict[str, Dict[str, Any]], profile: Dict[str, Any]
    ) -> Dict[str, Dict[str, Any]]:
        """A second pass over the model's own term table: keep, correct or drop each row.
        A failed review keeps the rows as proposed."""
        if not proposed:
            return {}
        rows = "\n".join(
            f"{n}. {src} → {row['vi']}" for n, (src, row) in enumerate(proposed.items(), 1)
        )
        prompt = (
            "You are a senior terminologist reviewing a Vietnamese term table.\n\n"
            f"{domain_clause(profile)}\n"
            "TASK: For each row decide:\n"
            '- "ok": the Vietnamese is the established term specialists use and keeps the '
            "full meaning;\n"
            '- "fix": give the correct Vietnamese term in "vi";\n'
            '- "drop": the source is not a term (a heading, a sentence, a generic word);\n'
            '- "keep": there is no settled Vietnamese term; specialists write the source term.\n'
            "Check especially: negation and polarity (non-, un-, in-, не-, без-), what an "
            "acronym stands for, word-by-word calques where an established term exists, and "
            "product, software or company names (keep them as written).\n\n"
            f"ROWS:\n{rows}\n\n"
            'OUTPUT: JSON array only — [{"src": "", "verdict": "ok|fix|drop|keep", "vi": ""}]'
            "\n\nJSON:"
        )
        try:
            verdicts = llm.extract_json(await llm.chat_completion(prompt, max_tokens=4000))
        except Exception as exc:
            logger.warning("domain profile: term review unusable (%s)", exc)
            return proposed
        reviewed = dict(proposed)
        for v in verdicts if isinstance(verdicts, list) else []:
            src = str((v or {}).get("src") or "").strip() if isinstance(v, dict) else ""
            if src not in reviewed:
                continue
            verdict = str(v.get("verdict") or "").strip().lower()
            if verdict == "drop":
                del reviewed[src]
            elif verdict == "keep":
                reviewed[src] = {**reviewed[src], "vi": src, "keep": True}
            elif verdict == "fix" and str(v.get("vi") or "").strip():
                reviewed[src] = {**reviewed[src], "vi": str(v["vi"]).strip()}
        return reviewed

    # ── Database seams ───────────────────────────────────────────────

    def _load_inputs(self, document_id: str) -> Dict[str, Any]:
        from data.db_models import Document, TreeIndex
        from services.bibliographic_service import front_matter_excerpt
        from utils.tree_payload import get_tree_payload

        with get_db_manager().session() as db:
            doc = db.query(Document).filter(Document.id == document_id).first()
            if not doc:
                raise ValueError("Document not found")
            tree_row = (
                db.query(TreeIndex)
                .filter(TreeIndex.document_id == document_id)
                .order_by(TreeIndex.created_at.desc())
                .first()
            )
            outline = outline_titles(get_tree_payload(db, tree_row)) if tree_row else []
            inputs = {
                "title": doc.title or "",
                "source_language": doc.source_language or "",
                "outline": outline,
                "explicit_kind": doc.digest_doc_kind,
            }
        text = self._read_text(document_id) or ""
        inputs["excerpt"] = front_matter_excerpt(text, EXCERPT_CHARS)
        inputs["text"] = text[:TEXT_MAX_CHARS]
        return inputs

    def _save(self, document_id: str, profile: Dict[str, Any], termbase: Dict[str, Any]) -> None:
        from data.db_models import Document

        with get_db_manager().session() as db:
            row = db.query(Document).filter(Document.id == document_id).first()
            if row:
                row.domain_profile = profile
                row.termbase = merge_termbase(row.termbase, termbase)

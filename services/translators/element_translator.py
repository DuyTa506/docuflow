"""Translate document content block-by-block (layout elements)."""

from __future__ import annotations

from typing import Awaitable, Callable, List, Optional

from config.settings import settings
from core.pageindex.enrichment.translator import StructuredTranslator
from services.translators._parallel import ProgressCallback, run_parallel
from services.translators.caption_label import localize_caption_labels
from services.translators.figure_text import FIGURE_LABELS
from utils.markdown_docx import _IMAGE_LABELS as _CAPTIONED_LABELS
from utils.markdown_docx import _IMG_PLACEHOLDER_RE
from utils.translation_elements import (
    flatten_translated_elements,
    is_heading_label,
    should_skip_label,
)


class ElementTranslator:
    """Translate each layout element; preserve bbox, label, and reading order."""

    def __init__(self, translator: StructuredTranslator, *, figure_text=None):
        self.translator = translator
        # FigureTextTranslator (or None): translates the words drawn inside figures.
        self.figure_text = figure_text

    async def translate_payloads(
        self,
        payloads: List[dict],
        *,
        on_progress: ProgressCallback = None,
    ) -> dict:
        flat = await run_parallel(
            payloads,
            self._translate_one,
            parallelism=settings.translation_parallelism,
            on_progress=on_progress,
            progress_label="Phần tử",
        )
        if self.translator.target_lang == "vi":
            localize_caption_labels(flat)
        return {
            "translation_mode": "element_based",
            "translated_elements": flat,
            "translated_content": flatten_translated_elements(flat),
            "translated_file_path": None,
        }

    async def _translate_one(self, _idx: int, payload: dict) -> dict:
        label = payload.get("label") or "text"
        source_text = (payload.get("text_content") or "").strip()
        out = dict(payload)
        if self.figure_text is not None and label.lower() in FIGURE_LABELS:
            out = await self.figure_text.translate(out)

        if should_skip_label(label) or not source_text:
            # A figure's text is its caption: translated like BlockTranslator does.
            captioned = label.lower() in _CAPTIONED_LABELS
            if source_text and captioned and not _IMG_PLACEHOLDER_RE.match(source_text):
                out["text_content"] = await self.translator.translate_title(source_text)
            return out
        if is_heading_label(label):
            out["text_content"] = await self.translator.translate_title(source_text)
        else:
            out["text_content"] = await self.translator.translate_text(source_text)
        return out

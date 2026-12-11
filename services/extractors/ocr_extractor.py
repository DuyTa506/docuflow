"""
OCR Extractor Wrapper.

Wraps the existing process_page_api() output (ServicePageResult / layout_element dicts)
into the unified UnifiedElement format so it can be processed by the same downstream
pipeline as DOCX and PDF-text extractions.

Label map is defined here; the canonical copy is OCR_LABEL_TO_TYPE in core/constants.py.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

from core.constants import OCR_LABEL_TO_TYPE
from core.models import UnifiedElement

logger = logging.getLogger(__name__)

# Mild sampling to break a greedy repetition loop. Strong repetition_penalty
# is avoided: it corrupts DeepSeek's structured grounding markup.
DEGENERATE_RETRY_TEMPERATURE = 0.2
# vLLM context is 8192 and a page image takes ~1131 tokens; the retry gets
# most of the rest (dense tables legitimately need more than the default 4096).
RETRY_MAX_TOKENS = 6144


class DegenerateOcrError(RuntimeError):
    """OCR entered a repetition loop on this page — skippable, non-transient."""


def degenerate_ocr_placeholder(page_number: int) -> str:
    return f"[Trang {page_number}: OCR không đọc được — vòng lặp token]"


def is_degenerate_ocr_error_event(event: dict) -> bool:
    if event.get("code") == "degenerate":
        return True
    return "degenerate" in (event.get("message") or "").lower()


# ── Per-page quality flag (pages.ocr_quality) ───────────────────────

OCR_QUALITY_OK = "ok"
OCR_QUALITY_BLANK = "blank"
OCR_QUALITY_EMPTY_TEXT = "empty_text"
OCR_QUALITY_RECOVERED = "recovered"
OCR_QUALITY_DEGENERATE = "degenerate"
OCR_QUALITY_TEXT_LAYER = "text_layer"

# A blank page may still carry a running head or a folio: at most about one
# line of ink. Calibrated on the live set: header-only versos ≤0.45 % ink on
# ≤1.5 % of rows; the emptiest page whose text was dropped had 1.15 % / 4.4 %.
# A page holding a single short line (a lone part title) reads as blank too.
BLANK_MAX_INK = 0.005
BLANK_MAX_INKED_ROWS = 0.02
_BLANK_SAMPLE_PX = 512
_BLANK_MARGIN = 0.04  # scanner edges and shadows are not ink
_INK_BELOW_PAPER = 60  # grey levels darker than the paper (median) that count as ink
_ROW_INK = 0.01  # a row is inked when ≥1 % of its pixels are


def is_blank_page_image(image) -> Optional[bool]:
    """True when the page image is visually blank; None when it cannot be read.

    ``image`` is JPEG/PNG bytes or their base64 text. Ink is measured against
    the paper's own tone (the median), so a dark or textured cover is blank.
    """
    import base64
    import io

    import numpy as np
    from PIL import Image

    try:
        data = base64.b64decode(image) if isinstance(image, str) else image
        img = Image.open(io.BytesIO(data)).convert("L")
        img.thumbnail((_BLANK_SAMPLE_PX, _BLANK_SAMPLE_PX))
    except Exception as exc:
        logger.warning("Page image unreadable for the blank check: %s", exc)
        return None
    px = np.asarray(img, dtype=np.int16)
    h, w = px.shape
    dy, dx = int(h * _BLANK_MARGIN), int(w * _BLANK_MARGIN)
    px = px[dy : h - dy, dx : w - dx]
    ink = px < int(np.median(px)) - _INK_BELOW_PAPER
    inked_rows = float((ink.mean(axis=1) >= _ROW_INK).mean())
    return bool(ink.mean() < BLANK_MAX_INK and inked_rows < BLANK_MAX_INKED_ROWS)


def classify_page_quality(
    markdown: Optional[str],
    *,
    page_type: Optional[str],
    recovered: bool = False,
    image=None,
) -> Optional[str]:
    """The page's ``ocr_quality`` flag; None when it cannot be known.

    The image (bytes or base64) is only decoded for a page without text.
    """
    from core.constants import OCR_FAILED_PAGE_TYPE

    if page_type == OCR_FAILED_PAGE_TYPE:
        return OCR_QUALITY_DEGENERATE
    if (markdown or "").strip():
        if page_type == "text":
            return OCR_QUALITY_TEXT_LAYER
        return OCR_QUALITY_RECOVERED if recovered else OCR_QUALITY_OK
    if image is None:
        return None
    blank = is_blank_page_image(image)
    if blank is None:
        return None
    return OCR_QUALITY_BLANK if blank else OCR_QUALITY_EMPTY_TEXT


_LABEL_MAP: Dict[str, tuple] = OCR_LABEL_TO_TYPE


def ocr_elements_to_unified(
    layout_elements: List[Dict],
    page_number: int,
    source: str = "ocr",
) -> List[UnifiedElement]:
    """
    Convert a list of OCR layout-element dicts (from process_page_api)
    into UnifiedElement instances.

    Args:
        layout_elements: list of dicts with keys: label, text_content/text_full,
                         bbox_x1/y1/x2/y2 or x1/y1/x2/y2, page_number (optional).
        page_number: default page number if not present in individual elements.
        source: source tag, default "ocr".

    Returns:
        List of UnifiedElement in the same order as layout_elements.
    """
    elements: List[UnifiedElement] = []

    for order, elem in enumerate(layout_elements):
        label = elem.get("label", "text")
        elem_type, level = _LABEL_MAP.get(label.lower(), ("text", None))

        # Text content — prefer text_full, fall back to text_content, then text
        text = elem.get("text_full") or elem.get("text_content") or elem.get("text") or ""

        # Bounding box — support both bbox_x1 and x1 key styles
        x1 = elem.get("bbox_x1", elem.get("x1", 0))
        y1 = elem.get("bbox_y1", elem.get("y1", 0))
        x2 = elem.get("bbox_x2", elem.get("x2", 0))
        y2 = elem.get("bbox_y2", elem.get("y2", 0))
        bbox: Optional[Dict] = {"x1": x1, "y1": y1, "x2": x2, "y2": y2}

        pnum = elem.get("page_number", page_number)

        elements.append(
            UnifiedElement(
                element_type=elem_type,
                text=text.strip(),
                page_number=pnum,
                order=order,
                source=source,
                level=level,
                bbox=bbox,
                font_size=None,
                style_name=None,
            )
        )

    return elements


class OcrExtractor:
    """
    Thin wrapper that runs the existing DeepSeek vLLM OCR pipeline on a
    single page and returns the result as UnifiedElement instances.

    The raw ServicePageResult (containing image crops, annotated image, etc.)
    is stored as ``self.page_result`` after each call to extract_page() so
    callers can access it without changing the return type.

    Usage:
        extractor = OcrExtractor(client, pdf_path)
        elements = await extractor.extract_page(page_num)
        raw = extractor.page_result  # access raw ServicePageResult
    """

    def __init__(self, client, file_path: str):
        """
        Args:
            client: AsyncOpenAI client configured for the vLLM server.
            file_path: Path to the PDF or image file.
        """
        self.client = client
        self.file_path = file_path
        self.page_result = None  # set after each extract_page() call
        self.recovered = False  # last page needed the retry or band OCR

    async def extract_page(
        self,
        page_number: int,
        *,
        retry_degenerate: bool = True,
    ) -> List[UnifiedElement]:
        """
        Run OCR on a single page and return UnifiedElements.

        The raw ServicePageResult is stored in ``self.page_result`` for
        callers that need the annotated image or image crops.

        A repetition-loop / overflowing (degenerate) result escalates:
        retry with mild temperature and ``RETRY_MAX_TOKENS``, then OCR the
        page in bands (``tiled``), where a band that still loops keeps the text
        before its loop. Infra errors (vLLM down) stay ``RuntimeError`` so
        Temporal retries the job.

        Args:
            page_number: 1-based page number.
            retry_degenerate: If True, escalate a degenerate page as above.

        Returns:
            List of UnifiedElement instances (conforming to BaseExtractor ABC).
            ``self.recovered`` tells whether the retry or the bands produced it.
        """
        self.recovered = False
        try:
            return await self._extract_page_once(page_number)
        except DegenerateOcrError:
            if not retry_degenerate:
                raise
            logger.warning(
                "OCR degenerate on page %s — retrying once with temperature=%.2f",
                page_number,
                DEGENERATE_RETRY_TEMPERATURE,
            )
            try:
                elements = await self._extract_page_once(
                    page_number,
                    temperature=DEGENERATE_RETRY_TEMPERATURE,
                    max_tokens=RETRY_MAX_TOKENS,
                )
            except DegenerateOcrError:
                logger.warning("OCR degenerate on page %s again — OCR in bands", page_number)
                elements = await self._extract_page_once(
                    page_number,
                    temperature=DEGENERATE_RETRY_TEMPERATURE,
                    tiled=True,
                )
            self.recovered = True
            return elements

    async def _extract_page_once(
        self,
        page_number: int,
        **ocr_kwargs,
    ) -> List[UnifiedElement]:
        from serving.logic import process_page_api

        page_result = None
        async for event in process_page_api(
            client=self.client,
            pdf_path=self.file_path,
            page_num=page_number,
            stream_enabled=False,
            **ocr_kwargs,
        ):
            if event.get("type") == "error":
                msg = event.get("message") or f"OCR failed on page {page_number}"
                if is_degenerate_ocr_error_event(event):
                    raise DegenerateOcrError(msg)
                raise RuntimeError(msg)
            if event.get("type") == "result":
                page_result = event["result"]

        # Store raw result as attribute — accessible without changing return type
        self.page_result = page_result

        if page_result is None:
            raise RuntimeError(f"OCR produced no result for page {page_number}")

        return ocr_elements_to_unified(
            layout_elements=page_result.layout_elements or [],
            page_number=page_number,
            source="ocr",
        )

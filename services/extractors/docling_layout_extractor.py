"""
Layout-preserving PDF extraction via IBM Docling (full pipeline).

Uses DocumentConverter for reading order, table structure, and section
detection. Output is adapted to UnifiedElement for the existing storage
and export pipeline.
"""

from __future__ import annotations

import base64
import logging
import re
import threading
import unicodedata
from io import BytesIO
from typing import Dict, List, Optional, Tuple

from core.models import UnifiedElement

logger = logging.getLogger(__name__)

_HEADING_LABELS = frozenset({"section_header", "title", "field_heading"})
_FIGURE_LABELS = frozenset({"picture", "chart"})
_SKIP_LABELS = frozenset({"page_header", "page_footer", "document_index", "caption"})
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)")
# Docling drops the spaces of letter-spaced headings ("1.2 WHYDIGITALCONTROL");
# a run this long without a space is not a word in Latin or Cyrillic text.
_GLUED_RUN_RE = re.compile(r"[A-Za-zÀ-ɏЀ-ӿ]{14,}")
_LETTERS_RE = re.compile(r"[\W\d_]+")

# One DocumentConverter per option set, shared by every document in the
# process: Docling's StandardPdfPipeline is thread-safe per convert() call, and
# a converter per document reloaded the models for each one.
_shared_converters: dict = {}
_shared_converters_lock = threading.Lock()


def prov_bbox_to_top_left(bbox, page_height: float) -> dict:
    """Convert docling BOTTOMLEFT bbox (l, t, r, b) → top-left {x1,y1,x2,y2}."""
    return {
        "x1": float(bbox.l),
        "y1": float(page_height - bbox.t),
        "x2": float(bbox.r),
        "y2": float(page_height - bbox.b),
    }


def _item_label_str(item) -> str:
    label = getattr(item, "label", None)
    if label is None:
        return ""
    return label.value if hasattr(label, "value") else str(label)


def _item_self_ref(item) -> str:
    ref = getattr(item, "self_ref", None)
    return str(ref) if ref else ""


def _item_text(item, doc) -> str:
    text = getattr(item, "text", None)
    if text and str(text).strip():
        return str(text).strip()
    if hasattr(item, "export_to_markdown"):
        try:
            exported = item.export_to_markdown(doc)
            if exported and str(exported).strip():
                return str(exported).strip()
        except Exception:
            logger.debug("export_to_markdown failed for %s", type(item).__name__, exc_info=True)
    return ""


def _letters_before(text: str) -> List[int]:
    """count[i] = letters and digits in text[:i], compared NFKC-casefolded ("ﬁ" is "fi")."""
    counts = [0]
    for ch in text:
        folded = unicodedata.normalize("NFKC", ch).casefold()
        counts.append(counts[-1] + sum(c.isalnum() for c in folded))
    return counts


def split_across_pages(
    text: str, page_texts: List[str], weights: Optional[List[float]] = None
) -> List[str]:
    """Cut a paragraph that runs over page breaks into each page's own part.

    Each page's text layer (``page_texts``) says how many letters it holds; the cut
    falls at the end of the word where that count is reached, so hyphenation and
    line breaks in the layer do not matter. Pages without a text layer split by
    ``weights`` (their box heights)."""
    if len(page_texts) <= 1:
        return [text]
    counts = _letters_before(text)
    total = counts[-1]
    sizes = [_letters_before(t)[-1] for t in page_texts]
    if not all(sizes):
        w = weights if weights and sum(weights) > 0 else [1.0] * len(page_texts)
        sizes = [total * x / sum(w) for x in w]
    parts, start, target = [], 0, 0.0
    for size in sizes[:-1]:
        target += size
        cut = next((i for i in range(start, len(text) + 1) if counts[i] >= target), len(text))
        while cut < len(text) and not text[cut].isspace():
            cut += 1
        parts.append(text[start:cut].strip())
        start = cut
    parts.append(text[start:].strip())
    return parts


def respace_text(text: str, words: List[str]) -> str:
    """Use the PDF's own word boxes when they spell exactly the same letters."""
    if not words or not _GLUED_RUN_RE.search(text or ""):
        return text
    respaced = " ".join(w for w in words if w.strip())
    if _LETTERS_RE.sub("", respaced).casefold() != _LETTERS_RE.sub("", text).casefold():
        return text
    return respaced


def _formula_text(item, doc) -> str:
    for attr in ("latex", "text", "orig"):
        val = getattr(item, attr, None)
        if val is not None and str(val).strip():
            return str(val).strip()
    return _item_text(item, doc)


def _clean_figure_text(text: str) -> str:
    if not text:
        return ""
    text = _HTML_COMMENT_RE.sub("", text)
    text = _MD_IMAGE_RE.sub("", text)
    return "\n".join(ln.strip() for ln in text.splitlines() if ln.strip()).strip()


def _build_caption_map(doc) -> Dict[str, str]:
    """Map picture self_ref (e.g. #/pictures/1) → caption text."""
    captions: Dict[str, str] = {}
    for item, _level in doc.iterate_items():
        if _item_label_str(item) != "caption":
            continue
        parent = getattr(item, "parent", None)
        if parent is None:
            continue
        cref = getattr(parent, "cref", None) or str(parent)
        text = _item_text(item, doc)
        if cref and text:
            captions[cref] = text
    return captions


def _pil_to_jpeg_b64(pil) -> Tuple[str, int, int]:
    if pil.mode not in ("RGB", "L"):
        pil = pil.convert("RGB")
    buf = BytesIO()
    pil.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii"), pil.width, pil.height


def _extract_picture_image(item, doc) -> Tuple[Optional[str], Optional[int], Optional[int]]:
    get_image = getattr(item, "get_image", None)
    if not callable(get_image):
        return None, None, None
    try:
        pil = get_image(doc)
        if pil is None:
            return None, None, None
        return _pil_to_jpeg_b64(pil)
    except Exception:
        logger.debug("picture get_image failed", exc_info=True)
        return None, None, None


def _is_tiny_picture(width: Optional[int], height: Optional[int], min_px: int) -> bool:
    if width is None or height is None:
        return False
    return width < min_px and height < min_px


def _figure_display_text(caption: str, raw_text: str) -> str:
    if caption:
        return caption
    cleaned = _clean_figure_text(raw_text)
    if cleaned and not cleaned.startswith("!["):
        return cleaned
    return "(img_content)[figure]"


def _map_element_type(label: str, heading_level: Optional[int]) -> str:
    if label in _FIGURE_LABELS:
        return "figure"
    if label == "table":
        return "table"
    if label == "formula":
        return "equation"
    if label in _HEADING_LABELS or heading_level is not None:
        return "heading"
    return "text"


class DoclingLayoutExtractor:
    """Extract structured layout from text-layer PDFs using IBM Docling."""

    def __init__(self, file_path: str):
        self.file_path = file_path
        self._converter = None
        self._result = None
        self._document = None
        self._page_range: Optional[Tuple[int, int]] = None
        self._elements_by_page: Dict[int, List[UnifiedElement]] = {}
        self._fitz_doc = None

    def _build_converter(self):
        """Return the process-wide DocumentConverter for the current options —
        it caches its own pipeline, so reusing it keeps the models loaded."""
        if self._converter is not None:
            return self._converter

        from docling.document_converter import DocumentConverter

        from config.settings import settings

        key = (
            DocumentConverter,
            str(settings.docling_table_mode).lower(),
            settings.docling_do_ocr,
            settings.docling_table_structure,
            settings.docling_generate_picture_images,
            settings.docling_do_formula_enrichment,
            settings.docling_images_scale,
            str(settings.docling_device).lower(),
            max(1, int(settings.docling_num_threads)),
            settings.docling_artifacts_path,
        )
        with _shared_converters_lock:
            if key not in _shared_converters:
                _shared_converters[key] = self._new_converter()
            self._converter = _shared_converters[key]
        return self._converter

    @staticmethod
    def _new_converter():
        from docling.datamodel.accelerator_options import AcceleratorOptions
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import (
            PdfPipelineOptions,
            TableFormerMode,
            TableStructureOptions,
        )
        from docling.document_converter import DocumentConverter, PdfFormatOption

        from config.settings import settings

        table_mode = TableFormerMode(str(settings.docling_table_mode).lower())
        pipeline_opts = PdfPipelineOptions(
            do_ocr=settings.docling_do_ocr,
            do_table_structure=settings.docling_table_structure,
            table_structure_options=TableStructureOptions(mode=table_mode),
            generate_picture_images=settings.docling_generate_picture_images,
            do_formula_enrichment=settings.docling_do_formula_enrichment,
            images_scale=settings.docling_images_scale,
            accelerator_options=AcceleratorOptions(
                device=str(settings.docling_device).lower(),
                num_threads=max(1, int(settings.docling_num_threads)),
            ),
        )
        if settings.docling_artifacts_path:
            pipeline_opts.artifacts_path = settings.docling_artifacts_path

        return DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_opts),
            }
        )

    def convert(self, page_range: Optional[Tuple[int, int]] = None) -> None:
        """Convert the PDF — all of it, or one inclusive page range — and
        cache per-page elements for whatever was converted.

        A range REPLACES the cache rather than adding to it, so a caller
        walking a book range by range must read each range's pages back before
        asking for the next one. That is the trade that makes progress
        possible: one call over 761 pages is a single opaque hour with nothing
        to report and nothing persisted, and Docling gives no per-page hook.

        Page numbers stay absolute under `page_range` and per-page markdown is
        identical to a full-document conversion — both verified against the
        installed Docling before this was relied on.
        """
        if self._document is not None and page_range == self._page_range:
            return

        converter = self._build_converter()
        kwargs = {"page_range": page_range} if page_range else {}
        self._result = converter.convert(self.file_path, **kwargs)
        self._document = self._result.document
        self._page_range = page_range
        self._build_page_cache()

    def _ensure_converted(self) -> None:
        """Convert lazily for readers — but never re-convert the whole book
        just because the cache currently holds a range."""
        if self._document is None:
            self.convert()

    @property
    def total_pages(self) -> int:
        self._ensure_converted()
        return len(self._document.pages)

    def page_size(self, page_number: int) -> Tuple[float, float]:
        self._ensure_converted()
        page = self._document.pages.get(page_number)
        if page is None:
            return 595.0, 842.0
        return float(page.size.width), float(page.size.height)

    def extract_page(self, page_number: int) -> List[UnifiedElement]:
        self._ensure_converted()
        return list(self._elements_by_page.get(page_number, []))

    def page_markdown(self, page_number: int) -> str:
        self._ensure_converted()
        return self._document.export_to_markdown(page_no=page_number) or ""

    def _layer_text(self, page_no: int, bbox: dict) -> str:
        """The PDF text layer inside a top-left bbox (PDF points); "" when unreadable."""
        try:
            import fitz

            if self._fitz_doc is None:
                self._fitz_doc = fitz.open(self.file_path)
            page = self._fitz_doc[page_no - 1]
            clip = fitz.Rect(bbox["x1"] - 1, bbox["y1"] - 1, bbox["x2"] + 1, bbox["y2"] + 1)
            return page.get_text("text", clip=clip) or ""
        except Exception:
            logger.debug("PyMuPDF text read failed on page %s", page_no, exc_info=True)
            return ""

    def _respaced(self, text: str, page_no: int, bbox: dict) -> str:
        """Re-read a glued text region with PyMuPDF (top-left bbox, PDF points)."""
        if not _GLUED_RUN_RE.search(text or ""):
            return text
        try:
            import fitz

            if self._fitz_doc is None:
                self._fitz_doc = fitz.open(self.file_path)
            page = self._fitz_doc[page_no - 1]
            clip = fitz.Rect(bbox["x1"] - 1, bbox["y1"] - 1, bbox["x2"] + 1, bbox["y2"] + 1)
            words = [w[4] for w in page.get_text("words", clip=clip, sort=True)]
        except Exception:
            logger.debug("PyMuPDF re-read failed on page %s", page_no, exc_info=True)
            return text
        return respace_text(text, words)

    def _build_page_cache(self) -> None:
        from config.settings import settings

        doc = self._document
        pages: Dict[int, List[UnifiedElement]] = {}
        caption_map = _build_caption_map(doc)
        min_picture_px = settings.docling_min_picture_px

        for item, level in doc.iterate_items():
            prov_list = getattr(item, "prov", None) or []
            if not prov_list:
                continue

            label = _item_label_str(item)
            if label in _SKIP_LABELS:
                continue

            if label in _FIGURE_LABELS:
                self_ref = _item_self_ref(item)
                caption = caption_map.get(self_ref, "")
                raw_text = _item_text(item, doc)
                text = _figure_display_text(caption, raw_text)
                image_b64, img_w, img_h = _extract_picture_image(item, doc)
                if _is_tiny_picture(img_w, img_h, min_picture_px):
                    continue
                element_type = "figure"
                heading_level = None
            elif label == "formula":
                text = _formula_text(item, doc)
                if not text:
                    continue
                element_type = "equation"
                heading_level = None
                image_b64, img_w, img_h = None, None, None
                if not text.startswith("$"):
                    from utils.math_omml import wrap_as_equation_markdown

                    text = wrap_as_equation_markdown(text)
            else:
                text = _item_text(item, doc)
                if not text:
                    continue
                heading_level = None
                if label in _HEADING_LABELS:
                    heading_level = min(max(int(level), 1), 6)
                element_type = _map_element_type(label, heading_level)
                image_b64, img_w, img_h = None, None, None

            boxes = [
                prov_bbox_to_top_left(p.bbox, float(doc.pages[p.page_no].size.height))
                for p in prov_list
            ]
            texts = [text] * len(prov_list)
            if len(prov_list) > 1 and element_type not in ("figure", "equation"):
                texts = split_across_pages(
                    text,
                    [self._layer_text(p.page_no, b) for p, b in zip(prov_list, boxes)],
                    weights=[b["y2"] - b["y1"] for b in boxes],
                )
            for prov, bbox, part in zip(prov_list, boxes, texts):
                page_no = prov.page_no
                if not part:
                    continue
                pages.setdefault(page_no, []).append(
                    UnifiedElement(
                        element_type=element_type,
                        text=(
                            part
                            if element_type in ("figure", "equation")
                            else self._respaced(part, page_no, bbox)
                        ),
                        page_number=page_no,
                        order=len(pages[page_no]),
                        source="docling_layout",
                        level=heading_level if element_type == "heading" else None,
                        bbox=bbox,
                        image_bytes_b64=image_b64,
                        image_width=img_w,
                        image_height=img_h,
                    )
                )

        self._elements_by_page = pages

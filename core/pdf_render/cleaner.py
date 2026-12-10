"""Remove source glyphs (native PDF) or inpaint OCR rasters before redraw."""

from __future__ import annotations

import logging
from io import BytesIO
from typing import Iterable, Optional

from core.pdf_render.geometry import Rect, Region

logger = logging.getLogger(__name__)

_INPAINT_PAD_PX = 2
_INPAINT_PAD_HEIGHT_RATIO = 0.08
# A descender clears in a few points; 8% of a page-tall block would reach the page edges
# and leave inpainting no paper to fill from.
_INPAINT_PAD_MAX_PT = 4.0
_RESERVED_COVER = 0.45


def _span_in_reserved(span: Rect, reserved: list[Rect]) -> bool:
    return any(span.intersection_over_self(r) >= _RESERVED_COVER for r in reserved)


def redact_native_text(page, translatable: Iterable[Rect], reserved: Iterable[Rect]) -> int:
    """Delete source glyphs whose boxes hit translatable regions.

    Images and vector graphics are preserved (``PDF_REDACT_IMAGE_NONE`` /
    ``PDF_REDACT_LINE_ART_NONE``). No white fill is painted — the original
    page background stays intact.
    """
    import fitz

    reserved_list = list(reserved)
    targets = list(translatable)
    if not targets:
        return 0
    count = 0
    try:
        blocks = page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT)["blocks"]
    except Exception:
        blocks = page.get_text("dict").get("blocks", [])
    for block in blocks:
        if block.get("type") != 0:
            continue
        for line in block.get("lines") or []:
            for span in line.get("spans") or []:
                bbox = span.get("bbox")
                if not bbox:
                    continue
                span_rect = Rect(*bbox)
                if _span_in_reserved(span_rect, reserved_list):
                    continue
                if any(span_rect.intersects(t) for t in targets):
                    # PyMuPDF accepts objects with x0/y0/x1/y1 as annot
                    # geometry but apply_redactions only honors fitz.Rect.
                    page.add_redact_annot(span_rect.to_fitz())
                    count += 1
    if count:
        kwargs = {}
        if hasattr(fitz, "PDF_REDACT_IMAGE_NONE"):
            kwargs["images"] = fitz.PDF_REDACT_IMAGE_NONE
        if hasattr(fitz, "PDF_REDACT_LINE_ART_NONE"):
            kwargs["graphics"] = fitz.PDF_REDACT_LINE_ART_NONE
        if hasattr(fitz, "PDF_REDACT_TEXT_REMOVE"):
            kwargs["text"] = fitz.PDF_REDACT_TEXT_REMOVE
        page.apply_redactions(**kwargs)
    return count


def _pad_px_for_rect(rect: Rect, *, sy: float) -> int:
    """Pad scales with region height so descenders outside the OCR bbox clear."""
    height_px = abs(rect.y1 - rect.y0) * sy
    pad = min(_INPAINT_PAD_HEIGHT_RATIO * height_px, _INPAINT_PAD_MAX_PT * sy)
    return max(_INPAINT_PAD_PX, int(pad))


# A pixel this far (any channel) from its box's surrounding colour is a glyph stroke.
_GLYPH_DELTA = 40
_BUSY_BOX = 0.6


def _ring_colour(arr, x0: int, y0: int, x1: int, y1: int):
    """The median colour just outside a pixel box: the paper or photo behind its text."""
    import numpy as np

    h, w = arr.shape[:2]
    ox0, oy0, ox1, oy1 = max(0, x0 - 2), max(0, y0 - 2), min(w, x1 + 2), min(h, y1 + 2)
    ring = np.concatenate(
        [arr[oy0, ox0:ox1], arr[oy1 - 1, ox0:ox1], arr[oy0:oy1, ox0], arr[oy0:oy1, ox1 - 1]]
    )
    return np.median(ring, axis=0)


def _glyph_mask(arr, x0: int, y0: int, x1: int, y1: int):
    """Glyph strokes inside a pixel box, as 0/1: the box minus its background, so
    only the lettering is inpainted and a photo or gradient behind it survives.

    The background is the local median (it follows a gradient or a photo); where it
    matches the colour around the box (plain paper), or is itself a mass of ink, the
    ring colour is used too, so dense lettering the median absorbs is still caught."""
    import cv2
    import numpy as np

    region = np.ascontiguousarray(arr[y0:y1, x0:x1])
    sub = region.astype(int)
    k = max(3, min(31, (min(region.shape[:2]) // 2) * 2 - 1))
    local = cv2.medianBlur(region, k).astype(int)
    ring = _ring_colour(arr, x0, y0, x1, y1)
    off_local = np.abs(sub - local).max(axis=2) > _GLYPH_DELTA
    shift = np.abs(local - ring).max(axis=2)
    # The ring decides where the median is the paper itself or is a mass of ink (a
    # bold block); only a gentle shift (a gradient, a photo) leaves it to the median.
    ring_rules = (shift < _GLYPH_DELTA / 2) | (shift > 2 * _GLYPH_DELTA)
    off_ring = np.abs(sub - ring).max(axis=2) > _GLYPH_DELTA
    return (off_local | (ring_rules & off_ring)).astype(np.uint8)


def probe_text_style(
    image_bytes: bytes, rects: list[Rect], *, page_w: float, page_h: float
) -> list[Optional[tuple[tuple[float, float, float], float]]]:
    """Per box: the source lettering's colour (0-1 RGB) and size in points, read from
    the page raster (median glyph colour; median ink-row run as the line's height).
    None where the box holds no readable lettering."""
    try:
        import numpy as np
        from PIL import Image

        arr = np.asarray(Image.open(BytesIO(image_bytes)).convert("RGB"))
    except Exception:
        return [None] * len(rects)
    h, w = arr.shape[:2]
    sx, sy = w / max(page_w, 1.0), h / max(page_h, 1.0)
    out: list = []
    for rect in rects:
        x0, y0 = max(0, int(rect.x0 * sx)), max(0, int(rect.y0 * sy))
        x1, y1 = min(w, int(rect.x1 * sx)), min(h, int(rect.y1 * sy))
        if x1 - x0 < 4 or y1 - y0 < 4:
            out.append(None)
            continue
        glyphs = _glyph_mask(arr, x0, y0, x1, y1).astype(bool)
        if glyphs.mean() < 0.005 or glyphs.mean() > _BUSY_BOX:
            out.append(None)
            continue
        colour = np.median(arr[y0:y1, x0:x1][glyphs], axis=0) / 255.0
        if colour.max() < 0.35:  # anti-aliased black reads as dark grey
            colour = np.zeros(3)
        rows = glyphs.mean(axis=1) > 0.01
        runs, n = [], 0
        for on in list(rows) + [False]:
            if on:
                n += 1
            elif n:
                runs.append(n)
                n = 0
        size = float(np.median(runs)) / sy / 0.85 if runs else None
        out.append((tuple(float(c) for c in colour), size))
    return out


def inpaint_scan_image(
    image_bytes: bytes,
    translatable: list[Rect],
    reserved: list[Rect],
    *,
    page_w: float,
    page_h: float,
) -> Optional[bytes]:
    """Inpaint glyph regions on a scanned page raster. Best-effort."""
    if not image_bytes or not translatable:
        return None
    try:
        import cv2
        import numpy as np
        from PIL import Image
    except Exception:
        logger.debug("scan inpaint skipped: opencv/PIL unavailable", exc_info=True)
        return None

    try:
        img = Image.open(BytesIO(image_bytes)).convert("RGB")
    except Exception:
        return None
    arr = np.array(img)
    h, w = arr.shape[:2]
    sx = w / max(page_w, 1.0)
    sy = h / max(page_h, 1.0)
    mask = np.zeros((h, w), dtype=np.uint8)

    def _px(rect: Rect) -> tuple[int, int, int, int]:
        pad = _pad_px_for_rect(rect, sy=sy)
        # Clamp after padding: a negative start would make numpy slice from the end.
        x0 = max(0, int(rect.x0 * sx) - pad)
        y0 = max(0, int(rect.y0 * sy) - pad)
        x1 = min(w, int(rect.x1 * sx) + pad)
        y1 = min(h, int(rect.y1 * sy) + pad)
        return x0, y0, x1, y1

    for rect in translatable:
        x0, y0, x1, y1 = _px(rect)
        if x1 > x0 and y1 > y0:
            glyphs = _glyph_mask(arr, x0, y0, x1, y1)
            # A box mostly "ink" is lettering on a busy photo: erase all of it.
            mask[y0:y1, x0:x1] |= 255 if glyphs.mean() > _BUSY_BOX else glyphs * np.uint8(255)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=2)
    for rect in reserved:
        x0, y0, x1, y1 = _px(rect)
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = 0

    if int(mask.sum()) == 0:
        return image_bytes
    try:
        inpainted = cv2.inpaint(arr, mask, 3, cv2.INPAINT_TELEA)
    except Exception:
        logger.debug("cv2.inpaint failed", exc_info=True)
        return None
    from utils.image_utils import encode_scan_jpeg

    return encode_scan_jpeg(Image.fromarray(inpainted), quality=90)


def translatable_and_reserved(
    regions: list[Region],
    *,
    include_tables: bool = False,
) -> tuple[list[Rect], list[Rect]]:
    """Split regions into inpaint/redact targets vs protected ink.

    When ``include_tables`` is True (translation layout on scans), table
    interiors are inpainted so cell text can be redrawn without the source
    glyphs showing through. Figures and equations stay reserved.
    """
    trans: list[Rect] = []
    reserved: list[Rect] = []
    for r in regions:
        if r.role in {"figure", "equation"}:
            # Short of a source caption the figure's box runs into (regions.add_source_captions).
            reserved.append(r.extra.get("reserved_bbox") or r.bbox)
            continue
        if r.role == "table":
            if include_tables:
                trans.append(r.bbox)
            else:
                reserved.append(r.bbox)
            continue
        if r.role == "vertical" or r.passthrough:
            continue
        trans.append(r.bbox)
    return trans, reserved

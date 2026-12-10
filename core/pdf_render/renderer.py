"""Hybrid PDF renderer: native-clean + collision-free text, OCR facsimile layer."""

from __future__ import annotations

import logging
import re
import tempfile
from dataclasses import dataclass
from typing import Any, Iterable, Literal, Optional

from core.constants import SCAN_LIKE_PAGE_TYPES
from core.pdf_render.cleaner import (
    inpaint_scan_image,
    probe_text_style,
    redact_native_text,
    translatable_and_reserved,
)
from core.pdf_render.fonts import fitz_font, resolve_render_font_path
from core.pdf_render.formula_rows import split_formula_rows
from core.pdf_render.geometry import (
    RENDERER_VERSION,
    PageMeta,
    PageScene,
    Rect,
    Region,
)
from core.pdf_render.quality import (
    PdfRenderQuality,
    QualityIssue,
    aggregate_quality,
    evaluate_page_layout,
)
from core.pdf_render.regions import (
    FIGURE_LABELS,
    add_source_captions,
    build_page_scene,
    page_meta_from_row,
)
from core.pdf_render.text_layout import (
    MIN_FONT_PT,
    TABLE_MIN_FONT_PT,
    FittedText,
    expand_rect_in_column,
    fit_textbox,
    wrap_words,
)
from utils.image_utils import encode_scan_jpeg
from utils.math_omml import inline_math_to_plain

logger = logging.getLogger(__name__)

PdfMode = Literal["auto", "layout", "facsimile", "clean", "reflow"]
TextKind = Literal["ocr", "translation"]


@dataclass
class RenderResult:
    pdf_bytes: bytes
    quality: PdfRenderQuality
    pdf_mode: str
    renderer_version: str = RENDERER_VERSION
    continuation_pages: int = 0


def _load_image_bytes(region: Region) -> Optional[bytes]:
    if region.crop_image_key:
        try:
            from services.object_storage import get_object_storage

            return get_object_storage().get_bytes(region.crop_image_key)
        except Exception:
            pass
    if region.crop_image_base64:
        import base64

        try:
            return base64.b64decode(region.crop_image_base64)
        except Exception:
            return None
    return None


def _load_page_image(meta: PageMeta) -> Optional[bytes]:
    if meta.image_bytes:
        return meta.image_bytes
    if not meta.image_key:
        return None
    try:
        from services.object_storage import get_object_storage

        return get_object_storage().get_bytes(meta.image_key)
    except Exception:
        logger.debug("page image load failed for page %s", meta.page_number, exc_info=True)
        return None


def _as_jpeg(data: bytes) -> bytes:
    """Re-encode a crop the extractor handed over as PNG.

    Part of the extraction path base64s figure crops as RGB PNG; embedding
    those verbatim cost 23 MB of one 61 MB translation export. A crop PNG
    already stores more cheaply — a blank margin, a line drawing — is kept.
    """
    if data[:2] == b"\xff\xd8":
        return data
    try:
        from io import BytesIO

        from PIL import Image

        with Image.open(BytesIO(data)) as img:
            if img.mode in {"RGBA", "LA", "P"}:
                return data  # transparency would turn black
            encoded = encode_scan_jpeg(img.copy(), quality=85)
    except Exception:
        logger.debug("crop re-encode failed", exc_info=True)
        return data
    return encoded if len(encoded) < len(data) else data


def _insert_image(page, rect: Rect, data: bytes) -> None:
    try:
        page.insert_image(rect.to_fitz(), stream=_as_jpeg(data), keep_proportion=True)
    except Exception:
        logger.debug("insert_image failed", exc_info=True)


def _draw_table(page, rect: Rect, text: str, fontfile: Optional[str]) -> Optional[FittedText]:
    """Redraw a table with metric-fitted cell text. Never pastes a source crop.

    Returns an aggregate ``FittedText`` for quality (overflow / font floor).
    Cell overflow is reported but not promoted to continuation pages.
    """
    import fitz

    from core.pdf_render.fonts import fitz_font
    from utils.table_grid import build_table_grid, compact_empty_columns, table_text_to_cell_rows

    rows = table_text_to_cell_rows(text)
    if not rows:
        return None
    n_rows, n_cols, placements = build_table_grid(rows)
    n_cols, placements = compact_empty_columns(n_cols, placements)
    if n_rows == 0 or n_cols == 0 or not placements:
        return None

    font = fitz.Font(fontfile=fontfile) if fontfile else fitz_font("en")
    col_w = rect.width / n_cols
    row_h = rect.height / max(n_rows, 1)
    min_pt = TABLE_MIN_FONT_PT
    max_pt = 8.0
    overflows: list[str] = []
    smallest = max_pt

    for r0, c0, r1, c1, cell_text, header in placements:
        cell = Rect(
            rect.x0 + c0 * col_w,
            rect.y0 + r0 * row_h,
            rect.x0 + (c1 + 1) * col_w,
            rect.y0 + (r1 + 1) * row_h,
        )
        page.draw_rect(cell.to_fitz(), color=(0.6, 0.6, 0.6), width=0.4)
        inner = Rect(cell.x0 + 2, cell.y0 + 2, cell.x1 - 2, cell.y1 - 2)
        if inner.width < 2 or inner.height < 2:
            continue
        body = inline_math_to_plain((cell_text or "").strip())
        if not body:
            continue
        fitted = fit_textbox(
            body,
            inner,
            font,
            min_pt=min_pt,
            max_pt=max_pt,
            bold=bool(header),
        )
        smallest = min(smallest, fitted.fontsize)
        if fitted.overflow:
            overflows.append(fitted.overflow)
        _write_fitted_lines(page, inner, fitted, fontfile, font, visible=True, align=0)

    return FittedText(
        fontsize=smallest if placements else min_pt,
        lines=[],
        overflow=" ".join(overflows).strip(),
        line_height=0.0,
        used_height=rect.height,
        missing_glyphs=0,
    )


def _font_kwargs(
    fontfile: Optional[str], *, fontsize: float, visible: bool, color=(0, 0, 0)
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "fontsize": fontsize,
        "color": color,
        "overlay": True,
    }
    if not visible:
        kwargs["render_mode"] = 3
    if fontfile:
        kwargs["fontfile"] = fontfile
        kwargs["fontname"] = "noto"
    else:
        kwargs["fontname"] = "helv"
    return kwargs


def _write_fitted_lines(
    page,
    rect: Rect,
    fitted: FittedText,
    fontfile: Optional[str],
    font,
    *,
    visible: bool = True,
    align: int = 0,
    color=(0, 0, 0),
) -> None:
    """Paint pre-wrapped lines with insert_text.

    insert_textbox re-wraps and, on overflow, can write nothing — so the
    fitter's line breaks are the source of truth.
    """
    if not fitted.lines or rect.width < 2 or rect.height < 2:
        return
    kwargs = _font_kwargs(fontfile, fontsize=fitted.fontsize, visible=visible, color=color)
    y = rect.y0 + fitted.fontsize * 0.92
    max_y = rect.y1 - 0.4
    lh = fitted.line_height or fitted.fontsize * 1.28
    for line in fitted.lines:
        if y > max_y:
            break
        x = rect.x0
        if align == 1 and line and font is not None:
            width = font.text_length(line, fontsize=fitted.fontsize)
            x = rect.x0 + max(0.0, (rect.width - width) / 2.0)
        page.insert_text((x, y), line, **kwargs)
        y += lh


def _write_visible(
    page,
    rect: Rect,
    text: str,
    fontfile: Optional[str],
    *,
    fontsize: float,
    bold: bool = False,
    align: int = 0,
) -> None:
    del bold
    if not (text or "").strip() or rect.width < 2 or rect.height < 2:
        return
    import fitz

    from core.pdf_render.fonts import fitz_font

    font = fitz.Font(fontfile=fontfile) if fontfile else fitz_font("en")
    fitted = FittedText(
        fontsize=fontsize,
        lines=text.splitlines() or [text],
        line_height=fontsize * 1.28,
        used_height=rect.height,
    )
    _write_fitted_lines(page, rect, fitted, fontfile, font, visible=True, align=align)


def _save_pdf_bytes(doc) -> bytes:
    """Serialize with object dedup, but never hand back an unreadable file.

    garbage=4 (not 3) deduplicates: page-by-page copying embeds the same font
    programs again per page — 8.6 MB for a 1.6 MB source. On some sources
    MuPDF 1.27's dedup leaves references to objects it dropped ("source
    object number out of range" on the next read), so the result is read back
    and, if broken, saved again with plain garbage collection.
    """
    import fitz

    data = doc.tobytes(deflate=True, garbage=4, use_objstms=1)
    try:
        fitz.open().insert_pdf(fitz.open(stream=data, filetype="pdf"))
        return data
    except RuntimeError as exc:
        logger.warning("Deduplicated PDF save is unreadable (%s); saving without dedup", exc)
    return doc.tobytes(deflate=True, garbage=3, use_objstms=1)


def _copy_page(src_doc, page_index: int, dest_doc):
    dest_doc.insert_pdf(src_doc, from_page=page_index, to_page=page_index)


def _render_source_page_jpeg(src_page) -> bytes:
    """Rasterise one source page at the configured export DPI/quality."""
    import fitz

    from config.settings import settings

    zoom = max(settings.layout_pdf_export_dpi, 72) / 72.0
    pix = src_page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    return pix.tobytes("jpeg", jpg_quality=settings.layout_pdf_export_jpeg_quality)


# A searchable scan draws its glyphs as one page-sized image over (or under) an OCR
# text layer. Redacting that layer leaves every visible glyph in place, so such a page
# is cleaned like a scan.
_RASTER_PAGE_COVER = 0.9


def _is_raster_page(src_page) -> bool:
    import fitz

    page_area = abs(src_page.rect) or 1.0
    try:
        infos = src_page.get_image_info()
    except Exception:
        logger.debug("image info unavailable on page %s", src_page.number, exc_info=True)
        return False
    return any(
        abs(fitz.Rect(info["bbox"]) & src_page.rect) / page_area >= _RASTER_PAGE_COVER
        for info in infos
    )


def _scene_for_page(
    page_number: int,
    elements_by_page: dict[int, list],
    meta: PageMeta,
    source_hint: Optional[str],
) -> PageScene:
    return build_page_scene(elements_by_page.get(page_number, []), meta, source_hint=source_hint)


def _group_elements(elements: Iterable[Any]) -> dict[int, list]:
    by_page: dict[int, list] = {}
    for elem in elements:
        if isinstance(elem, dict):
            pn = int(elem.get("page_number") or 1)
            by_page.setdefault(pn, []).append(elem)
            continue
        pn = getattr(elem, "page_number", None)
        if pn is None and getattr(elem, "page", None) is not None:
            pn = getattr(elem.page, "page_number", 1)
        by_page.setdefault(int(pn or 1), []).append(elem)
    return by_page


def _neighbors_for(region: Region, scene: PageScene) -> list[Rect]:
    out = []
    for other in scene.regions:
        if other.id == region.id:
            continue
        if other.column_index != region.column_index and not other.full_width:
            if region.bbox.x_overlap_ratio(other.bbox) < 0.5:
                continue
        out.append(other.bbox)
    return out


def _draw_passthrough(
    page,
    region: Region,
    fontfile: Optional[str],
    *,
    allow_table_crop: bool = True,
    allow_figure_crop: bool = True,
) -> Optional[FittedText]:
    """Draw non-body regions. Returns table fit aggregate when a table is redrawn."""
    img = _load_image_bytes(region)
    if region.role in {"figure"} or region.label in FIGURE_LABELS:
        # A copied page already holds the figure, unless its words were translated.
        if img and (allow_figure_crop or region.extra.get("translated_crop")):
            _insert_image(page, region.bbox, img)
        return None
    if region.role == "table" or "<table" in (region.text or "").lower():
        # Translation layout: never paste the source table crop (glyphs stay
        # in the pixels). OCR facsimile skips this path (visible=False).
        if allow_table_crop and img:
            _insert_image(page, region.bbox, img)
            return None
        return _draw_table(page, region.bbox, region.text, fontfile)
    if region.role == "equation" and img and allow_figure_crop:
        _insert_image(page, region.bbox, img)
    return None


# Growing a box into blank paper keeps the text at a reading size: try it before
# shrinking below this.
READABLE_PT = 9.5
# How far a box may grow into blank paper, × its own height.
GROW_RATIO = 4.0
# Leading tried before the font goes down further: "compress into the old block".
TIGHT_LEADING = 1.1
_INK_DPI = 36


def _ink_map(page):
    """Dark pixels of the page as it stands (background, artwork, figures), before
    the translated text is drawn: blank paper is where a box may grow."""
    try:
        import numpy as np

        pix = page.get_pixmap(dpi=_INK_DPI, colorspace="gray", annots=False)
        gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)
        return gray[:, : pix.width] < 200, pix.width / max(page.rect.width, 1.0)
    except Exception:
        logger.debug("ink map failed", exc_info=True)
        return None, 1.0


def _artwork_below(ink, scale: float, rect: Rect, page_h: float) -> Optional[Rect]:
    """The first inked row under ``rect`` across its width, as a neighbour to stop at."""
    if ink is None:
        return None
    x0, x1 = max(0, int(rect.x0 * scale)), min(ink.shape[1], int(rect.x1 * scale) + 1)
    y = int(rect.y1 * scale) + 1
    while y < ink.shape[0]:
        if ink[y, x0:x1].sum() > 1:
            return Rect(rect.x0, y / scale, rect.x1, y / scale + 1.0)
        y += 1
    return None


def _fit_region(text, region, scene, font, ink, scale, *, min_pt, max_pt):
    """Fit a translated block: into its own box if it reads well there; else grow it
    down into blank paper (never past artwork or the next block); else tighten the
    leading; only then shrink to ``min_pt``. Returns (rect, fitted)."""
    rect = region.bbox
    fitted = fit_textbox(text, rect, font, min_pt=min_pt, max_pt=max_pt)
    if not fitted.overflow and fitted.fontsize >= min(READABLE_PT, max_pt) - 0.05:
        return rect, fitted
    comfortable = min(max_pt, 10.0)
    lines = wrap_words(text, font, comfortable, max(rect.width - 2.0, 1.0))
    neighbors = _neighbors_for(region, scene)
    art = _artwork_below(ink, scale, rect, scene.meta.height)
    if art is not None:
        neighbors.append(art)
    grown = expand_rect_in_column(
        rect,
        needed_height=len(lines) * comfortable * 1.28 + 2.0,
        page_h=scene.meta.height,
        neighbors=neighbors,
        max_ratio=GROW_RATIO,
    )
    if grown.height > rect.height + 0.5:
        bigger = fit_textbox(text, grown, font, min_pt=min_pt, max_pt=max_pt)
        if len(bigger.overflow) < len(fitted.overflow) or (
            not bigger.overflow and bigger.fontsize > fitted.fontsize
        ):
            rect, fitted = grown, bigger
    if fitted.overflow or fitted.fontsize < READABLE_PT - 1.0:
        tight = fit_textbox(
            text, rect, font, min_pt=min_pt, max_pt=max_pt, line_height_ratio=TIGHT_LEADING
        )
        if len(tight.overflow) < len(fitted.overflow) or (
            not tight.overflow and tight.fontsize > fitted.fontsize + 0.25
        ):
            fitted = tight
    return rect, fitted


_MD_EMPHASIS_RE = re.compile(r"(\*\*|__)(.+?)\1", re.S)
_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.M)
# The largest a translated block may be drawn, whatever its source size.
MAX_SOURCE_PT = 48.0


def _plain(text: str) -> str:
    """Markdown emphasis and heading markers are not printed ("**SỰ THAY ĐỔI**")."""
    return _MD_HEADING_RE.sub("", _MD_EMPHASIS_RE.sub(r"\2", text))


def _text_regions(scene: PageScene) -> list[Region]:
    return [
        r
        for r in scene.regions
        if not r.passthrough and r.role not in {"figure", "table", "equation", "vertical"}
    ]


def _annotate_raster_styles(scene: PageScene, image_bytes: Optional[bytes]) -> None:
    """Record each block's source colour and size (from the page raster, before its
    lettering is erased) so the translation is drawn alike: white 36 pt on a cover."""
    regions = _text_regions(scene)
    if not image_bytes or not regions:
        return
    styles = probe_text_style(
        image_bytes,
        [r.bbox for r in regions],
        page_w=scene.meta.width,
        page_h=scene.meta.height,
    )
    for region, style in zip(regions, styles):
        if style:
            region.extra["ink"], region.extra["source_pt"] = style


def _annotate_native_styles(scene: PageScene, src_page) -> None:
    """The same from the source page's text layer: span colours and sizes."""
    import fitz

    for region in _text_regions(scene):
        b = region.bbox
        try:
            spans = [
                s
                for blk in src_page.get_text("dict", clip=fitz.Rect(b.x0, b.y0, b.x1, b.y1))[
                    "blocks"
                ]
                for line in blk.get("lines", [])
                for s in line["spans"]
                if s["text"].strip()
            ]
        except Exception:
            continue
        if not spans:
            continue
        weight = {}
        for sp in spans:
            weight[sp["color"]] = weight.get(sp["color"], 0) + len(sp["text"])
        colour = max(weight, key=weight.get)
        sizes = sorted(sp["size"] for sp in spans for _ in range(len(sp["text"].strip())))
        region.extra["ink"] = tuple(((colour >> k) & 255) / 255.0 for k in (16, 8, 0))
        region.extra["source_pt"] = float(sizes[len(sizes) // 2])


def _layout_page_text(
    page,
    scene: PageScene,
    font,
    fontfile: Optional[str],
    *,
    visible: bool,
    lang: str,
    allow_table_crop: bool = True,
    allow_figure_crop: bool = True,
) -> tuple[list[tuple[Region, Rect, FittedText]], list[str], int]:
    import fitz

    drawn: list[tuple[Region, Rect, FittedText]] = []
    leftovers: list[str] = []
    font_floor = 0
    ink, ink_scale = _ink_map(page) if visible else (None, 1.0)
    skip_roles = {"figure", "table", "equation", "vertical"}
    # The labels of a formula list share one size: the largest all of them fit.
    row_pt = min(
        (
            fit_textbox(inline_math_to_plain(r.text.strip()), r.bbox, font, max_pt=12.0).fontsize
            for r in scene.regions
            if r.extra.get("row") and not r.passthrough and (r.text or "").strip()
        ),
        default=None,
    )
    for region in scene.regions:
        if region.role in skip_roles or region.passthrough:
            if visible:
                fitted = _draw_passthrough(
                    page,
                    region,
                    fontfile,
                    allow_table_crop=allow_table_crop,
                    allow_figure_crop=allow_figure_crop,
                )
                if fitted is not None:
                    drawn.append((region, region.bbox, fitted))
                    if fitted.fontsize <= TABLE_MIN_FONT_PT + 0.05:
                        font_floor += 1
                    # Table cell overflow stays a quality issue — do not
                    # spill into continuation pages.
            continue
        # A text box cannot typeset math: print $T_{s}$ as readable Unicode.
        text = _plain(inline_math_to_plain((region.text or "").strip()))
        if not text:
            continue
        if region.role == "vertical":
            continue
        max_pt = 14.0 if region.role == "heading" and region.label == "title" else 12.0
        source_pt = region.extra.get("source_pt")
        if source_pt:  # as large as the source lettering, never above it
            max_pt = max(MIN_FONT_PT + 1.0, min(source_pt * 1.05, MAX_SOURCE_PT))
        if row_pt and region.extra.get("row"):
            max_pt = row_pt
        min_pt = MIN_FONT_PT
        draw_rect, fitted = _fit_region(
            text, region, scene, font, ink, ink_scale, min_pt=min_pt, max_pt=max_pt
        )
        if fitted.fontsize <= min_pt + 0.05:
            font_floor += 1
        if fitted.overflow:
            leftovers.append(fitted.overflow)
        if visible:
            align = 1 if region.role == "heading" and region.label == "title" else 0
            _write_fitted_lines(
                page,
                draw_rect,
                fitted,
                fontfile,
                font,
                visible=True,
                align=align,
                color=region.extra.get("ink") or (0, 0, 0),
            )
        else:
            _write_fitted_lines(page, draw_rect, fitted, fontfile, font, visible=False, align=0)
        drawn.append((region, draw_rect, fitted))
    return drawn, leftovers, font_floor


# The text no box could hold is printed in a strip added under the page: the page
# count stays 1:1 with the source and nothing is hidden.
LEFTOVER_PT = 8.0
_LEFTOVER_TITLE = "Phần chữ dịch không vừa khung trên trang này (đọc tiếp):"


def _print_leftovers(page, leftovers: list[str], font, fontfile: Optional[str]) -> None:
    """Grow the page at the bottom and print each overflowing block's remaining text.

    A hidden PDF note used to hold it (33k characters of one book nobody saw);
    continuation pages before that shifted every later page number."""
    if not leftovers:
        return
    import fitz

    margin = 36.0
    width = max(page.rect.width - 2 * margin, 40.0)
    lh = LEFTOVER_PT * 1.28
    lines: list[str] = []
    for text in leftovers:
        lines.extend(wrap_words(f"(tiếp) {text}", font, LEFTOVER_PT, width) if font else [text])
    extra = (len(lines) + 2) * lh + 18.0
    if page.rotation or font is None:
        note = page.add_text_annot(
            fitz.Point(max(page.rect.width - 24, 0), 24), "\n\n".join(leftovers)
        )
        note.set_info(title="Phần chữ không vừa khung")
        note.update()
        return
    top = page.rect.height
    box = page.mediabox
    page.set_mediabox(fitz.Rect(box.x0, box.y0 - extra, box.x1, box.y1))
    page.draw_line(
        fitz.Point(margin, top + 6),
        fitz.Point(page.rect.width - margin, top + 6),
        color=(0.6, 0.6, 0.6),
        width=0.5,
    )
    kwargs = _font_kwargs(fontfile, fontsize=LEFTOVER_PT, visible=True)
    y = top + 6 + lh + 2
    page.insert_text((margin, y), _LEFTOVER_TITLE, **{**kwargs, "color": (0.35, 0.35, 0.35)})
    for line in lines:
        y += lh
        page.insert_text((margin, y), line, **kwargs)


def _text_lines(src_page) -> list[tuple]:
    """The source page's text lines as ``(x0, y0, x1, y1, text)``."""
    return [
        (*line["bbox"], "".join(span["text"] for span in line["spans"]))
        for block in src_page.get_text("dict").get("blocks", [])
        for line in block.get("lines") or []
    ]


def _open_original(original_pdf_bytes: Optional[bytes], original_pdf_path: Optional[str]):
    import fitz

    if original_pdf_bytes:
        return fitz.open(stream=original_pdf_bytes, filetype="pdf")
    if original_pdf_path:
        return fitz.open(original_pdf_path)
    return None


def _render_page_fragment(
    meta: PageMeta,
    *,
    by_page: dict[int, list],
    original_pdf_bytes: Optional[bytes],
    original_pdf_path: Optional[str],
    pdf_mode: str,
    text_kind: TextKind,
    lang: str,
    source_hint: Optional[str],
    page_backgrounds: Optional[dict[int, bytes]],
    fontfile: Optional[str],
    src=None,
    dest=None,
) -> tuple[list[QualityIssue], int]:
    """Render one source page into ``dest`` (must be an open Document).

    When ``src``/``dest`` are provided the caller owns their lifecycle (batch
    workers open once per batch). Returns (issues, continuation_count).
    """
    import copy

    import fitz

    meta = copy.copy(meta)
    font = fitz_font(lang)
    owns_docs = dest is None
    if owns_docs:
        src = _open_original(original_pdf_bytes, original_pdf_path)
        dest = fitz.open()
    assert dest is not None
    issues: list[QualityIssue] = []
    continuations = 0
    try:
        scene = _scene_for_page(meta.page_number, by_page, meta, source_hint)
        page_index = meta.page_number - 1
        src_page = None
        if src is not None and 0 <= page_index < src.page_count:
            src_page = src[page_index]
            meta.width, meta.height = float(src_page.rect.width), float(src_page.rect.height)
            meta.rotation = int(src_page.rotation or 0)
            scene = _scene_for_page(meta.page_number, by_page, meta, source_hint)

        original_text = ""
        if src_page is not None and text_kind == "translation":
            original_text = src_page.get_text("text") or ""

        include_tables = text_kind == "translation"
        allow_table_crop = text_kind != "translation"

        if pdf_mode == "facsimile":
            if src_page is not None:
                # The source page already holds the scan (or the vector text)
                # at its own resolution. Copying it keeps that quality and the
                # file near the original; re-rendering every page as a 150 DPI
                # JPEG turned a 6.3 MB book into a 178 MB export.
                _copy_page(src, page_index, dest)
                page = dest[-1]
            else:
                page = dest.new_page(width=meta.width, height=meta.height)
                bg = (page_backgrounds or {}).get(meta.page_number) or _load_page_image(meta)
                if bg:
                    page.insert_image(page.rect, stream=bg)
            # A copied native page carries its own searchable text; adding the
            # OCR layer on top would double every hit.
            if src_page is not None and (src_page.get_text("text") or "").strip():
                drawn, leftovers, font_floor = [], [], 0
            else:
                drawn, leftovers, font_floor = _layout_page_text(
                    page,
                    scene,
                    font,
                    fontfile,
                    visible=False,
                    lang=lang,
                    allow_table_crop=allow_table_crop,
                )
            output_text = " ".join(t.visible_text for _, _, t in drawn)
        elif pdf_mode == "clean":
            page = dest.new_page(width=meta.width, height=meta.height)
            bg = (page_backgrounds or {}).get(meta.page_number) or _load_page_image(meta)
            trans, reserved = translatable_and_reserved(
                scene.regions, include_tables=include_tables
            )
            if bg:
                _annotate_raster_styles(scene, bg)
                cleaned = inpaint_scan_image(
                    bg, trans, reserved, page_w=meta.width, page_h=meta.height
                )
                page.insert_image(page.rect, stream=cleaned or bg)
            drawn, leftovers, font_floor = _layout_page_text(
                page,
                scene,
                font,
                fontfile,
                visible=True,
                lang=lang,
                allow_table_crop=allow_table_crop,
            )
            output_text = page.get_text("text") or ""
        else:
            # layout: native redact + redraw, or scan inpaint
            if src_page is not None and text_kind == "translation" and not meta.rotation:
                scene.regions = add_source_captions(scene.regions, _text_lines(src_page))
            native_copy = (
                src_page is not None
                and (meta.page_type or "text") not in SCAN_LIKE_PAGE_TYPES
                and not _is_raster_page(src_page)
            )
            if native_copy:
                _copy_page(src, page_index, dest)
                page = dest[-1]
                trans, reserved = translatable_and_reserved(
                    scene.regions, include_tables=include_tables
                )
                _annotate_native_styles(scene, src_page)
                redact_native_text(page, trans, reserved)
            else:
                page = dest.new_page(width=meta.width, height=meta.height)
                bg = (page_backgrounds or {}).get(meta.page_number) or _load_page_image(meta)
                # The scan has to be re-rendered (text is masked out of the
                # pixels), but at the export DPI/quality — 2× at JPEG 95
                # cost ~1 MB a page.
                raw = bg or (_render_source_page_jpeg(src_page) if src_page is not None else None)
                scene.regions = split_formula_rows(
                    scene.regions, raw, page_w=meta.width, page_h=meta.height
                )
                trans, reserved = translatable_and_reserved(
                    scene.regions, include_tables=include_tables
                )
                _annotate_raster_styles(scene, raw)
                if src_page is not None:
                    cleaned = inpaint_scan_image(
                        raw, trans, reserved, page_w=meta.width, page_h=meta.height
                    )
                    page.insert_image(page.rect, stream=cleaned or raw)
                elif bg:
                    cleaned = inpaint_scan_image(
                        bg, trans, reserved, page_w=meta.width, page_h=meta.height
                    )
                    page.insert_image(page.rect, stream=cleaned or bg)
            drawn, leftovers, font_floor = _layout_page_text(
                page,
                scene,
                font,
                fontfile,
                visible=True,
                lang=lang,
                allow_table_crop=allow_table_crop,
                # The copied page already holds its figures; pasting the
                # stored crop on top duplicates the artwork at a larger size.
                allow_figure_crop=not native_copy,
            )
            output_text = page.get_text("text") or ""

        issues.extend(
            evaluate_page_layout(
                page_number=meta.page_number,
                drawn=drawn,
                source_text=original_text if text_kind == "translation" else "",
                output_text=output_text if text_kind == "translation" else "",
                font_floor_hits=font_floor,
            )
        )
        _print_leftovers(page, leftovers, font, fontfile)
    finally:
        if owns_docs:
            dest.close()
            if src is not None:
                src.close()
    return issues, continuations


def _render_pages_batch(
    metas: list[PageMeta],
    *,
    by_page: dict[int, list],
    original_pdf_bytes: Optional[bytes],
    original_pdf_path: Optional[str],
    pdf_mode: str,
    text_kind: TextKind,
    lang: str,
    source_hint: Optional[str],
    page_backgrounds: Optional[dict[int, bytes]],
    fontfile: Optional[str],
) -> tuple[bytes, list[QualityIssue], int]:
    """Render a contiguous batch of pages with one shared src/dest Document."""
    import fitz

    src = _open_original(original_pdf_bytes, original_pdf_path)
    dest = fitz.open()
    issues: list[QualityIssue] = []
    continuations = 0
    try:
        for meta in metas:
            page_issues, cont = _render_page_fragment(
                meta,
                by_page=by_page,
                original_pdf_bytes=original_pdf_bytes,
                original_pdf_path=original_pdf_path,
                pdf_mode=pdf_mode,
                text_kind=text_kind,
                lang=lang,
                source_hint=source_hint,
                page_backgrounds=page_backgrounds,
                fontfile=fontfile,
                src=src,
                dest=dest,
            )
            issues.extend(page_issues)
            continuations += cont
        frag = _save_pdf_bytes(dest)
    finally:
        dest.close()
        if src is not None:
            src.close()
    return frag, issues, continuations


def _partition_metas(metas: list[PageMeta], workers: int) -> list[list[PageMeta]]:
    """Split metas into up to ``workers`` non-empty contiguous batches."""
    n = len(metas)
    if n == 0:
        return []
    w = max(1, min(workers, n))
    size, rem = divmod(n, w)
    batches: list[list[PageMeta]] = []
    idx = 0
    for i in range(w):
        take = size + (1 if i < rem else 0)
        if take <= 0:
            continue
        batches.append(metas[idx : idx + take])
        idx += take
    return batches


def _element_as_plain(elem: Any) -> dict:
    """Make layout elements picklable for process-pool workers."""
    if isinstance(elem, dict):
        return elem
    pn = getattr(elem, "page_number", None)
    if pn is None and getattr(elem, "page", None) is not None:
        pn = getattr(elem.page, "page_number", 1)
    from utils.translation_elements import layout_element_to_dict

    return layout_element_to_dict(elem, int(pn or 1))


def _plain_by_page(by_page: dict[int, list]) -> dict[int, list]:
    return {pn: [_element_as_plain(e) for e in elems] for pn, elems in by_page.items()}


def _process_pages_batch(payload: dict) -> tuple[bytes, list[QualityIssue], int]:
    """Top-level worker entry for ProcessPoolExecutor (must be picklable)."""
    return _render_pages_batch(
        payload["metas"],
        by_page=payload["by_page"],
        original_pdf_bytes=payload.get("original_pdf_bytes"),
        original_pdf_path=payload.get("original_pdf_path"),
        pdf_mode=payload["pdf_mode"],
        text_kind=payload["text_kind"],
        lang=payload["lang"],
        source_hint=payload.get("source_hint"),
        page_backgrounds=payload.get("page_backgrounds"),
        fontfile=payload.get("fontfile"),
    )


def render_document_pdf(
    *,
    pages: Iterable[Any],
    elements: Iterable[Any],
    original_pdf_bytes: Optional[bytes] = None,
    original_pdf_path: Optional[str] = None,
    pdf_mode: PdfMode = "auto",
    text_kind: TextKind = "ocr",
    lang: str = "vi",
    source_hint: Optional[str] = None,
    page_backgrounds: Optional[dict[int, bytes]] = None,
) -> RenderResult:
    """Render a layout-faithful PDF. ``auto`` picks facsimile for OCR, layout for translation."""
    import fitz

    pages_list = list(pages)
    if pdf_mode == "auto":
        pdf_mode = "facsimile" if text_kind == "ocr" else "layout"
    if pdf_mode == "reflow":
        raise ValueError("reflow mode is handled by the export service")

    fontfile = resolve_render_font_path(lang)
    by_page = _plain_by_page(_group_elements(elements))
    metas = [page_meta_from_row(p) for p in pages_list]
    if not metas and by_page:
        for pn in sorted(by_page):
            metas.append(PageMeta(page_number=pn, width=595.0, height=842.0))

    try:
        from config.settings import settings

        workers = max(1, int(getattr(settings, "layout_pdf_render_workers", 4) or 1))
    except Exception:
        workers = 4

    common = dict(
        by_page=by_page,
        original_pdf_bytes=original_pdf_bytes,
        original_pdf_path=original_pdf_path,
        pdf_mode=pdf_mode,
        text_kind=text_kind,
        lang=lang,
        source_hint=source_hint,
        page_backgrounds=page_backgrounds,
        fontfile=fontfile,
    )

    fragments: list[tuple[bytes, list[QualityIssue], int]]
    if len(metas) <= 2 or workers <= 1:
        fragments = [_render_pages_batch(metas, **common)]
    else:
        # Process pool: PyMuPDF/OpenCV release the GIL poorly for text-fit;
        # threads barely help — processes do.
        from concurrent.futures import ProcessPoolExecutor

        batches = _partition_metas(metas, workers)
        payloads = [{**common, "metas": batch} for batch in batches]
        try:
            with ProcessPoolExecutor(max_workers=len(batches)) as pool:
                futures = [pool.submit(_process_pages_batch, payload) for payload in payloads]
                fragments = [fut.result() for fut in futures]
        except Exception:
            logger.warning(
                "Process-pool PDF render failed; falling back to threads",
                exc_info=True,
            )
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=len(batches)) as pool:
                futures = [pool.submit(_render_pages_batch, batch, **common) for batch in batches]
                fragments = [fut.result() for fut in futures]

    issues: list[QualityIssue] = []
    continuations = 0
    dest = fitz.open()
    try:
        for frag, page_issues, cont in fragments:
            issues.extend(page_issues)
            continuations += cont
            part = fitz.open(stream=frag, filetype="pdf")
            try:
                dest.insert_pdf(part)
            finally:
                part.close()
        try:
            dest.subset_fonts(fallback=True)
        except Exception:
            logger.debug("Font subset skipped", exc_info=True)
        pdf_bytes = _save_pdf_bytes(dest)
    finally:
        dest.close()

    quality = aggregate_quality(issues, len(metas), pdf_mode)
    return RenderResult(
        pdf_bytes=pdf_bytes,
        quality=quality,
        pdf_mode=pdf_mode,
        continuation_pages=continuations,
    )


def render_to_tempfile(**kwargs) -> tuple[str, RenderResult]:
    """Render sequentially to a temp file so callers can stream via put_file."""
    result = render_document_pdf(**kwargs)
    fd, path = tempfile.mkstemp(suffix=".pdf")
    import os

    os.close(fd)
    with open(path, "wb") as fh:
        fh.write(result.pdf_bytes)
    return path, result

"""Translate the words inside figures: axis titles, legends, block labels.

The figure crop is OCR'd with boxes (DeepSeek-OCR grounding), the labels that
contain a word are translated like table cells, and a copy of the crop with the
translations drawn over the originals replaces the crop in the translation, so
the PDF and DOCX exports pick it up unchanged. Labels the translator returns
as they are (symbols, units, part numbers: Vmax, R_L, SEMiX50) are not touched,
and a figure with nothing to translate keeps its original crop.
"""

from __future__ import annotations

import ast
import base64
import logging
import os
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from typing import Awaitable, Callable, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

FIGURE_LABELS = frozenset({"image", "figure", "picture", "chart", "graph"})
OCR_PROMPT = "<image>\n<|grounding|>OCR this image."
# Crops smaller than this (icons, bullets) are not worth an OCR call.
MIN_SIDE_PX = 80

_REF_RE = re.compile(r"<\|ref\|>(.*?)<\|/ref\|><\|det\|>(.*?)<\|/det\|>", re.DOTALL)
_WORD_RE = re.compile(r"[^\W\d_]{3,}")
_SANS_FONTS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)

Box = Tuple[int, int, int, int]


@dataclass(frozen=True)
class FigureLabel:
    text: str
    box: Box  # pixels of the crop
    lines: int = 1  # source lines merged into it


def parse_labels(raw: str, width: int, height: int) -> List[FigureLabel]:
    """Grounded OCR output → labels with pixel boxes (the model uses a 0-999 grid)."""
    labels: List[FigureLabel] = []
    for text, det in _REF_RE.findall(raw or ""):
        try:
            boxes = ast.literal_eval(det.strip())
        except (ValueError, SyntaxError):
            continue
        for b in boxes if boxes and isinstance(boxes[0], (list, tuple)) else [boxes]:
            if len(b) != 4:
                continue
            x0, y0, x1, y1 = (
                round(b[0] / 999 * width),
                round(b[1] / 999 * height),
                round(b[2] / 999 * width),
                round(b[3] / 999 * height),
            )
            if x1 > x0 and y1 > y0 and text.strip():
                labels.append(FigureLabel(" ".join(text.split()), (x0, y0, x1, y1)))
    return labels


def group_stacked(labels: Sequence[FigureLabel]) -> List[FigureLabel]:
    """Join lines stacked under one another (left- or centre-aligned, similar height,
    no gap larger than a line) into one label: "Bulk / Storage / Capacitor".

    Only lines with words join: a tick value above an axis title stays apart. Lines
    starting with the same word are parallel entries (a legend), not one phrase.
    """
    groups: List[List[FigureLabel]] = []
    for lb in sorted(labels, key=lambda b: (b.box[1], b.box[0])):
        x0, y0, x1, y1 = lb.box
        h = y1 - y0
        first = lb.text.split()[0].casefold()
        for group in groups if _WORD_RE.search(lb.text) else []:
            if not _WORD_RE.search(group[-1].text) or group[-1].text.split()[0].casefold() == first:
                continue
            last = group[-1].box
            lh = last[3] - last[1]
            tol = 0.8 * max(h, lh)
            aligned = abs(x0 - last[0]) <= tol or abs((x0 + x1) - (last[0] + last[2])) / 2 <= tol
            if (
                aligned
                and -0.3 * lh <= y0 - last[3] <= 0.6 * max(h, lh)
                and max(h, lh) <= 1.6 * min(h, lh)
            ):
                group.append(lb)
                break
        else:
            groups.append([lb])
    out = []
    # More than three stacked lines are a list or a paragraph, not one label:
    # joined and redrawn centred, its lines would run across the bullets.
    groups = [g for group in groups for g in ([group] if len(group) <= 3 else [[x] for x in group])]
    for group in groups:
        boxes = [g.box for g in group]
        out.append(
            FigureLabel(
                " ".join(g.text for g in group),
                (
                    min(b[0] for b in boxes),
                    min(b[1] for b in boxes),
                    max(b[2] for b in boxes),
                    max(b[3] for b in boxes),
                ),
                len(group),
            )
        )
    return out


@lru_cache(maxsize=64)
def _font(size: int):
    for path in _SANS_FONTS:
        if os.path.isfile(path):
            return ImageFont.truetype(path, size)
    from core.pdf_render.fonts import resolve_vi_font_path

    return ImageFont.truetype(resolve_vi_font_path(), size)


def _wrap(text: str, font, width: float) -> List[str]:
    lines: List[str] = []
    for word in text.split():
        if lines and font.getlength(f"{lines[-1]} {word}") <= width:
            lines[-1] = f"{lines[-1]} {word}"
        else:
            lines.append(word)
    return lines


# A pixel this far (any channel) from its neighbourhood's median is drawing or text.
_INK_DELTA = 60
# The erase box grows by up to this × a line height to catch glyph ends the OCR box missed.
_GROW = 1.0
# A translation smaller than this × the source lettering is unreadable: keep the source.
_MIN_SCALE = 0.6
_MIN_PX = 9
# Wrap widths tried, × the label's length: wider lines may run into blank paper.
_SPREADS = (1.15, 1.6, 2.2)
# Share of a placement that may touch drawing pixels (anti-aliasing, JPEG noise).
_TOUCH = 0.002


def _ink_map(arr):
    """Lines, curves and lettering: pixels far from their neighbourhood's median."""
    import cv2
    import numpy as np

    background = cv2.medianBlur(arr, 21)
    return np.abs(arr.astype(int) - background.astype(int)).max(axis=2) > _INK_DELTA


def _paper(arr, box: Box):
    """The colour around a label: the median of a ring just outside its box."""
    import numpy as np

    h, w = arr.shape[:2]
    x0, y0, x1, y1 = box
    ox0, oy0, ox1, oy1 = max(0, x0 - 4), max(0, y0 - 4), min(w, x1 + 4), min(h, y1 + 4)
    ring = np.concatenate(
        [arr[oy0, ox0:ox1], arr[oy1 - 1, ox0:ox1], arr[oy0:oy1, ox0], arr[oy0:oy1, ox1 - 1]]
    )
    return np.median(ring, axis=0)


def _lettering(arr, box: Box, line_h: int):
    """Pixels off the label's paper colour, near its box: dense lettering a median
    filter would take for background."""
    import numpy as np

    h, w = arr.shape[:2]
    x0, y0, x1, y1 = box
    m = 2 * line_h
    region = (max(0, x0 - m), max(0, y0 - m), min(w, x1 + m), min(h, y1 + m))
    rx0, ry0, rx1, ry1 = region
    out = np.zeros((h, w), dtype=bool)
    out[ry0:ry1, rx0:rx1] = (
        np.abs(arr[ry0:ry1, rx0:rx1].astype(int) - _paper(arr, box)).max(axis=2) > _INK_DELTA
    )
    return out


def _glyphs(lettering, box: Box, line_h: int):
    """The label's glyphs: lettering inside its box plus every stroke crossing the box
    edge (the OCR box often cuts the tops or the last letter). Strokes wholly outside
    or mostly outside (the next symbol, the letter a subscript hangs on) and lines
    running across the neighbourhood (an axis) are not the label. Returns the box grown over the glyphs and their mask.
    """
    import cv2
    import numpy as np

    h, w = lettering.shape
    x0, y0, x1, y1 = box
    m = max(2, int(line_h * _GROW))
    rx0, ry0, rx1, ry1 = max(0, x0 - m), max(0, y0 - m), min(w, x1 + m), min(h, y1 + m)
    n, comp, stats, _ = cv2.connectedComponentsWithStats(
        lettering[ry0:ry1, rx0:rx1].astype(np.uint8), connectivity=8
    )
    mask = np.zeros((h, w), dtype=bool)
    mask[y0:y1, x0:x1] = lettering[y0:y1, x0:x1]
    gx0, gy0, gx1, gy1 = box
    inside = comp[y0 - ry0 : y1 - ry0, x0 - rx0 : x1 - rx0]
    counts = np.bincount(inside.ravel(), minlength=n)
    for i in np.nonzero(counts)[0].tolist():
        cx, cy, cw, ch = (int(v) for v in stats[i][:4])
        if i == 0 or cw >= rx1 - rx0 or ch >= ry1 - ry0:  # runs across: drawing, not a glyph
            continue
        if counts[i] < 0.25 * stats[i][4]:  # mostly outside: the symbol a subscript hangs on
            continue
        mask[ry0:ry1, rx0:rx1] |= comp == i
        gx0, gy0 = min(gx0, rx0 + cx), min(gy0, ry0 + cy)
        gx1, gy1 = max(gx1, rx0 + cx + cw), max(gy1, ry0 + cy + ch)
    return (gx0, gy0, gx1, gy1), mask


@dataclass
class _Placed:
    box: Box  # the grown source box, erased
    xy: Tuple[int, int]
    lines: List[str]
    size: int
    rotated: bool
    ink: Tuple[int, int, int]


def _tile_size(lines: List[str], size: int) -> Tuple[int, int]:
    font = _font(size)
    return (
        int(max(font.getlength(line) for line in lines)) + 4,
        int(size * 1.2) * len(lines) + int(size * 0.3) + 2,
    )


def _place(occupied, box: Box, text: str, n_lines: int) -> Optional[Tuple]:
    """The largest readable size, wrap and position at which the translation stays
    inside the crop and off every drawing pixel outside its own box."""
    h, w = occupied.shape
    x0, y0, x1, y1 = box
    rotated = n_lines == 1 and (y1 - y0) > 1.8 * (x1 - x0)  # a y-axis title, bottom-up
    along, across = (y1 - y0, x1 - x0) if rotated else (x1 - x0, y1 - y0)
    start = max(8, int(across / n_lines * 0.8))
    floor = max(min(start, _MIN_PX), int(start * _MIN_SCALE))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    for size in range(start, floor - 1, -1):
        for spread in _SPREADS:
            lines = _wrap(text, _font(size), along * spread)
            tw, th = _tile_size(lines, size)
            if rotated:
                tw, th = th, tw
                spots = [(cx - tw // 2, cy - th // 2), (cx - tw // 2, y1 - th), (cx - tw // 2, y0)]
            else:
                spots = [
                    (cx - tw // 2, cy - th // 2),
                    (x0 - 2, cy - th // 2),
                    (x1 - tw + 2, cy - th // 2),
                    (cx - tw // 2, y0 - 2),
                ]
            for tx, ty in spots:
                if tx < 1 or ty < 1 or tx + tw > w - 1 or ty + th > h - 1:
                    continue
                hit = occupied[ty : ty + th, tx : tx + tw].copy()
                hit[max(0, y0 - ty) : max(0, y1 - ty), max(0, x0 - tx) : max(0, x1 - tx)] = False
                if hit.sum() <= max(2, _TOUCH * tw * th):
                    return (tx, ty), lines, size, rotated, (tw, th)
    return None


def _draw_tile(img: Image.Image, placed: _Placed) -> None:
    font = _font(placed.size)
    step = int(placed.size * 1.2)
    width, height = _tile_size(placed.lines, placed.size)
    tile = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(tile)
    for i, line in enumerate(placed.lines):
        x = (width - font.getlength(line)) / 2
        draw.text((x, i * step), line, font=font, fill=placed.ink + (255,))
    if placed.rotated:
        tile = tile.rotate(90, expand=True)
    img.paste(tile, placed.xy, tile)


def draw_translated_labels(
    image_bytes: bytes, items: Sequence[Tuple[FigureLabel, str]]
) -> Tuple[bytes, List[Tuple[FigureLabel, str]]]:
    """The crop with each label that has room for its translation redrawn, and those
    labels. The source glyphs are inpainted stroke by stroke, so a coloured fill or a
    line through the label survives; a translation that would cover the drawing,
    another label or the crop edge at a readable size leaves its source label as is."""
    import cv2
    import numpy as np

    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    arr = np.asarray(img).copy()
    ink = _ink_map(arr)
    grown, letters = [], []
    for label, _ in items:
        x0, y0, x1, y1 = label.box
        line_h = max(1, min(x1 - x0, y1 - y0) // max(1, label.lines))
        lettering = _lettering(arr, label.box, line_h)
        box, glyphs = _glyphs(lettering, label.box, line_h)
        grown.append(box)
        letters.append(glyphs)
        ink |= lettering
    occupied = ink.copy()
    placed: List[_Placed] = []
    drawn: List[Tuple[FigureLabel, str]] = []
    for (label, text), box, lettering in zip(items, grown, letters):
        found = _place(occupied, box, text, label.lines)
        if not found:
            continue
        xy, lines, size, rotated, (tw, th) = found
        x0, y0, x1, y1 = label.box
        area = arr[y0:y1, x0:x1].reshape(-1, 3)
        colour = tuple(int(v) for v in area[area.sum(axis=1).argmin()]) if len(area) else (0, 0, 0)
        placed.append((_Placed(box, xy, lines, size, rotated, colour), lettering))
        drawn.append((label, text))
        occupied[xy[1] : xy[1] + th, xy[0] : xy[0] + tw] = True
    if not placed:
        return image_bytes, []
    mask = np.zeros(ink.shape, dtype=bool)
    for _, glyphs in placed:
        mask |= glyphs
    mask = cv2.dilate(mask.astype(np.uint8) * 255, np.ones((3, 3), np.uint8), iterations=1)
    out = Image.fromarray(cv2.inpaint(arr, mask, 3, cv2.INPAINT_TELEA))
    for p, _ in placed:
        _draw_tile(out, p)
    buf = BytesIO()
    out.save(buf, format="JPEG", quality=95)
    return buf.getvalue(), drawn


def render_translated_figure(image_bytes: bytes, items: Sequence[Tuple[FigureLabel, str]]) -> bytes:
    """The crop with each label's translation drawn where it has room."""
    return draw_translated_labels(image_bytes, items)[0]


def translated_crop_key(key: str, lang: str) -> str:
    stem, _, _ = key.rpartition(".")
    return f"{stem or key}.{lang}.jpg"


def _bare(text: str) -> str:
    """Letters and digits only, accents dropped: OCR glues words and loses accents."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(c for c in decomposed if c.isalnum())


def _clean_translation(source: str, translated: str) -> Optional[str]:
    """The text to draw, or None to keep the original.

    None when the model returned the source (give or take spaces and accents) or
    the source with an explanation ("PWM (Điều chế …)"): a figure has no room for
    that. A trailing "(source)" echo is dropped: "Chế độ trượt (Mode glassant)".
    """
    src, out = " ".join(source.split()), " ".join((translated or "").split())
    if not out or _bare(src) == _bare(out):
        return None
    if len(out) > 3 * len(src) + 30:  # a runaway repetition, not a label
        return None
    if out.casefold().startswith(src.casefold()) and out[len(src) :].lstrip().startswith("("):
        return None
    echo = re.match(r"^(.*?)\s*\(([^()]*)\)$", out)
    if echo and _bare(echo.group(2)) == _bare(src) and echo.group(1):
        return echo.group(1)
    return out


def _square(data: bytes) -> Tuple[bytes, int]:
    """The crop on a white square, top-left: DeepSeek-OCR grounds on a square grid."""
    img = Image.open(BytesIO(data)).convert("RGB")
    side = max(img.size)
    square = Image.new("RGB", (side, side), "white")
    square.paste(img, (0, 0))
    buf = BytesIO()
    square.save(buf, format="JPEG", quality=95)
    return buf.getvalue(), side


class FigureTextTranslator:
    """Swap a figure payload's crop for one with its words translated."""

    def __init__(
        self,
        *,
        ocr: Callable[[str], Awaitable[str]],
        translate_cells: Callable[[List[str]], Awaitable[List[str]]],
        storage,
        target_lang: str,
    ):
        self.ocr = ocr
        self.translate_cells = translate_cells
        self.storage = storage
        self.target_lang = target_lang

    async def _grounded_text(self, key: str, data: bytes) -> str:
        """OCR once per crop: a re-translation reads the stored result."""
        cached = f"{key}.square-ocr.txt"
        if self.storage.exists(cached):
            return self.storage.get_bytes(cached).decode("utf-8")
        raw = await self.ocr(base64.b64encode(data).decode())
        self.storage.put_bytes(cached, (raw or "").encode("utf-8"), content_type="text/plain")
        return raw or ""

    async def translate(self, payload: dict) -> dict:
        key = payload.get("crop_image_key")
        if (payload.get("label") or "").lower() not in FIGURE_LABELS or not key:
            return payload
        try:
            data = self.storage.get_bytes(key)
            width, height = Image.open(BytesIO(data)).size
            if min(width, height) < MIN_SIDE_PX:
                return payload
            square, side = _square(data)
            raw = await self._grounded_text(key, square)
            found = [
                FigureLabel(
                    lb.text,
                    (lb.box[0], lb.box[1], min(lb.box[2], width), min(lb.box[3], height)),
                )
                for lb in parse_labels(raw, side, side)
                if lb.box[0] < width and lb.box[1] < height
            ]
            labels = [lb for lb in group_stacked(found) if _WORD_RE.search(lb.text)]
            if not labels:
                return payload
            translated = await self.translate_cells([lb.text for lb in labels])
            pairs = [
                (lb, text)
                for lb, t in zip(labels, translated)
                for text in [_clean_translation(lb.text, t)]
                if text
            ]
            if not pairs:
                return payload
            image, pairs = draw_translated_labels(data, pairs)
            if not pairs:
                return payload
            new_key = translated_crop_key(key, self.target_lang)
            self.storage.put_bytes(new_key, image, content_type="image/jpeg")
        except Exception:
            # Figure text is a bonus: the figure stays as it was.
            logger.warning("Figure text translation skipped for %s", key, exc_info=True)
            return payload
        out = dict(payload)
        out["source_crop_image_key"] = key
        out["crop_image_key"] = new_key
        out["figure_labels"] = [
            {"text": lb.text, "translated": t, "box": list(lb.box)} for lb, t in pairs
        ]
        return out


def build_figure_text_translator(translator) -> Optional[FigureTextTranslator]:
    """The production wiring: DeepSeek-OCR on vLLM + the document's cell translator."""
    from openai import AsyncOpenAI

    from config.settings import settings
    from services.object_storage import get_object_storage
    from serving.logic import _ocr_image_once

    if not settings.figure_text_translation:
        return None
    client = AsyncOpenAI(
        api_key=settings.vllm_api_key,
        base_url=settings.vllm_server_url,
        timeout=settings.ai_request_timeout_seconds,
    )

    async def ocr(image_b64: str) -> str:
        text, _ = await _ocr_image_once(client, image_b64, prompt=OCR_PROMPT, max_tokens=2048)
        return text

    return FigureTextTranslator(
        ocr=ocr,
        translate_cells=translator.translate_labels,
        storage=get_object_storage(),
        target_lang=translator.target_lang,
    )

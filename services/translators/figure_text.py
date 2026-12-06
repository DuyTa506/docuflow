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


def _draw_label(img: Image.Image, box: Box, text: str, n_lines: int = 1) -> None:
    import numpy as np

    arr = np.asarray(img)
    x0, y0, x1, y1 = box
    ink_area = arr[y0:y1, x0:x1].reshape(-1, 3)
    if not len(ink_area):
        return
    ink = tuple(int(v) for v in ink_area[ink_area.sum(axis=1).argmin()])
    pad = 2
    ox0, oy0 = max(0, x0 - pad - 2), max(0, y0 - pad - 2)
    ox1, oy1 = min(img.width, x1 + pad + 2), min(img.height, y1 + pad + 2)
    ring = np.concatenate(
        [arr[oy0, ox0:ox1], arr[oy1 - 1, ox0:ox1], arr[oy0:oy1, ox0], arr[oy0:oy1, ox1 - 1]]
    )
    paper = tuple(int(v) for v in np.median(ring, axis=0))
    ImageDraw.Draw(img).rectangle((x0 - pad, y0 - pad, x1 + pad, y1 + pad), fill=paper)

    rotated = n_lines == 1 and (y1 - y0) > 1.8 * (x1 - x0)  # a y-axis title, bottom-up
    along, across = (y1 - y0, x1 - x0) if rotated else (x1 - x0, y1 - y0)
    # The largest size whose wrapped lines fit the box (a little overflow allowed).
    size = max(8, int(across / n_lines * 0.8))
    while True:
        font = _font(size)
        lines = _wrap(text, font, along * 1.15)
        fits = len(lines) * size * 1.2 <= across * 1.15 and all(
            font.getlength(line) <= along * 1.25 for line in lines
        )
        if fits or size <= 8:
            break
        size -= 1
    step = int(size * 1.2)
    width = int(max(font.getlength(line) for line in lines)) + 4
    tile = Image.new("RGBA", (width, step * len(lines) + int(size * 0.3) + 2), (0, 0, 0, 0))
    draw = ImageDraw.Draw(tile)
    for i, line in enumerate(lines):
        x = (width - font.getlength(line)) / 2
        draw.text((x, i * step), line, font=font, fill=ink + (255,))
    if rotated:
        tile = tile.rotate(90, expand=True)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    img.paste(tile, (cx - tile.width // 2, cy - tile.height // 2), tile)


def render_translated_figure(image_bytes: bytes, items: Sequence[Tuple[FigureLabel, str]]) -> bytes:
    """The crop with each label's original text painted over and its translation drawn."""
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    for label, text in items:
        _draw_label(img, label.box, text, label.lines)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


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
            new_key = translated_crop_key(key, self.target_lang)
            self.storage.put_bytes(
                new_key, render_translated_figure(data, pairs), content_type="image/jpeg"
            )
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
    from serving.logic import _ocr_image_once
    from services.object_storage import get_object_storage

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
        translate_cells=translator.translate_cells,
        storage=get_object_storage(),
        target_lang=translator.target_lang,
    )

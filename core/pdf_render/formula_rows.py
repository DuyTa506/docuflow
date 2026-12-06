"""Split scanned "label: formula" rows so the formula keeps its own pixels.

OCR returns a handbook row such as "FET on, increasing current:   t₁ = …" as
one text element. Only the label needs translating; redrawing the formula as
text loses its typesetting. On a scan the label and the formula are separated
by a blank gap much wider than a word space: the row is cut there into a body
region (masked and redrawn) and an equation region (left as is).
"""

from __future__ import annotations

from dataclasses import replace
from io import BytesIO
from typing import Optional

from core.pdf_render.geometry import Rect, Region
from utils.math_omml import split_formula_row

# Narrowest label/formula gap, as a share of the page width: word spaces and the
# spacing around "=" stay well below it.
MIN_GAP_RATIO = 0.03
INK_LEVEL = 128


def _gray(image_bytes: bytes):
    import numpy as np
    from PIL import Image

    return np.asarray(Image.open(BytesIO(image_bytes)).convert("L"))


def _widest_gap(gray, box: Rect, sx: float, sy: float) -> Optional[tuple[float, float]]:
    """Page-x span of the widest blank column run between the row's ink, if any."""
    y0, y1 = int(box.y0 * sy), int(box.y1 * sy)
    x0, x1 = int(box.x0 * sx), int(box.x1 * sx)
    strip = gray[y0:y1, x0:x1]
    if strip.size == 0:
        return None
    ink = (strip < INK_LEVEL).any(axis=0)
    cols = ink.nonzero()[0]
    if len(cols) < 2:
        return None
    best, start = (0, 0), None
    for i in range(cols[0], cols[-1] + 1):
        if not ink[i] and start is None:
            start = i
        elif ink[i] and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    if best[1] - best[0] <= 0:
        return None
    return (x0 + best[0]) / sx, (x0 + best[1]) / sx


def split_formula_rows(
    regions: list[Region], image_bytes: Optional[bytes], *, page_w: float, page_h: float
) -> list[Region]:
    rows = [
        (r, split_formula_row(r.text)) for r in regions if r.role == "body" and not r.passthrough
    ]
    if not image_bytes or not any(parts for _, parts in rows):
        return regions
    gray = _gray(image_bytes)
    sx, sy = gray.shape[1] / page_w, gray.shape[0] / page_h
    split: dict[str, list[Region]] = {}
    for region, parts in rows:
        if not parts or not parts[0]:
            continue
        gap = _widest_gap(gray, region.bbox, sx, sy)
        if gap is None or gap[1] - gap[0] < page_w * MIN_GAP_RATIO:
            continue
        box = region.bbox
        split[region.id] = [
            replace(
                region,
                id=f"{region.id}_label",
                text=parts[0],
                bbox=Rect(box.x0, box.y0, gap[1] - 2.0, box.y1),
            ),
            replace(
                region,
                id=f"{region.id}_formula",
                label="equation",
                role="equation",
                text=parts[1],
                passthrough=True,
                bbox=Rect(gap[1], box.y0, box.x1, box.y1),
            ),
        ]
    return [part for r in regions for part in split.get(r.id, [r])]

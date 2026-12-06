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

# A lone row is cut only at a gap this wide (share of the page width): word spaces
# and the spacing inside a formula stay below it.
MIN_GAP_RATIO = 0.03
# In a list, gaps from this many row heights up are candidates; the one ending
# where the other rows' formulas start (within ALIGN_RATIO of the page width) wins.
MIN_LIST_GAP_ROWS = 0.8
ALIGN_RATIO = 0.01
INK_LEVEL = 128


def _gray(image_bytes: bytes):
    import numpy as np
    from PIL import Image

    return np.asarray(Image.open(BytesIO(image_bytes)).convert("L"))


def _gaps(gray, box: Rect, sx: float, sy: float) -> list[tuple[float, float]]:
    """Page-x spans of the blank column runs between the row's first and last ink."""
    y0, y1 = int(box.y0 * sy), int(box.y1 * sy)
    x0, x1 = int(box.x0 * sx), int(box.x1 * sx)
    strip = gray[y0:y1, x0:x1]
    if strip.size == 0:
        return []
    ink = (strip < INK_LEVEL).any(axis=0)
    cols = ink.nonzero()[0]
    gaps, start = [], None
    for i in range(cols[0], cols[-1] + 1) if len(cols) > 1 else ():
        if not ink[i] and start is None:
            start = i
        elif ink[i] and start is not None:
            gaps.append(((x0 + start) / sx, (x0 + i) / sx))
            start = None
    return gaps


def _formula_start(candidates: dict[str, list[tuple[float, float]]], tol: float):
    """The x where most rows (two at least) have a candidate gap ending, leftmost on ties."""
    ends = sorted({g[1] for gaps in candidates.values() for g in gaps})
    best, best_rows = None, 1
    for x in ends:
        rows = sum(any(abs(g[1] - x) <= tol for g in gaps) for gaps in candidates.values())
        if rows > best_rows:
            best, best_rows = x, rows
    return best


def split_formula_rows(
    regions: list[Region], image_bytes: Optional[bytes], *, page_w: float, page_h: float
) -> list[Region]:
    rows = [
        (r, parts)
        for r in regions
        if r.role == "body" and not r.passthrough
        for parts in [split_formula_row(r.text)]
        if parts and parts[0]
    ]
    if not image_bytes or not rows:
        return regions
    gray = _gray(image_bytes)
    sx, sy = gray.shape[1] / page_w, gray.shape[0] / page_h
    gaps = {r.id: _gaps(gray, r.bbox, sx, sy) for r, _ in rows}
    candidates = {
        r.id: [g for g in gaps[r.id] if g[1] - g[0] >= MIN_LIST_GAP_ROWS * r.bbox.height]
        for r, _ in rows
    }
    tol = page_w * ALIGN_RATIO
    common = _formula_start(candidates, tol)
    split: dict[str, list[Region]] = {}
    for region, parts in rows:
        aligned = [g for g in candidates[region.id] if common and abs(g[1] - common) <= tol]
        widest = max(gaps[region.id], key=lambda g: g[1] - g[0], default=None)
        if aligned:
            gap = aligned[0]
        elif widest and widest[1] - widest[0] >= page_w * MIN_GAP_RATIO:
            gap = widest
        else:
            continue
        box = region.bbox
        split[region.id] = [
            replace(
                region,
                id=f"{region.id}_label",
                text=parts[0],
                bbox=Rect(box.x0, box.y0, gap[1] - 2.0, box.y1),
                extra={**region.extra, "row": True},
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

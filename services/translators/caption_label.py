"""Vietnamese labels for figure and table captions.

The model often translates a caption's body but leaves its label ("Figure 3:",
"Рис. 2.", "Tableau 1 –"). Caption units get the label swapped for "Hình" /
"Bảng", number and punctuation kept. Body text is left as the model wrote it.
"""

from __future__ import annotations

import re
from typing import List

from utils.markdown_docx import _IMAGE_LABELS

_VI_LABEL = {
    **dict.fromkeys(("figure", "fig", "рисунок", "рис"), "Hình"),
    **dict.fromkeys(("table", "tableau", "таблица"), "Bảng"),
}

# A whole caption unit: the label may be followed directly by the caption text.
_CAPTION_LABELS = _IMAGE_LABELS | {
    "figure_title",
    "figure_caption",
    "image_caption",
    "table_caption",
    "table_title",
    "caption",
}

_LABEL = r"(?P<lead>[ \t>#*_]*)(?P<word>Figure|Fig\.?|Рисунок|Рис\.?|Таблица|Tableau|Table)"
_NUMBER = r"(?P<gap>[ \t ]*)(?P<num>\d+(?:[.\-–]\d+)*[a-z]?)"
# Any other unit only when the line reads "Figure 3: …" / "Figure 3. …" / "Figure 3 – …",
# never "Figure 3 shows …".
_CAPTION_RE = re.compile(rf"^{_LABEL}{_NUMBER}(?!\w)", re.I | re.M)
_CAPTION_LINE_RE = re.compile(
    rf"^{_LABEL}{_NUMBER}(?=[ \t]*[:.][*_]*(?:\s|$)|[ \t]+[–—-][ \t])", re.I | re.M
)


def _swap(match: re.Match) -> str:
    word = match.group("word")
    vi = _VI_LABEL[word.rstrip(".").lower()]
    if len(word.rstrip(".")) > 1 and word.rstrip(".").isupper():
        vi = vi.upper()
    return f"{match.group('lead')}{vi}{match.group('gap') or ' '}{match.group('num')}"


def _localize(text: str, pattern: re.Pattern) -> str:
    return pattern.sub(_swap, text)


def _localize_table(text: str) -> str:
    """Only the caption/note lines around a table; its rows and HTML stay."""
    return "\n".join(
        line if line.lstrip().startswith("|") or "<" in line else _localize(line, _CAPTION_RE)
        for line in text.split("\n")
    )


def localize_caption_labels(elements: List[dict]) -> int:
    """Swap source-language caption labels in place; returns how many units changed."""
    changed = 0
    for element in elements:
        text = element.get("text_content") or ""
        label = (element.get("label") or "").lower()
        if not text or label == "equation":
            continue
        if label == "table":
            new = _localize_table(text)
        elif label in _CAPTION_LABELS:
            new = _localize(text, _CAPTION_RE)
        else:
            new = _localize(text, _CAPTION_LINE_RE)
        if new != text:
            element["text_content"] = new
            changed += 1
    return changed

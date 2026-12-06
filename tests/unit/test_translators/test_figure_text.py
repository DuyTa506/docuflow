"""Words inside figures (axis titles, legends, block labels) get translated.

Reviewers compared the translated PDFs with ChatGPT's and marked figure text as
missing. On a random sample of 40 figures from the set-2 books, ~30% carry real
words ("Temps (s)", "Vitesse mécanique", "Rectifier", "Product line"); the rest
are symbols and numbers (Vmax, R_L, t₁) that must stay as they are. Each figure
crop is OCR'd with boxes; the words are translated like table cells; a copy of
the crop with the translations drawn in place replaces it in the translation.
"""

import asyncio
import base64
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw

from services.translators.figure_text import (
    FigureLabel,
    FigureTextTranslator,
    group_stacked,
    parse_labels,
    render_translated_figure,
)

W, H = 400, 200
# The crop is padded to a square before OCR: DeepSeek-OCR's 0-999 grid is square,
# and on a 700×229 block diagram the unpadded boxes sat ~15 px above the words.
S = max(W, H)
TIME_BOX = (150, 170, 250, 190)  # "Time (s)" under the x axis, in blue
VMAX_BOX = (10, 20, 50, 40)  # "Vmax": a symbol


def _figure() -> bytes:
    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)
    draw.line((60, 160, 380, 160), fill="black", width=2)  # the x axis
    for x in range(TIME_BOX[0] + 4, TIME_BOX[2] - 4, 7):
        draw.rectangle((x, TIME_BOX[1] + 4, x + 3, TIME_BOX[3] - 4), fill=(20, 60, 200))
    for x in range(VMAX_BOX[0] + 2, VMAX_BOX[2] - 2, 6):
        draw.rectangle((x, VMAX_BOX[1] + 4, x + 3, VMAX_BOX[3] - 4), fill="black")
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _det(box):
    """A pixel box as DeepSeek-OCR's 0-999 grounding coordinates on the padded square."""
    return [round(v / S * 999) for v in box]


RAW = (
    f"<|ref|>Vmax<|/ref|><|det|>[{_det(VMAX_BOX)}]<|/det|>\n"
    f"<|ref|>Time (s)<|/ref|><|det|>[{_det(TIME_BOX)}]<|/det|>\n"
    "<|ref|>0.5<|/ref|><|det|>[[100, 400, 130, 450]]<|/det|>"
)


def _pixels(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(BytesIO(data)).convert("RGB")).astype(int)


def test_parse_labels_maps_grounding_to_pixels():
    labels = parse_labels(RAW, S, S)

    assert [label.text for label in labels] == ["Vmax", "Time (s)", "0.5"]
    assert all(abs(a - b) <= 1 for a, b in zip(labels[1].box, TIME_BOX))


def test_render_replaces_only_the_label_and_keeps_its_colour():
    label = parse_labels(RAW, S, S)[1]

    out = _pixels(render_translated_figure(_figure(), [(label, "Thời gian (s)")]))
    src = _pixels(_figure())

    x0, y0, x1, y1 = TIME_BOX
    assert not np.array_equal(out[y0:y1, x0:x1], src[y0:y1, x0:x1])
    blue = (out[y0:y1, x0 - 10 : x1 + 10, 2] > 120) & (out[y0:y1, x0 - 10 : x1 + 10, 0] < 110)
    assert blue.any()  # drawn in the label's own colour
    assert np.abs(out[:150] - src[:150]).mean() < 1.0  # the plot above is untouched
    assert (
        np.abs(
            out[VMAX_BOX[1] : VMAX_BOX[3], : VMAX_BOX[2]]
            - src[VMAX_BOX[1] : VMAX_BOX[3], : VMAX_BOX[2]]
        ).max()
        < 40
    )


class _Storage:
    def __init__(self):
        self.objects = {"documents/D/crops/0001_0000.jpg": _figure()}

    def get_bytes(self, key):
        return self.objects[key]

    def put_bytes(self, key, data, *, content_type="application/octet-stream"):
        self.objects[key] = data
        return key

    def exists(self, key):
        return key in self.objects


def _translator(storage, ocr_calls, words):
    async def ocr(image_b64):
        ocr_calls.append(1)
        sent = Image.open(BytesIO(base64.b64decode(image_b64)))
        assert sent.size == (S, S)  # padded to a square, crop at the top left
        return RAW

    async def translate_cells(cells):
        return [words.get(c, c) for c in cells]

    return FigureTextTranslator(
        ocr=ocr, translate_cells=translate_cells, storage=storage, target_lang="vi"
    )


PAYLOAD = {
    "label": "image",
    "text_content": "",
    "crop_image_key": "documents/D/crops/0001_0000.jpg",
}


def test_a_figure_of_symbols_only_is_left_alone():
    storage, calls = _Storage(), []

    out = asyncio.run(_translator(storage, calls, {}).translate(dict(PAYLOAD)))

    assert out == PAYLOAD
    assert set(storage.objects) == {PAYLOAD["crop_image_key"]} | {
        k for k in storage.objects if k.endswith(".square-ocr.txt")
    }


def test_words_are_translated_into_a_new_crop():
    storage, calls = _Storage(), []

    out = asyncio.run(
        _translator(storage, calls, {"Time (s)": "Thời gian (s)"}).translate(dict(PAYLOAD))
    )

    assert out["source_crop_image_key"] == PAYLOAD["crop_image_key"]
    assert out["crop_image_key"] != PAYLOAD["crop_image_key"]
    assert out["crop_image_key"] in storage.objects
    assert out["figure_labels"] == [
        {
            "text": "Time (s)",
            "translated": "Thời gian (s)",
            "box": list(parse_labels(RAW, S, S)[1].box),
        }
    ]


def test_a_rerun_reuses_the_stored_ocr():
    storage, calls = _Storage(), []
    translator = _translator(storage, calls, {"Time (s)": "Thời gian (s)"})

    asyncio.run(translator.translate(dict(PAYLOAD)))
    asyncio.run(translator.translate(dict(PAYLOAD)))

    assert len(calls) == 1


def test_text_elements_and_missing_crops_pass_through():
    storage, calls = _Storage(), []
    translator = _translator(storage, calls, {"Time (s)": "Thời gian (s)"})

    text = {"label": "text", "text_content": "Hello", "crop_image_key": None}
    assert asyncio.run(translator.translate(dict(text))) == text
    assert asyncio.run(translator.translate({"label": "image", "text_content": ""})) == {
        "label": "image",
        "text_content": "",
    }
    assert calls == []


class _SwapCrop:
    """Stands in for FigureTextTranslator: marks the figures it was given."""

    def __init__(self):
        self.seen = []

    async def translate(self, payload):
        self.seen.append(payload.get("label"))
        if payload.get("label") == "image":
            return {**payload, "crop_image_key": payload["crop_image_key"] + ".vi"}
        return payload


def _payloads():
    bbox = {"x1": 10, "y1": 20, "x2": 100, "y2": 40}
    return [
        {
            "page_number": 1,
            "sequence_order": 0,
            "label": "text",
            "text_content": "Hello",
            "bbox": bbox,
        },
        {
            "page_number": 1,
            "sequence_order": 1,
            "label": "image",
            "text_content": "",
            "crop_image_key": "k.jpg",
            "bbox": {**bbox, "y1": 100, "y2": 200},
        },
    ]


def _text_translator():
    from unittest.mock import AsyncMock, MagicMock

    t = MagicMock()
    t.translate_text = AsyncMock(return_value="Xin chào")
    t.translate_title = AsyncMock(return_value="Tiêu đề")
    return t


def test_both_element_translators_send_figures_through_it():
    from services.translators.block_translator import BlockTranslator
    from services.translators.element_translator import ElementTranslator

    for cls in (BlockTranslator, ElementTranslator):
        figures = _SwapCrop()
        result = asyncio.run(
            cls(_text_translator(), figure_text=figures).translate_payloads(_payloads())
        )
        image = next(e for e in result["translated_elements"] if e["label"] == "image")
        assert image["crop_image_key"] == "k.jpg.vi", cls.__name__
        assert figures.seen == ["image"], cls.__name__


def test_a_label_the_model_explains_keeps_its_original():
    """ "PWM" came back as "PWM (Điều chế độ rộng xung)": no room for that in a figure."""
    storage, calls = _Storage(), []
    words = {"Time (s)": "Time (s) (thời gian)", "Vmax": "Vmax (điện áp cực đại)"}

    out = asyncio.run(_translator(storage, calls, words).translate(dict(PAYLOAD)))

    assert out == PAYLOAD


def test_stacked_lines_of_one_label_are_translated_together():
    """A block diagram's "Bulk / Storage / Capacitor" came back line by line as
    "Khối lượng lớn / Lưu trữ / Tụ điện"; as one label it is one term."""
    lines = [
        FigureLabel("Bulk", (234, 92, 266, 104)),
        FigureLabel("Storage", (234, 106, 290, 118)),
        FigureLabel("Capacitor", (233, 120, 300, 132)),
        FigureLabel("Load", (630, 70, 668, 84)),
        FigureLabel("Switch", (265, 60, 312, 73)),  # above "Bulk" but far from it
    ]

    groups = group_stacked(lines)

    assert sorted(g.text for g in groups) == ["Bulk Storage Capacitor", "Load", "Switch"]
    bulk = next(g for g in groups if g.text.startswith("Bulk"))
    assert bulk.box == (233, 92, 300, 132)


def test_parallel_legend_entries_and_numbers_are_not_joined():
    """"Vitesse mécanique / Vitesse estimée" are two legend entries, and the "0.4"
    tick above "Temps (s)" is not part of the axis title."""
    lines = [
        FigureLabel("Vitesse mecanique", (200, 40, 300, 52)),
        FigureLabel("Vitesse estimée", (200, 54, 290, 66)),
        FigureLabel("0.4", (150, 290, 170, 300)),
        FigureLabel("Temps(s)", (140, 302, 200, 314)),
    ]

    assert sorted(g.text for g in group_stacked(lines)) == [
        "0.4",
        "Temps(s)",
        "Vitesse estimée",
        "Vitesse mecanique",
    ]


def test_echoes_of_the_source_are_not_drawn():
    from services.translators.figure_text import _clean_translation

    assert _clean_translation("Mode glassant", "Chế độ trượt (Mode glassant)") == "Chế độ trượt"
    assert _clean_translation("Vitessemecanique", "Vitesse mécanique") is None
    assert _clean_translation("PWM", "PWM (Điều chế độ rộng xung)") is None
    assert _clean_translation("Load", "Tải") == "Tải"

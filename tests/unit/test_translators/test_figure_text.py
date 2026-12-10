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
    """ "Vitesse mécanique / Vitesse estimée" are two legend entries, and the "0.4"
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


def _jpeg(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _word(draw, box, fill="black"):
    """Glyph-like strokes filling a box: what OCR read as one word."""
    x0, y0, x1, y1 = box
    for x in range(x0 + 1, x1 - 1, 6):
        draw.rectangle((x, y0 + 1, x + 3, y1 - 1), fill=fill)


class TestDrawnLabelsStayOffTheDrawing:
    """Reviewers saw translated labels pasted over curves, blocks and other labels,
    cut at the crop edge, or shrunk to unreadable 8 px; and the ends of the source
    words still showing next to the translation where the OCR box fell short."""

    def test_a_translation_with_no_room_keeps_the_source_label(self):
        img = Image.new("RGB", (300, 120), "white")
        draw = ImageDraw.Draw(img)
        label = FigureLabel("DUT", (130, 50, 160, 64))
        draw.rectangle((124, 44, 166, 70), outline="black", width=2)  # the DUT block
        _word(draw, label.box)
        for x in range(10, 120, 8):  # wiring on both sides
            draw.line((x, 0, x, 119), fill="black", width=2)
        for x in range(175, 300, 8):
            draw.line((x, 0, x, 119), fill="black", width=2)
        src = _jpeg(img)

        out = render_translated_figure(src, [(label, "Thiết bị cần kiểm tra")])

        assert np.abs(_pixels(out) - _pixels(src)).max() < 40  # nothing drawn over it

    def test_a_longer_translation_spills_into_blank_paper_at_a_readable_size(self):
        img = Image.new("RGB", (400, 160), "white")
        draw = ImageDraw.Draw(img)
        draw.line((0, 20, 399, 20), fill="black", width=2)  # the plot above
        label = FigureLabel("Time (s)", (170, 100, 230, 118))
        _word(draw, label.box)
        src = _jpeg(img)

        out = _pixels(render_translated_figure(src, [(label, "Thời gian lấy mẫu (giây)")]))

        ink = np.argwhere(out[30:].sum(axis=2) < 300)
        assert len(ink)
        rows = ink[:, 0]
        assert rows.max() - rows.min() >= 12  # not squeezed to a few pixels
        assert np.abs(out[:28] - _pixels(src)[:28]).max() < 40  # the plot is untouched

    def test_a_label_at_the_crop_edge_is_not_cut(self):
        img = Image.new("RGB", (300, 100), "white")
        label = FigureLabel("Load", (262, 40, 296, 56))
        _word(ImageDraw.Draw(img), label.box)

        out = _pixels(render_translated_figure(_jpeg(img), [(label, "Tải điện trở")]))

        assert (out[:, -2:].sum(axis=2) > 600).all()  # no glyph runs off the right edge
        assert (out.sum(axis=2) < 300).any()  # but the translation is drawn

    def test_glyph_ends_past_the_ocr_box_are_erased(self):
        img = Image.new("RGB", (300, 120), (250, 240, 200))  # a coloured block
        draw = ImageDraw.Draw(img)
        _word(draw, (100, 50, 200, 70))  # the word as printed
        label = FigureLabel("Quadrant mode", (100, 53, 199, 66))  # cuts the tops and last stroke
        draw.rectangle((210, 52, 222, 68), fill="black")  # the next symbol, not the label
        src = _jpeg(img)

        out = _pixels(render_translated_figure(src, [(label, "Chế độ")]))

        paper = np.array([250, 240, 200])
        # glyph tops above the box, either side of the short translation drawn in the middle
        assert np.abs(out[50:53, 100:118] - paper).max() < 40
        assert np.abs(out[50:53, 178:200] - paper).max() < 40
        assert np.abs(out[50:70, 196:200] - paper).max() < 40  # the cut-off last stroke
        assert (out[54:66, 212:220].sum(axis=2) < 150).all()  # the neighbour is kept

    def test_a_runaway_repetition_is_not_drawn(self):
        from services.translators.figure_text import _clean_translation

        looped = "ĐIỆN ÁP KÍCH " * 40
        assert _clean_translation("MAXIMUM CLAMPING VOLTAGE", looped) is None


def test_production_wiring_uses_the_figure_label_prompt(monkeypatch):
    from config.settings import settings
    from services.translators import figure_text

    monkeypatch.setattr(settings, "figure_text_translation", True)
    monkeypatch.setattr(
        "services.object_storage.get_object_storage", lambda: _Storage(), raising=False
    )

    class _T:
        target_lang = "vi"

        async def translate_labels(self, labels):
            return labels

        async def translate_cells(self, cells):
            return cells

    built = figure_text.build_figure_text_translator(_T())

    assert built.translate_cells.__name__ == "translate_labels"


def test_a_list_is_redrawn_line_by_line_at_its_left_edge():
    """A bullet list ("Initial setting of: / Current level / Heating and / cooling
    times / ...") was joined into one label and redrawn centred across the bullets."""
    lines = [
        FigureLabel("Initial setting of:", (10, 100, 120, 112)),
        FigureLabel("Current level", (30, 114, 110, 126)),
        FigureLabel("Heating and", (30, 128, 100, 140)),
        FigureLabel("cooling times", (30, 142, 112, 154)),
        FigureLabel("typical values", (30, 156, 115, 168)),
    ]

    groups = group_stacked(lines)

    assert len(groups) == 5


def test_the_letter_a_subscript_hangs_on_is_kept():
    """ "E = 0.5 · L_magnet": translating the subscript erased the L it touches."""
    img = Image.new("RGB", (200, 80), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle((60, 20, 74, 50), fill="black")  # the L, touching the subscript
    _word(draw, (74, 40, 130, 54))  # "magnet"
    label = FigureLabel("magnet", (75, 40, 130, 54))
    src = _jpeg(img)

    out = _pixels(render_translated_figure(src, [(label, "nam châm")]))

    assert (out[22:38, 62:72].sum(axis=2) < 150).all()

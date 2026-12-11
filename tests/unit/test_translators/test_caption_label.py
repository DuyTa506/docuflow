"""Figure/table captions whose label the model left in the source language
("Figure 3:", "Рис. 2", "Tableau 1") get the Vietnamese label; body text keeps
whatever the model wrote."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from services.translators.caption_label import localize_caption_labels


def _el(label, text):
    return {"page_number": 1, "sequence_order": 0, "label": label, "text_content": text}


@pytest.mark.parametrize(
    "label, text, expected",
    [
        ("figure", "Figure 1.3: khóa lý tưởng", "Hình 1.3: khóa lý tưởng"),
        ("figure", "Figure 1.1.1 Sơ đồ nguyên lý", "Hình 1.1.1 Sơ đồ nguyên lý"),
        ("image", "Fig. 4: Nguyên lý của DCCT", "Hình 4: Nguyên lý của DCCT"),
        ("figure", "**Рис. 11.20. Sơ đồ cấu trúc**", "**Hình 11.20. Sơ đồ cấu trúc**"),
        ("figure_title", "Рисунок 5 – Đặc tính", "Hình 5 – Đặc tính"),
        ("figure_title", "FIGURE 2. SƠ ĐỒ", "HÌNH 2. SƠ ĐỒ"),
        ("table_caption", "Tableau 2.1 – Thông số", "Bảng 2.1 – Thông số"),
        ("image_caption", "Таблица 3. Kết quả đo", "Bảng 3. Kết quả đo"),
        ("figure_title", "Table 4: Thông số", "Bảng 4: Thông số"),
        # Caption-shaped body unit: label, number, then ":" / "." before the caption.
        ("text", "Figure 2.25: Tiến trình dò tần số", "Hình 2.25: Tiến trình dò tần số"),
    ],
)
def test_caption_label_is_localized(label, text, expected):
    elements = [_el(label, text)]

    assert localize_caption_labels(elements) == 1
    assert elements[0]["text_content"] == expected


@pytest.mark.parametrize(
    "label, text",
    [
        ("text", "Figure 3 shows the waveform of the output voltage."),
        ("text", "Dạng sóng như trong Figure 3: điện áp ra."),
        ("text", "Tables 3 and 4 list the parameters."),
        ("sub_title", "Figures of merit"),
        ("figure", "Hình 2: Sơ đồ"),
        ("figure", "(img_content)[image_1]"),
        ("equation", "Fig. 2: x = y"),
    ],
)
def test_body_text_and_translated_labels_are_left_alone(label, text):
    elements = [_el(label, text)]

    assert localize_caption_labels(elements) == 0
    assert elements[0]["text_content"] == text


def test_table_caption_line_is_localized_but_cells_are_not():
    table = "Table 1. Thông số linh kiện\n| Figure 2 | 3 V |\n|---|---|\n| a | b |"
    elements = [_el("table", table)]

    localize_caption_labels(elements)

    assert elements[0]["text_content"] == (
        "Bảng 1. Thông số linh kiện\n| Figure 2 | 3 V |\n|---|---|\n| a | b |"
    )


def _translator(title_out):
    translator = MagicMock()
    translator.target_lang = "vi"
    translator.translate_title = AsyncMock(return_value=title_out)
    translator.translate_text = AsyncMock(return_value="Figure 3: Sơ đồ khối")
    return translator


@pytest.mark.asyncio
async def test_block_translator_localizes_captions_before_flattening():
    from services.translators.block_translator import BlockTranslator

    payloads = [
        {**_el("figure", "Figure 1: Block diagram"), "bbox": {"x1": 0, "y1": 0, "x2": 9, "y2": 9}},
        {**_el("text", "Figure 3: Block scheme"), "sequence_order": 1, "page_number": 2},
    ]

    result = await BlockTranslator(_translator("Figure 1: Sơ đồ khối")).translate_payloads(payloads)

    texts = [e["text_content"] for e in result["translated_elements"]]
    assert texts == ["Hình 1: Sơ đồ khối", "Hình 3: Sơ đồ khối"]
    assert "Figure" not in result["translated_content"]


@pytest.mark.asyncio
async def test_element_translator_localizes_captions_before_flattening():
    from services.translators.element_translator import ElementTranslator

    payloads = [_el("figure", "Fig. 1: Block diagram")]

    result = await ElementTranslator(_translator("Fig. 1: Sơ đồ khối")).translate_payloads(payloads)

    assert result["translated_elements"][0]["text_content"] == "Hình 1: Sơ đồ khối"
    assert "Fig." not in result["translated_content"]


@pytest.mark.asyncio
async def test_non_vietnamese_target_is_left_alone():
    from services.translators.element_translator import ElementTranslator

    translator = _translator("Fig. 1: Diagramme")
    translator.target_lang = "fr"

    result = await ElementTranslator(translator).translate_payloads(
        [_el("figure", "Fig. 1: Block diagram")]
    )

    assert result["translated_elements"][0]["text_content"] == "Fig. 1: Diagramme"

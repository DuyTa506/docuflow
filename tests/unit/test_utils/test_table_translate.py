"""Caption lines around a markdown table are translated with its cells."""

import pytest

from utils.table_translate import translate_table_text


async def _upper(cells):
    return [c.upper() for c in cells]


@pytest.mark.asyncio
async def test_the_caption_line_above_a_markdown_table_is_translated():
    """Applications of Power Electronics p.29: the Docling table kept its caption as the
    first line, and only the cells were translated: "Table 1. Drive signal…" stayed English."""
    text = "Table 1. Drive signal distribution.\n\n| Switch | Signal |\n|---|---|\n| S1 | 0 |"
    out = await translate_table_text(text, _upper)
    assert out.splitlines()[0] == "TABLE 1. DRIVE SIGNAL DISTRIBUTION."
    assert "| SWITCH | SIGNAL |" in out
    assert "|---|---|" in out
    assert "| S1 | 0 |" in out


@pytest.mark.asyncio
async def test_a_table_without_a_caption_is_unchanged_in_shape():
    text = "| Switch | Signal |\n|---|---|\n| S1 | 0 |"
    assert await translate_table_text(text, _upper) == "| SWITCH | SIGNAL |\n|---|---|\n| S1 | 0 |"


@pytest.mark.asyncio
async def test_text_without_a_table_is_not_handled_here():
    assert await translate_table_text("Table 1. Drive signal distribution.", _upper) is None

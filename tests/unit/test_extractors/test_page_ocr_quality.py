"""Per-page OCR quality: a blank page is told apart from one whose text OCR dropped.

Calibrated on the live empty pages: DOC_002's blank versos carry only a running
head (≈0.3 % ink on one line) while a page whose paragraph Docling dropped
(DOC_010 p.11) has ≥1 % ink over several lines.
"""

import base64
import io
import random
from unittest.mock import AsyncMock, patch

import pytest
from PIL import Image, ImageDraw

from services.extractors.ocr_extractor import (
    OCR_QUALITY_BLANK,
    OCR_QUALITY_DEGENERATE,
    OCR_QUALITY_EMPTY_TEXT,
    OCR_QUALITY_OK,
    OCR_QUALITY_RECOVERED,
    OCR_QUALITY_TEXT_LAYER,
    DegenerateOcrError,
    OcrExtractor,
    classify_page_quality,
    is_blank_page_image,
)

W, H = 1039, 1344


def _jpeg(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _words(draw, y, *, x0=80, x1=W - 80, fill=0):
    """One line of 'words': glyph-like strokes covering about a third of the line."""
    x = x0
    while x < x1:
        draw.rectangle([x, y, x + 4, y + 14], fill=fill)
        x += 16


def _white():
    return Image.new("L", (W, H), 255)


def _running_head_only():
    img = _white()
    draw = ImageDraw.Draw(img)
    _words(draw, 70, x0=80, x1=200)  # folio "xxiv"
    _words(draw, 70, x0=700, x1=960)  # "LIST OF TABLES"
    draw.line([80, 92, 960, 92], fill=0, width=1)
    return img


def _text_page(lines=30):
    img = _white()
    draw = ImageDraw.Draw(img)
    for i in range(lines):
        _words(draw, 140 + i * 36)
    return img


def _paragraph(lines=5):
    """A short bio paragraph (DOC_010 p.11): a few lines, the rest blank."""
    return _text_page(lines)


def _speckled_white():
    rnd = random.Random(7)
    img = _white()
    px = img.load()
    for _ in range(4000):
        px[rnd.randrange(W), rnd.randrange(H)] = rnd.randrange(215, 255)
    return img


def _dark_cover():
    """Uniform dark-grey decorative cover with a faint embossed pattern."""
    img = Image.new("L", (W, H), 89)
    draw = ImageDraw.Draw(img)
    for i in range(0, W, 60):
        draw.arc([i, i, i + 120, i + 120], 0, 180, fill=99, width=3)
    return img


def _photo():
    rnd = random.Random(3)
    img = Image.new("L", (W, H), 255)
    draw = ImageDraw.Draw(img)
    for _ in range(3000):
        x, y = rnd.randrange(100, W - 100), rnd.randrange(150, H - 150)
        draw.rectangle([x, y, x + 12, y + 12], fill=rnd.randrange(0, 160))
    return img


# ── Blank detector ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    "make", [_white, _running_head_only, _speckled_white, _dark_cover], ids=lambda f: f.__name__
)
def test_visually_blank_pages_are_blank(make):
    assert is_blank_page_image(_jpeg(make())) is True


@pytest.mark.parametrize("make", [_text_page, _paragraph, _photo], ids=lambda f: f.__name__)
def test_pages_with_ink_are_not_blank(make):
    assert is_blank_page_image(_jpeg(make())) is False


def test_blank_detector_takes_base64_too():
    b64 = base64.b64encode(_jpeg(_white())).decode()
    assert is_blank_page_image(b64) is True


def test_unreadable_image_is_unknown():
    assert is_blank_page_image(b"not an image") is None


def test_dark_scan_border_does_not_count_as_ink():
    img = _running_head_only()
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 25, H], fill=0)  # scanner edge shadow
    draw.rectangle([0, H - 30, W, H], fill=0)
    assert is_blank_page_image(_jpeg(img)) is True


# ── Page classifier ─────────────────────────────────────────────────


def test_ocr_text_is_ok():
    assert classify_page_quality("Chương 1", page_type="scanned") == OCR_QUALITY_OK


def test_text_layer_page_with_text_is_text_layer():
    assert classify_page_quality("Chapter 1", page_type="text") == OCR_QUALITY_TEXT_LAYER


def test_recovered_page_with_text_is_recovered():
    assert (
        classify_page_quality("Bảng 2", page_type="scanned", recovered=True)
        == OCR_QUALITY_RECOVERED
    )


def test_failed_page_is_degenerate_whatever_its_placeholder_says():
    assert (
        classify_page_quality("[Trang 4: OCR không đọc được]", page_type="ocr_failed")
        == OCR_QUALITY_DEGENERATE
    )


def test_empty_page_on_a_blank_image_is_blank():
    img = _jpeg(_running_head_only())
    assert classify_page_quality("  \n", page_type="scanned", image=img) == OCR_QUALITY_BLANK
    assert classify_page_quality("", page_type="text", image=img) == OCR_QUALITY_BLANK


def test_empty_page_with_ink_is_empty_text():
    img = _jpeg(_paragraph())
    assert classify_page_quality("", page_type="text", image=img) == OCR_QUALITY_EMPTY_TEXT
    assert (
        classify_page_quality("", page_type="scanned", recovered=True, image=img)
        == OCR_QUALITY_EMPTY_TEXT
    )


def test_empty_page_without_an_image_is_unknown():
    assert classify_page_quality("", page_type="scanned") is None
    assert classify_page_quality("", page_type="scanned", image=b"broken") is None


def test_text_page_never_decodes_its_image():
    with patch("services.extractors.ocr_extractor.is_blank_page_image") as blank:
        assert classify_page_quality("x", page_type="scanned", image=b"..") == OCR_QUALITY_OK
    blank.assert_not_called()


# ── OcrExtractor records a recovery ─────────────────────────────────


@pytest.mark.asyncio
async def test_first_try_success_is_not_recovered():
    extractor = OcrExtractor(client=object(), file_path="/tmp/x.pdf")
    with patch.object(extractor, "_extract_page_once", AsyncMock(return_value=[])):
        await extractor.extract_page(1)
    assert extractor.recovered is False


@pytest.mark.asyncio
async def test_retry_success_is_recovered():
    extractor = OcrExtractor(client=object(), file_path="/tmp/x.pdf")
    once = AsyncMock(side_effect=[DegenerateOcrError("loop"), []])
    with patch.object(extractor, "_extract_page_once", once):
        await extractor.extract_page(1)
    assert extractor.recovered is True


@pytest.mark.asyncio
async def test_band_success_is_recovered():
    extractor = OcrExtractor(client=object(), file_path="/tmp/x.pdf")
    once = AsyncMock(side_effect=[DegenerateOcrError("loop"), DegenerateOcrError("loop"), []])
    with patch.object(extractor, "_extract_page_once", once):
        await extractor.extract_page(1)
    assert extractor.recovered is True
    assert once.await_args_list[-1].kwargs["tiled"] is True


@pytest.mark.asyncio
async def test_recovered_flag_resets_between_pages():
    extractor = OcrExtractor(client=object(), file_path="/tmp/x.pdf")
    once = AsyncMock(side_effect=[DegenerateOcrError("loop"), [], []])
    with patch.object(extractor, "_extract_page_once", once):
        await extractor.extract_page(1)
        await extractor.extract_page(2)
    assert extractor.recovered is False

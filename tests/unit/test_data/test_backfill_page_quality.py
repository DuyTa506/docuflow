"""scripts/backfill_page_quality.py flags existing pages without re-OCR: text → ok /
text_layer, an empty page → blank or empty_text from its stored image, else NULL."""

import base64
import importlib.util
import io
from pathlib import Path

from PIL import Image, ImageDraw

from data.db_models import Document, Page

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "backfill_page_quality.py"


def _load():
    spec = importlib.util.spec_from_file_location("backfill_page_quality", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _jpeg(inked: bool) -> bytes:
    img = Image.new("RGB", (800, 1100), "white")
    if inked:
        draw = ImageDraw.Draw(img)
        for i in range(12):
            draw.rectangle([60, 100 + i * 40, 740, 114 + i * 40], fill="black")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


class _Storage:
    def __init__(self, objects):
        self.objects = objects
        self.reads = []

    def get_bytes(self, key):
        self.reads.append(key)
        if key not in self.objects:
            raise FileNotFoundError(key)
        return self.objects[key]


_OBJECTS = {"p/blank.jpg": _jpeg(False), "p/inked.jpg": _jpeg(True)}


def _page(doc, n, md, *, page_type="scanned", key=None, b64=None, flag=None):
    return Page(
        id=f"{doc}_{n}",
        document_id=doc,
        page_number=n,
        page_type=page_type,
        markdown_content=md,
        image_key=key,
        image_base64=b64,
        ocr_quality=flag,
    )


def _seed(session):
    session.add(Document(id="DOC_P", title="p", format="pdf", total_pages=8))
    session.add(Document(id="DOC_D", title="d", format="docx", total_pages=1))
    legacy = base64.b64encode(_jpeg(True)).decode()
    session.add_all(
        [
            _page("DOC_P", 1, "Chương 1"),
            _page("DOC_P", 2, "Abstract", page_type="text"),
            _page("DOC_P", 3, "", key="p/blank.jpg"),
            _page("DOC_P", 4, " \n", page_type="text", key="p/inked.jpg"),
            _page("DOC_P", 5, "", key="p/gone.jpg"),
            _page("DOC_P", 6, "[Trang 6: OCR không đọc được]", page_type="ocr_failed"),
            _page("DOC_P", 7, "", b64=legacy),
            _page("DOC_P", 8, "Bảng 2", flag="recovered"),
            _page("DOC_D", 1, "Mở đầu", page_type=None),
        ]
    )
    session.flush()


def _flags(session):
    return {
        (p.document_id, p.page_number): p.ocr_quality
        for p in session.query(Page).order_by(Page.document_id, Page.page_number)
    }


def test_dry_run_classifies_but_writes_nothing(test_db_session):
    _seed(test_db_session)
    storage = _Storage(_OBJECTS)

    report = _load().backfill(test_db_session, storage=storage, apply=False)

    assert report["counts"] == {
        "ok": 1,
        "text_layer": 2,
        "blank": 1,
        "empty_text": 2,
        "degenerate": 1,
        "unknown": 1,
    }
    assert report["empty_text_pages"] == {"DOC_P": [4, 7]}
    assert report["written"] == 0
    assert set(_flags(test_db_session).values()) == {None, "recovered"}


def test_apply_writes_the_flags_and_keeps_extraction_time_ones(test_db_session):
    _seed(test_db_session)

    report = _load().backfill(test_db_session, storage=_Storage(_OBJECTS), apply=True)

    assert report["written"] == 7
    assert _flags(test_db_session) == {
        ("DOC_D", 1): "text_layer",
        ("DOC_P", 1): "ok",
        ("DOC_P", 2): "text_layer",
        ("DOC_P", 3): "blank",
        ("DOC_P", 4): "empty_text",
        ("DOC_P", 5): None,
        ("DOC_P", 6): "degenerate",
        ("DOC_P", 7): "empty_text",
        ("DOC_P", 8): "recovered",
    }


def test_only_empty_pages_read_their_image(test_db_session):
    _seed(test_db_session)
    storage = _Storage(_OBJECTS)

    _load().backfill(test_db_session, storage=storage, apply=False)

    assert sorted(storage.reads) == ["p/blank.jpg", "p/gone.jpg", "p/inked.jpg"]


def test_rerun_after_apply_has_nothing_left_but_the_unknown(test_db_session):
    _seed(test_db_session)
    module = _load()
    module.backfill(test_db_session, storage=_Storage(_OBJECTS), apply=True)

    report = module.backfill(test_db_session, storage=_Storage(_OBJECTS), apply=True)

    assert report["counts"] == {"unknown": 1}
    assert report["written"] == 0

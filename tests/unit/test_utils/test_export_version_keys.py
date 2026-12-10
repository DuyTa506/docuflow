"""Exports keyed by renderer version: older versions are dead weight.

Only RENDERER_VERSION keys are ever read, yet DOC_011 kept translation layout PDFs
.v3 … .v10 (~105 MB each) and OCR facsimiles _v3/_v9 — 2.8 GB of 6.5 GB in MinIO.
"""

import pytest

from utils.storage_keys import other_version_keys, stale_export_keys

D = "documents/DOC_011"
T = f"{D}/translations/10317b44-2b5d-4c07-b70c-b9e8f7e7f8e7"

KEEP_ALWAYS = [
    f"{D}/original/book.pdf",
    f"{D}/pages/0001.jpg",
    f"{D}/crops/0001_0002.jpg",
    f"{D}/export_bg/d200_m2400_q85/p0001.jpg",
    f"{D}/content/normalized.md",
    f"{T}/cache/0a1b2c.json",
    f"{T}/units.json",
    f"{T}.docx",
    f"{T}.pdf",
    f"{D}/exports/ocr_spatial.docx",
    f"{D}/exports/digest.docx",
    f"{D}/exports/summary_SUM_001.pdf",
]


class TestStaleExportKeys:
    def test_old_versions_are_stale_current_is_not(self):
        keys = [
            f"{T}.v3.layout.pdf",
            f"{T}.v9.layout.quality.json",
            f"{T}.v10.layout.pdf",
            f"{T}.v10.layout.quality.json",
            f"{D}/exports/ocr_layout_facsimile_v3.pdf",
            f"{D}/exports/ocr_layout_facsimile_v10.pdf",
            f"{D}/exports/ocr_facsimile_v9.quality.json",
            f"{D}/exports/normalized_auto__original_reflow_v7.pdf",
        ]
        assert stale_export_keys(keys, current="v10") == [
            f"{T}.v3.layout.pdf",
            f"{T}.v9.layout.quality.json",
            f"{D}/exports/ocr_layout_facsimile_v3.pdf",
            f"{D}/exports/ocr_facsimile_v9.quality.json",
            f"{D}/exports/normalized_auto__original_reflow_v7.pdf",
        ]

    @pytest.mark.parametrize("key", KEEP_ALWAYS)
    def test_never_stale(self, key):
        assert stale_export_keys([key], current="v10") == []


class TestOtherVersionKeys:
    def test_same_export_other_versions_only(self):
        keys = [
            f"{T}.v3.layout.pdf",
            f"{T}.v9.layout.pdf",
            f"{T}.v10.layout.pdf",
            f"{T}.v9.reflow.pdf",  # another pdf mode
            f"{T}.v9.layout.quality.json",  # another kind of object
            f"{D}/translations/other-tid.v9.layout.pdf",  # another translation
        ]
        assert other_version_keys(f"{T}.v10.layout.pdf", keys) == [
            f"{T}.v3.layout.pdf",
            f"{T}.v9.layout.pdf",
        ]

    def test_ocr_export(self):
        keys = [
            f"{D}/exports/ocr_layout_facsimile_v3.pdf",
            f"{D}/exports/ocr_layout_facsimile_v10.pdf",
            f"{D}/exports/normalized_layout_facsimile_v3.pdf",
        ]
        assert other_version_keys(f"{D}/exports/ocr_layout_facsimile_v10.pdf", keys) == [
            f"{D}/exports/ocr_layout_facsimile_v3.pdf"
        ]

    @pytest.mark.parametrize("key", KEEP_ALWAYS)
    def test_unversioned_key_has_no_siblings(self, key):
        assert other_version_keys(key, KEEP_ALWAYS + [f"{T}.v3.layout.pdf"]) == []

"""Documents list by their real title once the digest has read it.

``Document.title`` is the upload's filename stem ("slyu036a"); the bibliographic
stage stores the book's own title as ``title_display`` ("Engineer's Guide to Power
Topologies (Hướng dẫn kỹ sư …)"). Lists, detail and search return it as
``display_title``. No title found means null — never the filename passed off as one.
"""

import pytest

from utils.digest_format import document_display_title

BOOK = "Engineer's Guide to Power Topologies (Hướng dẫn kỹ sư về các cấu trúc mạch công suất)"


class _Doc:
    def __init__(self, bib, title="slyu036a"):
        self.bibliographic_metadata, self.title = bib, title


def test_the_digest_title_wins():
    assert document_display_title(_Doc({"title_display": BOOK})) == BOOK


@pytest.mark.parametrize("bib", [None, {}, {"title_display": ""}, {"title_display": "  "}, "junk"])
def test_no_title_is_none_not_the_filename(bib):
    assert document_display_title(_Doc(bib)) is None


def test_a_stored_filename_fallback_is_not_a_title():
    """Digests run before this fix stored the filename stem as title_display."""
    assert document_display_title(_Doc({"title_display": "slyu036a"})) is None


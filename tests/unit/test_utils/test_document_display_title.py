"""Documents list by their real title once the digest has read it.

``Document.title`` is the upload's filename stem ("slyu036a"); the bibliographic
stage stores the book's own title as ``title_display`` ("Engineer's Guide to Power
Topologies (Hướng dẫn kỹ sư …)"). Lists, detail and search return it as
``display_title``, falling back to the filename stem until the digest has run.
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
def test_before_the_digest_the_filename_stem_stands_in(bib):
    assert document_display_title(_Doc(bib)) == "slyu036a"


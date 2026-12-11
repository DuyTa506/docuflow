"""utils.time_utils.utcnow: naive UTC without the deprecated datetime.utcnow()."""

import warnings
from datetime import datetime, timedelta, timezone

from utils.time_utils import utcnow


def test_utcnow_is_naive_utc():
    before = datetime.now(timezone.utc).replace(tzinfo=None)
    value = utcnow()
    after = datetime.now(timezone.utc).replace(tzinfo=None)
    assert value.tzinfo is None
    assert before <= value <= after


def test_utcnow_compares_with_stored_naive_values():
    stored = datetime(2026, 1, 1, 0, 0, 0)
    assert utcnow() - stored > timedelta(0)


def test_utcnow_emits_no_deprecation_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        utcnow()

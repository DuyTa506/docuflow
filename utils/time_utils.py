"""Naive-UTC clock for timestamps stored in naive ``TIMESTAMP`` columns."""

from datetime import datetime, timezone


def utcnow() -> datetime:
    """Current UTC time without tzinfo; drop-in for the deprecated ``datetime.utcnow()``."""
    return datetime.now(timezone.utc).replace(tzinfo=None)

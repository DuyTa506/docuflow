"""In-process cache of parsed page-preview sources.

A page preview of a translation (or of the normalized text) is cut from a
multi-MB blob. Decoding and parsing that blob on every page turn holds the GIL
for tens of milliseconds, which stalls every other request in the process. The
parsed split is kept here, one entry per row, checked against the row's version
stamp (its ``updated_at``) so a rewrite is picked up on the next read.

The API runs as a single process, so a module-level instance is the whole cache.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any, Callable, Hashable, Protocol, TypeVar

PREVIEW_CACHE_MAX_BYTES = 64 * 1024 * 1024


class _Sized(Protocol):
    @property
    def nbytes(self) -> int: ...


T = TypeVar("T", bound=_Sized)


class PreviewCache:
    """LRU keyed by ``ident``, valid for one ``version``, bounded by total ``nbytes``."""

    def __init__(self, max_bytes: int):
        self.max_bytes = max_bytes
        self.total_bytes = 0
        self._entries: OrderedDict[Hashable, tuple[Any, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._entries)

    def get_or_load(self, ident: Hashable, version: Any, load: Callable[[], T]) -> T:
        """Return the cached value for ``ident`` at ``version``, else ``load()`` it.

        ``version=None`` means the row has no usable stamp: load, don't cache.
        """
        if version is None:
            return load()
        with self._lock:
            entry = self._entries.get(ident)
            if entry is not None and entry[0] == version:
                self._entries.move_to_end(ident)
                return entry[1]
        value = load()  # outside the lock: parsing must not serialize other rows
        with self._lock:
            self._drop(ident)
            if value.nbytes <= self.max_bytes:
                self._entries[ident] = (version, value)
                self.total_bytes += value.nbytes
                while self.total_bytes > self.max_bytes:
                    self._drop(next(iter(self._entries)))
        return value

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.total_bytes = 0

    def _drop(self, ident: Hashable) -> None:
        entry = self._entries.pop(ident, None)
        if entry is not None:
            self.total_bytes -= entry[1].nbytes


preview_cache = PreviewCache(PREVIEW_CACHE_MAX_BYTES)

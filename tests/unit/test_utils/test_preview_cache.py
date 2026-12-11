"""Byte-bounded, version-checked cache for parsed preview sources."""

from dataclasses import dataclass
from datetime import datetime

from utils.preview_cache import PREVIEW_CACHE_MAX_BYTES, PreviewCache, preview_cache

V1 = datetime(2026, 12, 11, 9, 0, 0)
V2 = datetime(2026, 12, 11, 9, 5, 0)


@dataclass(frozen=True)
class _Blob:
    name: str
    nbytes: int


class _Loader:
    def __init__(self, value):
        self.value = value
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return self.value


class TestHitAndMiss:
    def test_second_read_of_the_same_version_skips_the_loader(self):
        cache = PreviewCache(max_bytes=1000)
        load = _Loader(_Blob("a", 10))

        first = cache.get_or_load("T1", V1, load)
        second = cache.get_or_load("T1", V1, load)

        assert first is second
        assert load.calls == 1

    def test_distinct_idents_do_not_share_entries(self):
        cache = PreviewCache(max_bytes=1000)
        a, b = _Loader(_Blob("a", 10)), _Loader(_Blob("b", 10))

        assert cache.get_or_load("T1", V1, a).name == "a"
        assert cache.get_or_load("T2", V1, b).name == "b"
        assert (a.calls, b.calls) == (1, 1)

    def test_no_version_means_no_caching(self):
        cache = PreviewCache(max_bytes=1000)
        load = _Loader(_Blob("a", 10))

        cache.get_or_load("T1", None, load)
        cache.get_or_load("T1", None, load)

        assert load.calls == 2
        assert len(cache) == 0


class TestInvalidation:
    def test_a_new_version_reloads_and_replaces_the_old_entry(self):
        cache = PreviewCache(max_bytes=1000)
        old, new = _Loader(_Blob("old", 10)), _Loader(_Blob("new", 30))

        cache.get_or_load("T1", V1, old)
        assert cache.get_or_load("T1", V2, new).name == "new"

        assert new.calls == 1
        assert len(cache) == 1
        assert cache.total_bytes == 30
        # The new version is now the cached one.
        assert cache.get_or_load("T1", V2, new).name == "new"
        assert new.calls == 1

    def test_clear_empties_the_cache(self):
        cache = PreviewCache(max_bytes=1000)
        cache.get_or_load("T1", V1, _Loader(_Blob("a", 10)))
        cache.clear()
        assert len(cache) == 0
        assert cache.total_bytes == 0


class TestByteBound:
    def test_least_recently_used_entry_is_evicted_past_the_bound(self):
        cache = PreviewCache(max_bytes=100)
        loads = {k: _Loader(_Blob(k, 40)) for k in ("a", "b", "c")}

        cache.get_or_load("a", V1, loads["a"])
        cache.get_or_load("b", V1, loads["b"])
        cache.get_or_load("a", V1, loads["a"])  # touch: b is now the oldest
        cache.get_or_load("c", V1, loads["c"])  # 120 > 100 → evict b

        assert cache.total_bytes == 80
        cache.get_or_load("a", V1, loads["a"])
        cache.get_or_load("c", V1, loads["c"])
        assert (loads["a"].calls, loads["c"].calls) == (1, 1)
        cache.get_or_load("b", V1, loads["b"])
        assert loads["b"].calls == 2

    def test_an_entry_larger_than_the_bound_is_returned_but_not_kept(self):
        cache = PreviewCache(max_bytes=100)
        cache.get_or_load("small", V1, _Loader(_Blob("s", 50)))
        huge = _Loader(_Blob("huge", 101))

        assert cache.get_or_load("huge", V1, huge).name == "huge"
        assert cache.get_or_load("huge", V1, huge).name == "huge"

        assert huge.calls == 2
        assert cache.total_bytes == 50  # the small entry survives

    def test_the_shared_instance_is_bounded_at_64_mib(self):
        assert PREVIEW_CACHE_MAX_BYTES == 64 * 1024 * 1024
        assert preview_cache.max_bytes == PREVIEW_CACHE_MAX_BYTES

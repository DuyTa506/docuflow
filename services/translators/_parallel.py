"""Shared async parallel helper for translators."""

from __future__ import annotations

import asyncio
from typing import Awaitable, Callable, List, Optional, TypeVar

T = TypeVar("T")
R = TypeVar("R")

ProgressCallback = Optional[Callable[[int, str], Awaitable[None] | None]]


async def run_parallel(
    items: List[T],
    worker: Callable[[int, T], Awaitable[R]],
    *,
    parallelism: int,
    on_progress: ProgressCallback = None,
    progress_label: str = "Mục",
) -> List[R]:
    """Run ``worker`` over ``items`` with bounded concurrency; preserve order."""
    if not items:
        return []

    sem = asyncio.Semaphore(max(1, parallelism))
    results: List[Optional[R]] = [None] * len(items)
    done = 0
    lock = asyncio.Lock()

    async def one(idx: int, item: T) -> None:
        nonlocal done
        async with sem:
            results[idx] = await worker(idx, item)
        async with lock:
            done += 1
            from services.progress_reporting import emit_current_units

            emit_current_units(
                int((done / len(items)) * 95),
                f"{progress_label} {done}/{len(items)}",
                units_done=done,
                units_total=len(items),
                unit_kind=progress_label.lower().replace(" ", "_"),
            )
            if on_progress:
                pct = int((done / len(items)) * 95)
                msg = f"{progress_label} {done}/{len(items)}"
                await _maybe_await(on_progress(pct, msg))

    tasks = [asyncio.ensure_future(one(i, item)) for i, item in enumerate(items)]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        # gather alone leaves the other items running after the first failure
        # (a deleted book kept OCRing every remaining page); stop them.
        for task in tasks:
            task.cancel()
        raise
    return results  # type: ignore[return-value]


async def _maybe_await(result):
    if result is not None and hasattr(result, "__await__"):
        await result

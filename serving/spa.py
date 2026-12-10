"""Serve the built Angular frontend from the API's own origin.

One origin is what lets `assets/env.json` hold the relative `/api/v2/` instead
of an absolute URL. An absolute one can only be right for a single caller:
`http://localhost:8022/api/v2/` serves an SSH port-forward and fails for every
colleague on the LAN, whose browser resolves `localhost` to their own machine.
A relative URL resolves against whatever host the browser used, so the same
build works through a LAN IP, a port-forward, and a later hostname or reverse
proxy without a rebuild or a per-machine config file.
"""

import gzip
import logging
import mimetypes
import os
import re
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

logger = logging.getLogger(__name__)

# Prefixes that belong to the API and must never fall through to the SPA.
# `/api` is the contract; the others are FastAPI's own and would otherwise be
# swallowed by the catch-all, because it is registered after them but matches
# anything they miss (a mistyped endpoint under a real prefix).
_API_PREFIXES = ("api/", "docs", "redoc", "openapi.json", "health")

# Angular's output hashing: `main.0123456789abcdef.js`. Such a name changes with
# its content, so the browser may keep it for a year without asking again.
_HASHED_NAME = re.compile(r"\.[0-9a-f]{16,}\.[A-Za-z0-9]+$")
_IMMUTABLE = "public, max-age=31536000, immutable"
# These keep their name across builds (env.json is edited on deploy): revalidate.
_REVALIDATE = ("index.html", "assets/env.json")
# Written by scripts/precompress_spa.py (or on demand below); preferred in this order.
_PRECOMPRESSED = (("br", ".br"), ("gzip", ".gz"))
# Compressed on first request when no fresh copy exists, so a plain `ng build`
# is served compressed without a post-build step.
_COMPRESSIBLE = {".js", ".mjs", ".css", ".html", ".json", ".svg", ".txt", ".map", ".ttf", ".eot"}
_MIN_COMPRESS_BYTES = 1024
# Edited on deploy, after the build: a compressed copy would serve the old value.
_NEVER_COMPRESS = ("assets/env.json",)


def _ensure_gzip_sibling(root: Path, file: Path) -> None:
    """Write ``<file>.gz`` if worth it and missing or stale; never raises.

    Written to a temp name and renamed, so a concurrent request sees either no
    copy or a complete one. A read-only build just stays uncompressed.
    """
    if file.suffix.lower() not in _COMPRESSIBLE:
        return
    if file.relative_to(root).as_posix() in _NEVER_COMPRESS:
        return
    try:
        stat = file.stat()
        if stat.st_size < _MIN_COMPRESS_BYTES:
            return
        target = file.with_name(file.name + ".gz")
        if target.is_file() and target.stat().st_mtime >= stat.st_mtime:
            return
        data = gzip.compress(file.read_bytes(), compresslevel=9, mtime=0)
        if len(data) >= stat.st_size:
            return
        tmp = file.with_name(f".{file.name}.{os.getpid()}.gz.tmp")
        tmp.write_bytes(data)
        # Stamp the copy with its source's mtime, so freshness never depends on clocks.
        os.utime(tmp, (stat.st_atime, stat.st_mtime))
        try:
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
    except OSError as exc:
        logger.debug("Could not precompress %s: %s", file, exc)


def default_dist_dir() -> Path:
    """Where the build lands, overridable for a deployment that moves it."""
    override = os.getenv("DOCUFLOW_FRONTEND_DIST")
    if override:
        return Path(override)
    return Path(__file__).resolve().parent.parent / "Fe-Library" / "dist"


def _resolve_within(root: Path, relative: str) -> Path | None:
    """Resolve `relative` under `root`, or None if it escapes or is missing.

    Resolving before comparing is the point: `assets/../../secret` only shows
    itself as an escape once the `..` segments are collapsed, and symlinks
    inside the build could otherwise point anywhere on disk.
    """
    try:
        candidate = (root / relative).resolve()
    except (OSError, ValueError):
        return None
    if not candidate.is_file():
        return None
    if candidate != root and root not in candidate.parents:
        return None
    return candidate


def _accepted_encodings(header: str) -> set[str]:
    accepted = set()
    for part in header.split(","):
        token, _, params = part.strip().partition(";")
        q = re.search(r"q=([0-9.]+)", params)
        try:
            refused = q is not None and float(q.group(1)) == 0
        except ValueError:
            refused = False
        if token and not refused:
            accepted.add(token.strip().lower())
    return accepted


def _file_response(root: Path, file: Path, request: Request) -> FileResponse:
    """``file`` with its cache policy, or its fresh precompressed sibling if accepted.

    No blanket compression middleware: it would break the PDF Range responses.
    A sibling older than its source (rebuilt, or env.json edited) is never used.
    """
    relative = file.relative_to(root).as_posix()
    headers: dict[str, str] = {}
    if _HASHED_NAME.search(file.name):
        headers["Cache-Control"] = _IMMUTABLE
    elif relative in _REVALIDATE:
        headers["Cache-Control"] = "no-cache"

    if "range" not in request.headers and "gzip" in _accepted_encodings(
        request.headers.get("accept-encoding", "")
    ):
        _ensure_gzip_sibling(root, file)

    mtime = file.stat().st_mtime
    fresh = []
    for encoding, suffix in _PRECOMPRESSED:
        sibling = file.with_name(file.name + suffix)
        if sibling.is_file() and sibling.stat().st_mtime >= mtime:
            fresh.append((encoding, sibling))
    if not fresh:
        return FileResponse(file, headers=headers)

    headers["Vary"] = "Accept-Encoding"
    if "range" not in request.headers:
        accepted = _accepted_encodings(request.headers.get("accept-encoding", ""))
        for encoding, sibling in fresh:
            if encoding in accepted:
                media_type = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
                headers["Content-Encoding"] = encoding
                return FileResponse(sibling, media_type=media_type, headers=headers)
    return FileResponse(file, headers=headers)


def mount_spa(app: FastAPI, dist_dir: Path | None = None) -> bool:
    """Serve `dist_dir` for every path the API itself does not handle.

    Returns whether anything was mounted. A missing build is normal — the API
    is developed and deployed without one — so it logs and carries on rather
    than failing to start.
    """
    dist_dir = Path(dist_dir) if dist_dir is not None else default_dist_dir()
    try:
        root = dist_dir.resolve()
    except (OSError, ValueError):
        root = dist_dir
    index = root / "index.html"

    if not index.is_file():
        logger.info(
            "No frontend build at %s — API only. Build it with `ng build` or set "
            "DOCUFLOW_FRONTEND_DIST.",
            dist_dir,
        )
        return False

    # Registered last and matching everything, so every real route added before
    # it still wins. Angular does its own routing, hence a real page (not a
    # 404) for any path that is not a file in the build.
    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str, request: Request):
        if full_path.startswith(_API_PREFIXES):
            raise HTTPException(status_code=404, detail="Not found")

        file = _resolve_within(root, full_path)
        return _file_response(root, file if file is not None else index, request)

    logger.info("Serving frontend from %s", root)
    return True

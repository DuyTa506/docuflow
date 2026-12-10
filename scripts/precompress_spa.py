"""Write precompressed copies of the built frontend for serving/spa.py.

serving/spa.py sends ``<file>.br`` (or ``<file>.gz``) with ``Content-Encoding``
when the browser accepts it and the copy is at least as new as the file. There
is no compression middleware, because it would break PDF Range responses, so
the bundles are compressed here once per build.

Optional: serving/spa.py already writes a ``.gz`` copy on the first request
for a file. Run this after ``ng build`` to warm every copy up front, or to get
brotli; re-running only rewrites copies older than their source:

    python scripts/precompress_spa.py                  # Fe-Library/dist
    python scripts/precompress_spa.py path/to/dist

Brotli (``.br``) when the ``brotli`` package is installed, gzip (``.gz``) otherwise.
"""

import argparse
import gzip
import sys
from pathlib import Path

try:
    import brotli
except ImportError:  # optional: gzip is the fallback
    brotli = None

_TEXT_SUFFIXES = {
    ".js",
    ".mjs",
    ".css",
    ".html",
    ".json",
    ".svg",
    ".txt",
    ".map",
    ".ttf",
    ".eot",
    ".ico",
}
_MIN_BYTES = 1024
# Edited on deploy, after the build: a compressed copy would serve the old value.
_SKIP = {"assets/env.json"}


def _encode(data: bytes) -> bytes:
    if brotli is not None:
        return brotli.compress(data, quality=11)
    return gzip.compress(data, compresslevel=9, mtime=0)


def precompress(dist: Path) -> int:
    """Write missing or stale copies under ``dist``; returns how many were written."""
    written = 0
    for path in sorted(dist.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in _TEXT_SUFFIXES:
            continue
        if path.relative_to(dist).as_posix() in _SKIP:
            continue
        size = path.stat().st_size
        if size < _MIN_BYTES:
            continue
        suffix = ".br" if brotli is not None else ".gz"
        target = path.with_name(path.name + suffix)
        if target.is_file() and target.stat().st_mtime >= path.stat().st_mtime:
            continue
        data = _encode(path.read_bytes())
        if len(data) >= size:
            continue
        target.write_bytes(data)
        written += 1
    return written


def main() -> int:
    default = Path(__file__).resolve().parent.parent / "Fe-Library" / "dist"
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dist", nargs="?", type=Path, default=default)
    args = parser.parse_args()
    if not (args.dist / "index.html").is_file():
        print(f"No frontend build at {args.dist}", file=sys.stderr)
        return 1
    written = precompress(args.dist)
    kind = "brotli" if brotli is not None else "gzip"
    print(f"{written} file(s) precompressed ({kind}) under {args.dist}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

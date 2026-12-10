"""scripts/precompress_spa.py: write .br/.gz next to the built frontend files."""

import gzip
import importlib.util
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def script():
    spec = importlib.util.spec_from_file_location(
        "precompress_spa", ROOT / "scripts" / "precompress_spa.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def dist(tmp_path: Path) -> Path:
    root = tmp_path / "dist"
    (root / "assets").mkdir(parents=True)
    (root / "main.0123456789abcdef.js").write_text("console.log('x');" * 200)
    (root / "index.html").write_text("<html>" + "x" * 2000 + "</html>")
    (root / "tiny.0123456789abcdef.css").write_text("a{}")
    (root / "font.0123456789abcdef.woff2").write_bytes(os.urandom(4000))
    (root / "assets" / "env.json").write_text('{"apiUrl": "/api/v2/"}' + " " * 2000)
    return root


def test_compresses_text_bundles_with_gzip_without_brotli(script, dist, monkeypatch):
    monkeypatch.setattr(script, "brotli", None)

    script.precompress(dist)

    bundle = dist / "main.0123456789abcdef.js"
    assert gzip.decompress((dist / (bundle.name + ".gz")).read_bytes()) == bundle.read_bytes()
    assert (dist / "index.html.gz").is_file()


def test_skips_small_already_compressed_and_deploy_edited_files(script, dist, monkeypatch):
    monkeypatch.setattr(script, "brotli", None)

    script.precompress(dist)

    assert not (dist / "tiny.0123456789abcdef.css.gz").exists()
    assert not (dist / "font.0123456789abcdef.woff2.gz").exists()
    # env.json is edited on deploy; a compressed copy would go stale.
    assert not (dist / "assets" / "env.json.gz").exists()


def test_rerunning_is_idempotent_and_refreshes_stale_copies(script, dist, monkeypatch):
    monkeypatch.setattr(script, "brotli", None)
    first = script.precompress(dist)
    assert first > 0

    assert script.precompress(dist) == 0  # nothing new to write

    bundle = dist / "main.0123456789abcdef.js"
    bundle.write_text("changed" * 300)
    os.utime(bundle, (bundle.stat().st_mtime + 10,) * 2)
    assert script.precompress(dist) == 1
    assert gzip.decompress((dist / (bundle.name + ".gz")).read_bytes()) == bundle.read_bytes()
    assert not (dist / (bundle.name + ".gz.gz")).exists()


def test_uses_brotli_when_installed(script, dist, monkeypatch):
    class _FakeBrotli:
        @staticmethod
        def compress(data, quality=11):
            return b"BR" + data[:10]

    monkeypatch.setattr(script, "brotli", _FakeBrotli)

    script.precompress(dist)

    assert (dist / "main.0123456789abcdef.js.br").read_bytes().startswith(b"BR")
    assert not (dist / "main.0123456789abcdef.js.gz").exists()

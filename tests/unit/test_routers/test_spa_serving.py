"""The API serves the built frontend, so both live on one origin.

The frontend used to be served separately on :4200 and reach the API through
an absolute `apiUrl` baked into `assets/env.json`. That URL can only ever be
right for one caller: `http://localhost:8022/api/v2/` works for an SSH
port-forward and fails for every colleague on the LAN, whose browser resolves
`localhost` to their own machine — which is exactly the ten blank red toasts
reported on 2026-08-12.

Serving both from one origin lets `apiUrl` become the relative `/api/v2/`,
which resolves against whatever host the browser actually used. One build then
works through a LAN IP, a port-forward, and a future hostname or reverse proxy
with no per-machine configuration.

The catch-all that makes client-side routing work is the risk here: it must
never swallow an API path (a mistyped endpoint has to stay a JSON 404, not
become an HTML page) and must never serve a file from outside the build.
"""

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


@pytest.fixture
def dist(tmp_path: Path) -> Path:
    """A minimal Angular build: index, a hashed bundle, an asset."""
    root = tmp_path / "dist"
    (root / "assets").mkdir(parents=True)
    (root / "index.html").write_text("<html><base href='/'>SPA</html>")
    (root / "main.abc123.js").write_text("console.log(1)")
    (root / "assets" / "env.json").write_text('{"apiUrl": "/api/v2/"}')
    (tmp_path / "secret.txt").write_text("NOT PART OF THE BUILD")
    return root


@pytest.fixture
def client(dist: Path) -> TestClient:
    from serving.spa import mount_spa

    app = FastAPI()

    @app.get("/api/v2/ping")
    async def ping():
        return {"ok": True}

    mount_spa(app, dist)
    return TestClient(app)


class TestTheAppIsServed:
    def test_root_returns_the_spa(self, client):
        resp = client.get("/")

        assert resp.status_code == 200
        assert "SPA" in resp.text
        assert resp.headers["content-type"].startswith("text/html")

    def test_a_client_route_returns_the_spa_not_404(self, client):
        """`/document` exists only in the Angular router. A hard refresh on it
        has to reach index.html or the app 404s on its own pages."""
        resp = client.get("/document")

        assert resp.status_code == 200
        assert "SPA" in resp.text

    def test_hashed_bundles_are_served_from_the_build_root(self, client):
        resp = client.get("/main.abc123.js")

        assert resp.status_code == 200
        assert resp.text == "console.log(1)"

    def test_assets_are_served(self, client):
        resp = client.get("/assets/env.json")

        assert resp.status_code == 200
        assert resp.json()["apiUrl"] == "/api/v2/"


class TestTheApiStillWins:
    def test_an_api_route_is_not_shadowed(self, client):
        resp = client.get("/api/v2/ping")

        assert resp.json() == {"ok": True}

    def test_an_unknown_api_path_stays_a_json_404(self, client):
        """The whole point of the guard: a typo in an endpoint must not come
        back as 200 text/html, which is unreadable to any HTTP client and
        turns a clear 404 into a mystery."""
        resp = client.get("/api/v2/does-not-exist")

        assert resp.status_code == 404
        assert not resp.headers["content-type"].startswith("text/html")

    @pytest.mark.parametrize("path", ["/docs", "/openapi.json"])
    def test_the_api_docs_still_work(self, dist, path):
        from serving.spa import mount_spa

        app = FastAPI()
        mount_spa(app, dist)

        assert TestClient(app).get(path).status_code == 200


class TestItCannotServeWhatIsNotInTheBuild:
    @pytest.mark.parametrize(
        "path",
        ["/../secret.txt", "/..%2fsecret.txt", "/assets/../../secret.txt"],
    )
    def test_traversal_never_escapes_the_build_directory(self, client, path):
        resp = client.get(path)

        assert "NOT PART OF THE BUILD" not in resp.text


class TestWithoutABuild:
    def test_a_missing_dist_leaves_the_api_working(self, tmp_path):
        """Developers run the API without building the frontend; that must
        start, not crash, and must not pretend to serve a page."""
        from serving.spa import mount_spa

        app = FastAPI()

        @app.get("/api/v2/ping")
        async def ping():
            return {"ok": True}

        mount_spa(app, tmp_path / "nope")
        client = TestClient(app)

        assert client.get("/api/v2/ping").json() == {"ok": True}
        assert client.get("/").status_code == 404


# ── Caching and precompressed bundles ─────────────────────────────────

HASHED = "main.0123456789abcdef.js"
IMMUTABLE = "public, max-age=31536000, immutable"


@pytest.fixture
def built(tmp_path: Path) -> Path:
    """A build after `ng build` + scripts/precompress_spa.py."""
    import gzip
    import os

    root = tmp_path / "dist"
    (root / "assets").mkdir(parents=True)
    (root / "index.html").write_text("<html>SPA</html>")
    (root / "assets" / "env.json").write_text('{"apiUrl": "/api/v2/"}')
    (root / "favicon.ico").write_bytes(b"ico")
    bundle = root / HASHED
    bundle.write_text("console.log('bundle')" * 50)
    (root / (HASHED + ".gz")).write_bytes(gzip.compress(bundle.read_bytes()))
    (root / (HASHED + ".br")).write_bytes(b"BROTLI-BYTES")
    stale = root / "styles.fedcba9876543210.css"
    stale.write_text("body{}")
    (root / "styles.fedcba9876543210.css.gz").write_bytes(gzip.compress(b"OLD"))
    # The source changed after it was compressed: the .gz must not be served.
    os.utime(stale, (stale.stat().st_mtime + 100,) * 2)
    return root


@pytest.fixture
def built_client(built: Path) -> TestClient:
    from serving.spa import mount_spa

    app = FastAPI()
    mount_spa(app, built)
    return TestClient(app)


class TestCaching:
    def test_hashed_bundles_are_cached_for_a_year(self, built_client):
        resp = built_client.get(f"/{HASHED}", headers={"Accept-Encoding": "identity"})

        assert resp.status_code == 200
        assert resp.headers["cache-control"] == IMMUTABLE

    @pytest.mark.parametrize("path", ["/", "/index.html", "/some/client/route"])
    def test_the_index_is_always_revalidated(self, built_client, path):
        resp = built_client.get(path)

        assert "SPA" in resp.text
        assert resp.headers["cache-control"] == "no-cache"

    def test_env_json_is_always_revalidated(self, built_client):
        resp = built_client.get("/assets/env.json")

        assert resp.headers["cache-control"] == "no-cache"

    def test_an_unhashed_file_is_not_marked_immutable(self, built_client):
        resp = built_client.get("/favicon.ico")

        assert resp.status_code == 200
        assert "immutable" not in resp.headers.get("cache-control", "")


class TestPrecompressed:
    def test_brotli_is_preferred_when_accepted(self, built_client):
        resp = built_client.get(f"/{HASHED}", headers={"Accept-Encoding": "gzip, br"})

        assert resp.headers["content-encoding"] == "br"
        assert resp.headers["vary"] == "Accept-Encoding"
        assert resp.headers["content-type"].startswith(
            ("application/javascript", "text/javascript")
        )
        assert resp.headers["cache-control"] == IMMUTABLE

    def test_gzip_when_brotli_is_not_accepted(self, built_client):
        resp = built_client.get(f"/{HASHED}", headers={"Accept-Encoding": "gzip"})

        assert resp.headers["content-encoding"] == "gzip"
        assert resp.text == "console.log('bundle')" * 50  # the client inflates it

    def test_a_refused_encoding_is_not_used(self, built_client):
        resp = built_client.get(f"/{HASHED}", headers={"Accept-Encoding": "br;q=0, gzip"})

        assert resp.headers["content-encoding"] == "gzip"

    def test_plain_file_without_accept_encoding(self, built_client):
        resp = built_client.get(f"/{HASHED}", headers={"Accept-Encoding": "identity"})

        assert "content-encoding" not in resp.headers
        assert resp.headers["vary"] == "Accept-Encoding"
        assert resp.text == "console.log('bundle')" * 50

    def test_a_stale_sibling_is_ignored(self, built_client):
        resp = built_client.get("/styles.fedcba9876543210.css", headers={"Accept-Encoding": "gzip"})

        assert "content-encoding" not in resp.headers
        assert resp.text == "body{}"

    def test_a_range_request_gets_the_plain_file(self, built_client):
        resp = built_client.get(
            f"/{HASHED}", headers={"Accept-Encoding": "gzip", "Range": "bytes=0-6"}
        )

        assert "content-encoding" not in resp.headers
        assert resp.status_code == 206
        assert resp.content == b"console"


@pytest.fixture
def fresh_build(tmp_path: Path) -> Path:
    """A build straight out of `ng build`: nothing precompressed yet."""
    root = tmp_path / "dist"
    (root / "assets").mkdir(parents=True)
    (root / "index.html").write_text("<html>SPA</html>" * 200)
    (root / "assets" / "env.json").write_text('{"apiUrl": "/api/v2/"}' + " " * 2000)
    (root / HASHED).write_text("console.log('bundle')" * 200)
    (root / "logo.png").write_bytes(b"\x89PNG" + b"\x00" * 4000)
    return root


@pytest.fixture
def fresh_client(fresh_build: Path) -> TestClient:
    from serving.spa import mount_spa

    app = FastAPI()
    mount_spa(app, fresh_build)
    return TestClient(app)


class TestCompressedByDefault:
    """No post-build step is needed: the first request writes the .gz copy."""

    def test_a_fresh_bundle_is_served_gzip(self, fresh_client, fresh_build):
        resp = fresh_client.get(f"/{HASHED}", headers={"Accept-Encoding": "gzip"})

        assert resp.headers["content-encoding"] == "gzip"
        assert resp.headers["vary"] == "Accept-Encoding"
        assert resp.text == "console.log('bundle')" * 200
        assert (fresh_build / (HASHED + ".gz")).is_file()

    def test_the_index_is_compressed_too(self, fresh_client):
        resp = fresh_client.get("/", headers={"Accept-Encoding": "gzip"})

        assert resp.headers["content-encoding"] == "gzip"
        assert resp.headers["cache-control"] == "no-cache"

    def test_a_rebuilt_file_gets_a_new_copy(self, fresh_client, fresh_build):
        import os

        fresh_client.get(f"/{HASHED}", headers={"Accept-Encoding": "gzip"})
        bundle = fresh_build / HASHED
        bundle.write_text("console.log('rebuilt')" * 200)
        os.utime(bundle, (bundle.stat().st_mtime + 100,) * 2)

        resp = fresh_client.get(f"/{HASHED}", headers={"Accept-Encoding": "gzip"})

        assert resp.headers["content-encoding"] == "gzip"
        assert resp.text == "console.log('rebuilt')" * 200

    def test_env_json_is_never_compressed(self, fresh_client, fresh_build):
        resp = fresh_client.get("/assets/env.json", headers={"Accept-Encoding": "gzip"})

        assert "content-encoding" not in resp.headers
        assert not (fresh_build / "assets" / "env.json.gz").exists()

    def test_binary_images_are_left_alone(self, fresh_client, fresh_build):
        resp = fresh_client.get("/logo.png", headers={"Accept-Encoding": "gzip"})

        assert "content-encoding" not in resp.headers
        assert not (fresh_build / "logo.png.gz").exists()

    def test_an_unwritable_build_still_serves_the_plain_file(
        self, fresh_client, fresh_build, monkeypatch
    ):
        import serving.spa as spa

        def refuse(*_a, **_k):
            raise PermissionError("read-only dist")

        monkeypatch.setattr(spa.os, "replace", refuse)
        resp = fresh_client.get(f"/{HASHED}", headers={"Accept-Encoding": "gzip"})

        assert resp.status_code == 200
        assert "content-encoding" not in resp.headers
        assert resp.text == "console.log('bundle')" * 200

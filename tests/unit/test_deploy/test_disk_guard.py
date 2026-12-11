"""deploy/disk-guard.sh: reclaim NVMe space only when free space runs low."""

import os
import subprocess
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "deploy" / "disk-guard.sh"


def _stub(bindir: Path, name: str, body: str = "") -> None:
    path = bindir / name
    path.write_text(f'#!/bin/bash\necho "{name} $*" >> "$STUB_LOG"\n{body}\n')
    path.chmod(0o755)


@pytest.fixture
def guard(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    tmpdir = tmp_path / "tmp"
    tmpdir.mkdir()
    free_file = tmp_path / "free"
    log = tmp_path / "calls.log"
    log.touch()
    # df prints the free GB held in $FAKE_FREE_FILE, like `df -BG --output=avail`.
    _stub(bindir, "df", 'echo " Avail"; echo " $(cat "$FAKE_FREE_FILE")G"')
    # The archive frees space: after it runs, report $FREE_AFTER_ARCHIVE.
    _stub(bindir, "python", 'echo "$FREE_AFTER_ARCHIVE" > "$FAKE_FREE_FILE"')
    for name in ("uv", "conda", "docker"):
        _stub(bindir, name)

    def run(free_gb: int, after_archive: int | None = None):
        free_file.write_text(str(free_gb))
        env = {
            **os.environ,
            "PATH": f"{bindir}:{os.environ['PATH']}",
            "STUB_LOG": str(log),
            "FAKE_FREE_FILE": str(free_file),
            "FREE_AFTER_ARCHIVE": str(after_archive if after_archive is not None else free_gb),
            "DISK_GUARD_MIN_FREE_GB": "30",
            "DISK_GUARD_TMP": str(tmpdir),
            "DISK_GUARD_PYTHON": str(bindir / "python"),
        }
        proc = subprocess.run(
            ["bash", str(SCRIPT)], env=env, capture_output=True, text=True, timeout=30
        )
        return proc, log.read_text().splitlines()

    return run, tmpdir


def test_enough_space_touches_nothing(guard):
    run, _ = guard
    proc, calls = run(free_gb=80)
    assert proc.returncode == 0, proc.stderr
    assert [c for c in calls if not c.startswith("df")] == []


def test_low_space_archives_idle_documents_sooner_and_prunes_caches(guard):
    run, _ = guard
    proc, calls = run(free_gb=12, after_archive=45)
    assert proc.returncode == 0, proc.stderr
    archive = [c for c in calls if c.startswith("python")]
    assert len(archive) == 1
    assert archive[0].endswith("scripts/archive_cache.py --days 3")
    assert any(c.startswith("uv cache prune") for c in calls)
    assert any(c.startswith("docker builder prune") for c in calls)
    assert any(c.startswith("conda clean") for c in calls)
    assert "<4>" not in proc.stdout


def test_low_space_removes_only_stale_leaked_temp_files(guard):
    run, tmpdir = guard
    stale = tmpdir / "tmpab12cd.pdf"
    fresh = tmpdir / "tmpzz99yy.pdf"
    other = tmpdir / "keep-me.pdf"
    for f in (stale, fresh, other):
        f.write_bytes(b"x")
    two_days_ago = time.time() - 2 * 86400
    os.utime(stale, (two_days_ago, two_days_ago))
    os.utime(other, (two_days_ago, two_days_ago))

    run(free_gb=12, after_archive=45)

    assert not stale.exists()
    assert fresh.exists()
    assert other.exists()


def test_still_low_after_reclaiming_logs_a_warning(guard):
    run, _ = guard
    proc, _ = run(free_gb=12, after_archive=15)
    assert proc.returncode == 0
    assert any(line.startswith("<4>") for line in proc.stdout.splitlines())

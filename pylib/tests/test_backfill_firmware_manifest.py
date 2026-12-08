"""util/backfill_firmware_manifest.py: which manifest an old repository gets.

The script attaches a manifest only to a repository whose files are the files
of one firmware directory, byte for byte. Anything looser would let a
manifest describe code it was not written for.
"""
import hashlib
import importlib.util
import io
from pathlib import Path
from zipfile import ZipFile

import pytest

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "backfill_firmware_manifest", REPO / "util" / "backfill_firmware_manifest.py")
backfill = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(backfill)


def _zip(directory: Path, skip=(), change=None) -> bytes:
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        for f in sorted(directory.iterdir()):
            if f.is_file() and f.name != backfill.MANIFEST_FILE and f.name not in skip:
                data = f.read_bytes()
                if change == f.name:
                    data += b"\n// edited\n"
                archive.writestr(f.name, data)
    return buffer.getvalue()


@pytest.fixture(scope="module")
def known():
    return backfill.known_firmware()


def test_every_shipped_firmware_is_known(known):
    assert set(known) == {"rpl-udp-csma", "rpl-udp-tsch", "rpl-udp-csma-v2", "rpl-udp-tsch-v2"}
    assert all(backfill.MANIFEST_FILE not in files for files in known.values())


@pytest.mark.parametrize("directory", ["rpl-udp-csma", "rpl-udp-tsch", "rpl-udp-csma-v2",
                                       "rpl-udp-tsch-v2"])
def test_an_upload_of_a_directory_matches_it(known, directory):
    repository = backfill.digests_of_zip(_zip(REPO / "firmware" / directory))
    assert backfill.match(repository, known) == (directory, "identical files")


def test_the_v1_digests_are_the_pinned_ones(known):
    """What the snapshots of the finished experiments recorded."""
    from pylib.tests.test_firmware_v2 import V1_DIGESTS
    for rel, digest in V1_DIGESTS.items():
        directory, name = rel.split("/")
        assert known[directory][name] == digest


def test_a_changed_file_matches_nothing_and_says_where(known):
    data = _zip(REPO / "firmware" / "rpl-udp-csma-v2", change="project-conf.h")
    directory, why = backfill.match(backfill.digests_of_zip(data), known)
    assert directory is None
    assert why == "closest is rpl-udp-csma-v2, which differs in: project-conf.h"


def test_an_ignored_file_is_left_out_of_the_comparison(known):
    data = _zip(REPO / "firmware" / "rpl-udp-csma-v2", change="project-conf.h")
    assert backfill.match(backfill.digests_of_zip(data), known, ["project-conf.h"])[0] == (
        "rpl-udp-csma-v2")


def test_a_missing_file_is_a_difference(known):
    data = _zip(REPO / "firmware" / "rpl-udp-tsch", skip={"Makefile"})
    directory, why = backfill.match(backfill.digests_of_zip(data), known)
    assert directory is None and why.endswith("differs in: Makefile")


def test_an_extra_file_is_a_difference(known):
    repository = dict(known["rpl-udp-csma"], **{"notes.txt": hashlib.sha256(b"x").hexdigest()})
    assert backfill.match(repository, known)[0] is None


def test_a_repository_identical_to_two_directories_is_not_guessed():
    files = {"root.c": "a"}
    directory, why = backfill.match(files, {"x": files, "y": files})
    assert directory is None and why == "identical to several directories (x, y)"


class _Response:
    def __init__(self, payload=None, content=b""):
        self._payload, self.content = payload, content

    def json(self):
        return self._payload

    def raise_for_status(self):
        pass


class _Session:
    """GET /sources lists two old repositories: one uploaded from v2, one unknown."""

    def __init__(self):
        self.posted = []
        self.archives = {
            "a": _zip(REPO / "firmware" / "rpl-udp-tsch-v2"),
            "b": _zip(REPO / "firmware" / "rpl-udp-tsch-v2", change="root.c"),
        }

    def get(self, url, timeout=None):
        if url.endswith("/sources/"):
            return _Response([
                {"id": "a", "name": "rpl-udp-tsch-v2", "source_files": [{"file_name": "root.c"}]},
                {"id": "b", "name": "mine", "source_files": [{"file_name": "root.c"}]},
                {"id": "c", "name": "done", "manifest": {"mac": "csma"},
                 "source_files": [{"file_name": "simlab-metrics.json"}]},
            ])
        if url.endswith("/download"):
            return _Response(content=self.archives[url.split("/")[-2]])
        return _Response({"manifest": {"mac": "tsch"}})

    def post(self, url, files=None, timeout=None):
        self.posted.append((url, files["files"][0], files["files"][1]))
        return _Response(True)


@pytest.fixture
def session(monkeypatch):
    fake = _Session()
    monkeypatch.setattr(backfill, "_session", lambda: (fake, "https://x/api/v1/sources"))
    return fake


def test_a_dry_run_uploads_nothing(session, capsys):
    assert backfill.main([]) == 0
    assert session.posted == []
    out = capsys.readouterr().out
    assert "[would] rpl-udp-tsch-v2 (a): firmware/rpl-udp-tsch-v2" in out
    assert "[none] mine (b): closest is rpl-udp-tsch-v2, which differs in: root.c" in out
    assert "[has ] done (c): manifest valid" in out


def test_apply_uploads_the_manifest_of_the_matched_directory_only(session):
    assert backfill.main(["--apply"]) == 0
    assert len(session.posted) == 1
    url, name, data = session.posted[0]
    assert url == "https://x/api/v1/sources/a/files"
    assert name == "simlab-metrics.json"
    assert data == (REPO / "firmware" / "rpl-udp-tsch-v2" / "simlab-metrics.json").read_bytes()

#!/usr/bin/env python3
"""Give the source repositories registered before the manifests their manifest.

SimLab offers a firmware only through its ``simlab-metrics.json``
(docs/markdown/FIRMWARE_MANIFEST.md). Repositories uploaded before that have
none, so they would disappear from every choice. This script finds, for each
of them, the directory of ``firmware/`` it was uploaded from, and adds that
directory's manifest to it through the API, which validates and stores it.

A repository is matched only when every one of its files is, byte for byte,
the file of the same name in one directory, and it has no other file. A
repository that matches nothing is reported and left alone: a manifest is a
claim about what the code prints, and guessing it would bring back the quiet
NaN objectives the manifests exist to prevent.

``--ignore NAME`` leaves a file out of the comparison, for a repository known
to differ only there (for instance a project-conf.h uploaded before a
setting changed). Use it only when that file cannot change what the root
prints.

Dry run by default; ``--apply`` uploads. Same API settings as
firmware/upload-firmware.py: SIMLAB_API_BASE, SIMLAB_API_KEY,
SIMLAB_CA_BUNDLE / SIMLAB_TLS_VERIFY.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import os
import sys
from pathlib import Path
from typing import Iterable, Optional
from zipfile import ZipFile

REPO = Path(__file__).resolve().parents[1]
FIRMWARE_DIR = REPO / "firmware"
MANIFEST_FILE = "simlab-metrics.json"


# ── What is compared (pure, tested in pylib/tests/test_backfill_firmware_manifest.py)

def digests_of_directory(directory: Path) -> dict[str, str]:
    """sha256 of every file of a firmware directory, the manifest left out."""
    return {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(directory.iterdir())
        if f.is_file() and f.name != MANIFEST_FILE
    }


def known_firmware(root: Path = FIRMWARE_DIR) -> dict[str, dict[str, str]]:
    """Each directory of firmware/ that has a manifest, with its file digests."""
    return {
        d.name: digests_of_directory(d)
        for d in sorted(root.iterdir())
        if d.is_dir() and (d / MANIFEST_FILE).is_file()
    }


def digests_of_zip(data: bytes) -> dict[str, str]:
    """sha256 of every file in a repository's ZIP, as GET /sources/{id}/download gives it."""
    with ZipFile(io.BytesIO(data)) as archive:
        return {
            name: hashlib.sha256(archive.read(name)).hexdigest()
            for name in archive.namelist()
        }


def match(
    repository: dict[str, str],
    known: dict[str, dict[str, str]],
    ignore: Iterable[str] = (),
) -> tuple[Optional[str], str]:
    """The directory a repository was uploaded from, or None, and why.

    ``repository`` and each entry of ``known`` map file name to sha256.
    """
    ignored = set(ignore)

    def kept(files: dict[str, str]) -> dict[str, str]:
        return {k: v for k, v in files.items() if k not in ignored}

    mine = kept(repository)
    exact = [name for name, files in known.items() if kept(files) == mine]
    if len(exact) == 1:
        return exact[0], "identical files"
    if len(exact) > 1:
        return None, f"identical to several directories ({', '.join(exact)})"

    closest, differing = None, None
    for name, files in known.items():
        theirs = kept(files)
        diff = sorted(k for k in set(mine) | set(theirs) if mine.get(k) != theirs.get(k))
        if differing is None or len(diff) < len(differing):
            closest, differing = name, diff
    if closest is None:
        return None, "no firmware directory has a manifest"
    return None, f"closest is {closest}, which differs in: {', '.join(differing)}"


# ── The API ─────────────────────────────────────────────────────────────────

def _session():
    import requests

    api = os.getenv("SIMLAB_API_BASE", "https://localhost/api/v1")
    ca = REPO / "nginx" / "certs" / "simlab.crt"
    verify = (
        False if os.getenv("SIMLAB_TLS_VERIFY", "true").lower() in ("0", "false", "no", "off")
        else os.getenv("SIMLAB_CA_BUNDLE") or (str(ca) if ca.is_file() else True)
    )
    session = requests.Session()
    session.headers["X-API-Key"] = os.getenv("SIMLAB_API_KEY", "simlab-api-key42")
    session.verify = verify
    return session, f"{api}/sources"


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--apply", action="store_true",
                        help="upload the manifests (default: only report)")
    parser.add_argument("--ignore", action="append", default=[], metavar="NAME",
                        help="leave this file out of the comparison (repeatable)")
    args = parser.parse_args(argv)

    known = known_firmware()
    session, url = _session()
    response = session.get(f"{url}/", timeout=60)
    response.raise_for_status()

    changed = unmatched = 0
    for repository in response.json():
        label = f"{repository['name']} ({repository['id']})"
        names = [f["file_name"] for f in repository.get("source_files") or []]
        if MANIFEST_FILE in names:
            state = "valid" if repository.get("manifest") else repository.get("manifest_error")
            print(f"  [has ] {label}: manifest {state}")
            continue

        archive = session.get(f"{url}/{repository['id']}/download", timeout=120)
        archive.raise_for_status()
        directory, why = match(digests_of_zip(archive.content), known, args.ignore)
        if directory is None:
            print(f"  [none] {label}: {why}")
            unmatched += 1
            continue

        print(f"  [{'add ' if args.apply else 'would'}] {label}: firmware/{directory} ({why})")
        if args.apply:
            manifest = (FIRMWARE_DIR / directory / MANIFEST_FILE).read_bytes()
            upload = session.post(
                f"{url}/{repository['id']}/files", timeout=60,
                files={"files": (MANIFEST_FILE, manifest, "application/json")})
            upload.raise_for_status()
            stored = session.get(f"{url}/{repository['id']}", timeout=60).json()
            if not stored.get("manifest"):
                print(f"         the API did not accept it: {stored.get('manifest_error')}")
                return 1
        changed += 1

    verb = "given a manifest" if args.apply else "would be given a manifest"
    print(f"\n{changed} repositor{'y' if changed == 1 else 'ies'} {verb}; "
          f"{unmatched} matched no firmware directory.")
    if not args.apply and changed:
        print("Run again with --apply to upload.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

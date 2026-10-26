"""Reproducible identity for the vendored Hanabi.live source tree."""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path


def source_fingerprint(repo: Path) -> str:
    """Return the commit, including a content digest when the tree is dirty.

    Args:
        repo: Git working tree whose source will be copied into the image.

    Returns:
        The clean HEAD, or ``<HEAD>-dirty-<sha256>`` when tracked or untracked
        source differs from that commit.
    """

    repo = repo.resolve()
    head = _git(repo, "rev-parse", "HEAD").decode("ascii").strip()
    status = _git(
        repo,
        "status",
        "--porcelain=v1",
        "-z",
        "--untracked-files=all",
    )
    if not status:
        return head

    digest = hashlib.sha256()
    digest.update(head.encode("ascii"))
    digest.update(b"\0status\0")
    digest.update(status)
    digest.update(b"\0diff\0")
    digest.update(_git(repo, "diff", "--binary", "HEAD", "--"))
    digest.update(b"\0untracked\0")
    untracked = _git(repo, "ls-files", "--others", "--exclude-standard", "-z")
    for raw_path in sorted(path for path in untracked.split(b"\0") if path):
        path = repo / os.fsdecode(raw_path)
        digest.update(raw_path)
        digest.update(b"\0")
        if path.is_symlink():
            digest.update(b"symlink\0")
            digest.update(os.fsencode(os.readlink(path)))
        else:
            digest.update(b"file\0")
            digest.update(path.read_bytes())
        digest.update(b"\0")
    return f"{head}-dirty-{digest.hexdigest()}"


def _git(repo: Path, *args: str) -> bytes:
    """Run a read-only Git query and return its raw output."""

    completed = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return completed.stdout

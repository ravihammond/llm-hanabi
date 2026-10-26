from __future__ import annotations

import subprocess
from pathlib import Path

import yaml

from hanabi_live.source_identity import source_fingerprint


def _git(repo: Path, *args: str) -> str:
    """Exercise git at the test boundary.

    Args:
        repo: Scenario value for repo.
        args: Positional values forwarded by the caller.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the git behavior used by this scenario.
    completed = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    return completed.stdout.strip()


def _committed_repo(tmp_path: Path) -> tuple[Path, str]:
    """Exercise committed repo at the test boundary.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the committed repo behavior used by this scenario.
    repo = tmp_path / "hanabi-live"
    repo.mkdir()
    _git(repo, "init", "--quiet")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Test")
    (repo / "server.go").write_text("package main\n", encoding="utf-8")
    _git(repo, "add", "server.go")
    _git(repo, "commit", "--quiet", "-m", "initial")
    return repo, _git(repo, "rev-parse", "HEAD")


def test_clean_source_fingerprint_is_the_vendored_commit(tmp_path: Path) -> None:
    """Verify clean source fingerprint is the vendored commit using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the clean source fingerprint is the vendored commit scenario and check its
    # observable outcome.
    repo, head = _committed_repo(tmp_path)

    assert source_fingerprint(repo) == head


def test_dirty_source_fingerprint_cannot_masquerade_as_clean_commit(
    tmp_path: Path,
) -> None:
    """Verify dirty source fingerprint cannot masquerade as clean commit using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the dirty source fingerprint cannot masquerade as clean commit scenario and
    # check its observable outcome.
    repo, head = _committed_repo(tmp_path)
    (repo / "server.go").write_text("package main\n// unified\n", encoding="utf-8")
    (repo / "client.ts").write_text("export const unified = true;\n", encoding="utf-8")

    first = source_fingerprint(repo)
    (repo / "client.ts").write_text("export const unified = false;\n", encoding="utf-8")
    second = source_fingerprint(repo)

    assert first.startswith(f"{head}-dirty-")
    assert second.startswith(f"{head}-dirty-")
    assert first != second


def test_server_image_records_the_exact_source_fingerprint() -> None:
    """Verify server image records the exact source fingerprint using the scenario doubles.
    """
    # Exercise the server image records the exact source fingerprint scenario and check its
    # observable outcome.
    compose = yaml.safe_load(
        Path("docker-compose.hanabi-live.yml").read_text(encoding="utf-8")
    )
    build_args = compose["services"]["hanabi-live-server"]["build"]["args"]
    dockerfile = Path("docker/hanabi-live.Dockerfile").read_text(encoding="utf-8")

    assert build_args["HANABI_LIVE_SOURCE_FINGERPRINT"] == (
        "${HANABI_LIVE_SOURCE_FINGERPRINT:-unverified}"
    )
    assert "ARG HANABI_LIVE_SOURCE_FINGERPRINT" in dockerfile
    assert (
        "io.llm-hanabi.hanabi-live.source-fingerprint="
        '"${HANABI_LIVE_SOURCE_FINGERPRINT}"'
    ) in dockerfile

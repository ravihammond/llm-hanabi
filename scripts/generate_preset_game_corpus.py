"""Generate and atomically publish trusted Preset Game action sequences."""

from __future__ import annotations

import subprocess
from pathlib import Path

from preset_game_corpus_authoring import (
    build_trusted_action_sequences,
    canonical_asset_bytes,
    generate_game_candidate,
    publish_asset_bytes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DESTINATION = REPO_ROOT / (
    "src/obl/obl_train/conventions/h_group/profiler/data/" "preset_game_corpus_v1.json"
)


def main() -> None:
    """Generate all ten cases from one clean revision and publish atomically."""

    if _git("status", "--porcelain"):
        raise RuntimeError("Corpus generation requires a clean source worktree.")
    candidates = []
    for game_seed in range(10):
        print(f"Generating and validating Game Seed {game_seed}.", flush=True)
        candidates.append(generate_game_candidate(game_seed))
    payload = canonical_asset_bytes(build_trusted_action_sequences(candidates))
    publish_asset_bytes(payload, DESTINATION)
    print(f"Published {DESTINATION}.", flush=True)


def _git(*arguments: str) -> str:
    """Run one bounded Git metadata query from the repository root."""

    return _command("git", *arguments)


def _command(*arguments: str) -> str:
    """Run one metadata command and return stripped standard output."""

    return subprocess.run(
        arguments,
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=30.0,
    ).stdout.strip()


if __name__ == "__main__":
    main()

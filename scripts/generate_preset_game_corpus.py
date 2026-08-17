"""Generate and atomically publish immutable Preset Game Corpus v1."""

from __future__ import annotations

import hashlib
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import jax
import jaxlib
import jaxmarl

from llm_hanabi.game_seed_contract import game_seed_contract_metadata
from obl.obl_train.conventions.h_group.profiler.corpus_generation import (
    generate_game_candidate,
)
from obl.obl_train.conventions.h_group.profiler.corpus_publish import (
    build_corpus_document,
    canonical_corpus_bytes,
    publish_corpus_bytes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DESTINATION = REPO_ROOT / (
    "src/obl/obl_train/conventions/h_group/profiler/data/" "preset_game_corpus_v1.json"
)


def main() -> None:
    """Generate all ten cases from one clean revision and publish atomically."""

    if _git("status", "--porcelain"):
        raise RuntimeError("Corpus generation requires a clean source worktree.")
    provenance = _provenance()
    candidates = []
    for game_seed in range(10):
        print(f"Generating and validating Game Seed {game_seed}.", flush=True)
        candidates.append(generate_game_candidate(game_seed))
    document = build_corpus_document(candidates, _without_schema(provenance))
    payload = canonical_corpus_bytes(document)
    publish_corpus_bytes(
        payload,
        DESTINATION,
        expected_provenance=provenance,
    )
    print(
        f"Published {DESTINATION} ({hashlib.sha256(payload).hexdigest()}).",
        flush=True,
    )


def _provenance() -> dict[str, object]:
    """Capture complete pinned provenance from the clean source context."""

    bot_constants = (
        REPO_ROOT / "third_party/willflame-bot/src/constants.js"
    ).read_text(encoding="utf-8")
    version_match = re.search(r"BOT_VERSION = '([^']+)'", bot_constants)
    if version_match is None:
        raise RuntimeError("Could not resolve the pinned Willflame bot version.")
    seed_contract = game_seed_contract_metadata(num_players=5)
    return {
        "schema_version": 1,
        "source_revision": _git("rev-parse", "HEAD"),
        "source_worktree_clean": True,
        "generator_id": "llm_hanabi_preset_game_corpus",
        "generator_version": 1,
        "generated_at_utc": datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
        "willflame_revision": _git(
            "-C", "third_party/willflame-bot", "rev-parse", "HEAD"
        ),
        "willflame_bot_version": version_match.group(1),
        "node_version": _command("node", "--version").removeprefix("v"),
        "jax_version": jax.__version__,
        "jaxlib_version": jaxlib.__version__,
        "jaxmarl_version": jaxmarl.__version__,
        "jaxmarl_revision": seed_contract["jaxmarl_revision"],
        "prng_implementation": seed_contract["prng_implementation"],
        "reset_contract": seed_contract["reset_key_boundary"],
        "num_players": 5,
        "variant": "No Variant",
        "convention": "HGroup",
        "convention_level": 1,
        "shuffle_player_order": True,
    }


def _without_schema(provenance: dict[str, object]) -> dict[str, object]:
    """Return provenance fields embedded below the builder-owned version."""

    return {key: value for key, value in provenance.items() if key != "schema_version"}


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

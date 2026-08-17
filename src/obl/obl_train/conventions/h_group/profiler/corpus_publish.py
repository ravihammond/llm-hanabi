"""Build and atomically publish Preset Game Corpus candidates."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

from llm_hanabi.game_seed_contract import game_seed_contract_metadata

from .corpus_generation import GeneratedGameCandidate

CORPUS_ID = "willflame_hgroup_level1_5p_v1"
ACTION_SCHEMA_ID = "jaxmarl_hanabi_5p_natural_actions_v1"


def build_corpus_document(
    candidates: Iterable[GeneratedGameCandidate],
    provenance: dict[str, Any],
) -> dict[str, Any]:
    """Build the complete closed v1 document from all ten candidates."""

    games = [_candidate_document(index, item) for index, item in enumerate(candidates)]
    if len(games) != 10:
        raise ValueError("Preset Game Corpus v1 requires exactly ten candidates.")
    return {
        "document_schema_version": 1,
        "corpus_schema_version": 1,
        "corpus_id": CORPUS_ID,
        "run_seed": 0,
        "game_count": 10,
        "num_players": 5,
        "canonical_action_schema": {
            "schema_version": 1,
            "schema_id": ACTION_SCHEMA_ID,
            "minimum_action_id": 0,
            "maximum_action_id": 47,
            "forbidden_action_ids": [48],
            "maximum_history_length": 72,
        },
        "game_seed_contract": game_seed_contract_metadata(num_players=5),
        "provenance": {"schema_version": 1, **provenance},
        "games": games,
    }


def canonical_corpus_bytes(document: dict[str, Any]) -> bytes:
    """Encode one corpus document as deterministic compact JSON bytes."""

    return (json.dumps(document, separators=(",", ":"), sort_keys=True) + "\n").encode(
        "utf-8"
    )


def publish_corpus_bytes(
    candidate_bytes: bytes,
    destination: Path,
    *,
    expected_provenance: dict[str, Any] | None = None,
) -> None:
    """Validate a complete temporary candidate before atomic promotion."""

    from .corpus import decode_preset_game_corpus

    validation_options = (
        {}
        if expected_provenance is None
        else {"expected_provenance": expected_provenance}
    )
    decode_preset_game_corpus(
        candidate_bytes,
        validate_semantics=True,
        **validation_options,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(candidate_bytes)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, destination)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def _candidate_document(
    expected_index: int,
    candidate: GeneratedGameCandidate,
) -> dict[str, Any]:
    """Encode one already authority-validated generation candidate."""

    if candidate.game_seed != expected_index:
        raise ValueError("Candidates must be complete and ordered by Game Seed.")
    terminal = asdict(candidate.terminal_facts)
    return {
        "schema_version": 1,
        "case_id": f"{CORPUS_ID}_game_{expected_index}",
        "game_index": expected_index,
        "game_seed": expected_index,
        "seeded_initial_layout": {
            "schema_version": 1,
            "deck_order": [list(card) for card in candidate.deck_order],
            "seat_order": list(candidate.seat_order),
        },
        "history": {
            "schema_version": 1,
            "canonical_action_schema_id": ACTION_SCHEMA_ID,
            "action_count": len(candidate.canonical_action_ids),
            "canonical_action_ids": list(candidate.canonical_action_ids),
        },
        "terminal_facts": {"schema_version": 1, **terminal},
    }

"""Closed JSON schema decoder for Preset Game Corpus v1."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

from llm_hanabi.game_seed_contract import game_seed_contract_metadata

from .corpus_types import (
    CorpusProvenance,
    CorpusTerminalFacts,
    PresetGame,
    PresetGameCorpus,
)

CORPUS_ID = "willflame_hgroup_level1_5p_v1"
ACTION_SCHEMA_ID = "jaxmarl_hanabi_5p_natural_actions_v1"
EXPECTED_PROVENANCE = {
    "schema_version": 1,
    "source_revision": "586fae6d1bf86356512f3eb5503a6f16176fa4a9",
    "source_worktree_clean": True,
    "generator_id": "llm_hanabi_preset_game_corpus",
    "generator_version": 1,
    "generated_at_utc": "2026-08-17T22:53:36Z",
    "willflame_revision": "0e4c0ea8188e3907f408eeb49410e64422141a77",
    "willflame_bot_version": "1.11.3",
    "node_version": "22.23.1",
    "jax_version": "0.4.33",
    "jaxlib_version": "0.4.33",
    "jaxmarl_version": "0.1.0",
    "jaxmarl_revision": "4ac5fbd76f74420341c49ead2fb3ed35e2fde0bc",
    "prng_implementation": "threefry2x32",
    "reset_contract": "direct env.reset(key_from_game_seed(game_seed))",
    "num_players": 5,
    "variant": "No Variant",
    "convention": "HGroup",
    "convention_level": 1,
    "shuffle_player_order": True,
}

_ROOT_KEYS = {
    "document_schema_version",
    "corpus_schema_version",
    "corpus_id",
    "run_seed",
    "game_count",
    "num_players",
    "canonical_action_schema",
    "game_seed_contract",
    "provenance",
    "games",
}
_GAME_KEYS = {
    "schema_version",
    "case_id",
    "game_index",
    "game_seed",
    "seeded_initial_layout",
    "history",
    "terminal_facts",
}
_TERMINAL_FIELDS = tuple(CorpusTerminalFacts.__dataclass_fields__)


def decode_corpus_document(
    payload: bytes,
    *,
    expected_provenance: dict[str, Any] = EXPECTED_PROVENANCE,
) -> PresetGameCorpus:
    """Decode bytes using exact keys, types, versions, and v1 identities."""

    try:
        raw = json.loads(payload, object_pairs_hook=_unique_object)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"Invalid Preset Game Corpus JSON: {error}") from error
    root = _object(raw, _ROOT_KEYS, "corpus")
    _expect(root, "document_schema_version", 1)
    _expect(root, "corpus_schema_version", 1)
    _expect(root, "corpus_id", CORPUS_ID)
    _expect_integer(root, "run_seed", 0)
    _expect_integer(root, "game_count", 10)
    _expect_integer(root, "num_players", 5)
    _parse_action_schema(root["canonical_action_schema"])
    if not _exact_equal(
        root["game_seed_contract"], game_seed_contract_metadata(num_players=5)
    ):
        raise ValueError("Game Seed contract provenance does not match v1.")
    provenance = _parse_provenance(root["provenance"], expected_provenance)
    games_raw = _array(root["games"], "games")
    if len(games_raw) != 10:
        raise ValueError("Preset Game Corpus v1 must contain exactly ten games.")
    games = tuple(_parse_game(item, index) for index, item in enumerate(games_raw))
    if len({len(game.canonical_action_ids) for game in games}) < 2:
        raise ValueError("Preset Game Corpus v1 histories must be heterogeneous.")
    return PresetGameCorpus(CORPUS_ID, 0, 10, 5, provenance, games)


def _parse_action_schema(raw: Any) -> None:
    expected = {
        "schema_version": 1,
        "schema_id": ACTION_SCHEMA_ID,
        "minimum_action_id": 0,
        "maximum_action_id": 47,
        "forbidden_action_ids": [48],
        "maximum_history_length": 72,
    }
    if not _exact_equal(
        _object(raw, set(expected), "canonical_action_schema"), expected
    ):
        raise ValueError("Canonical Action schema identity does not match v1.")


def _parse_provenance(
    raw: Any,
    expected_provenance: dict[str, Any],
) -> CorpusProvenance:
    value = _object(raw, set(expected_provenance), "provenance")
    if not _exact_equal(value, expected_provenance):
        raise ValueError("Generation or dependency provenance does not match v1.")
    return CorpusProvenance(
        **{key: value[key] for key in CorpusProvenance.__dataclass_fields__}
    )


def _parse_game(raw: Any, expected_index: int) -> PresetGame:
    game = _object(raw, _GAME_KEYS, f"game {expected_index}")
    _expect(game, "schema_version", 1)
    _expect(game, "case_id", f"{CORPUS_ID}_game_{expected_index}")
    _expect_integer(game, "game_index", expected_index)
    _expect_integer(game, "game_seed", expected_index)
    deck_order, seat_order = _parse_layout(game["seeded_initial_layout"])
    action_ids = _parse_history(game["history"])
    terminal = _parse_terminal(game["terminal_facts"])
    if terminal.authority_turn_count != len(action_ids):
        raise ValueError(
            f"Game {expected_index} authority count does not match history."
        )
    if terminal.canonical_transition_count != len(action_ids):
        raise ValueError(f"Game {expected_index} archive count does not match history.")
    return PresetGame(
        game["case_id"],
        expected_index,
        expected_index,
        deck_order,
        seat_order,
        action_ids,
        terminal,
    )


def _parse_layout(raw: Any) -> tuple[tuple[tuple[int, int], ...], tuple[int, ...]]:
    layout = _object(raw, {"schema_version", "deck_order", "seat_order"}, "layout")
    _expect(layout, "schema_version", 1)
    cards = _array(layout["deck_order"], "deck_order")
    if len(cards) != 50:
        raise ValueError("Deck Order must contain exactly 50 cards.")
    deck = tuple(_parse_card(card) for card in cards)
    seats = tuple(
        _integer(item, "Seat Order entry")
        for item in _array(layout["seat_order"], "seat_order")
    )
    if len(seats) != 5 or set(seats) != set(range(5)):
        raise ValueError("Seat Order must be a five-player permutation.")
    return deck, seats


def _parse_card(raw: Any) -> tuple[int, int]:
    card = _array(raw, "Deck Order card")
    if len(card) != 2:
        raise ValueError("Each Deck Order card must be one color/rank pair.")
    color = _integer(card[0], "card color")
    rank = _integer(card[1], "card rank")
    if color not in range(5) or rank not in range(5):
        raise ValueError("Deck Order card coordinates must be in 0..4.")
    return color, rank


def _parse_history(raw: Any) -> tuple[int, ...]:
    history = _object(
        raw,
        {
            "schema_version",
            "canonical_action_schema_id",
            "action_count",
            "canonical_action_ids",
        },
        "history",
    )
    _expect(history, "schema_version", 1)
    _expect(history, "canonical_action_schema_id", ACTION_SCHEMA_ID)
    actions = tuple(
        _integer(item, "Canonical Action ID")
        for item in _array(history["canonical_action_ids"], "actions")
    )
    if not actions or len(actions) > 72:
        raise ValueError("Natural histories must contain 1..72 actions.")
    if any(action not in range(48) for action in actions):
        raise ValueError("Natural histories may contain only Action IDs 0..47.")
    _expect_integer(history, "action_count", len(actions))
    return actions


def _parse_terminal(raw: Any) -> CorpusTerminalFacts:
    terminal = _object(raw, {"schema_version", *_TERMINAL_FIELDS}, "terminal_facts")
    _expect(terminal, "schema_version", 1)
    booleans = {
        "life_exhausted",
        "fireworks_complete",
        "deck_exhausted",
        "authority_terminal",
        "archive_terminal",
    }
    values: dict[str, Any] = {}
    for field in _TERMINAL_FIELDS:
        if field == "firework_heights":
            heights = tuple(
                _integer(item, field) for item in _array(terminal[field], field)
            )
            if len(heights) != 5 or any(height not in range(6) for height in heights):
                raise ValueError(
                    "Terminal firework heights must contain five values in 0..5."
                )
            values[field] = heights
        elif field in booleans:
            values[field] = _boolean(terminal[field], field)
        else:
            values[field] = _integer(terminal[field], field)
    if not values["authority_terminal"] or not values["archive_terminal"]:
        raise ValueError("Stored games must terminate both state owners.")
    return CorpusTerminalFacts(**values)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    counts = Counter(key for key, _ in pairs)
    duplicates = sorted(key for key, count in counts.items() if count > 1)
    if duplicates:
        raise ValueError(f"Duplicate JSON fields are forbidden: {duplicates!r}")
    return dict(pairs)


def _object(raw: Any, keys: set[str], name: str) -> dict[str, Any]:
    if not isinstance(raw, dict) or set(raw) != keys:
        raise ValueError(f"{name} must contain exactly {sorted(keys)!r}.")
    return raw


def _array(raw: Any, name: str) -> list[Any]:
    if not isinstance(raw, list):
        raise ValueError(f"{name} must be a JSON array.")
    return raw


def _integer(raw: Any, name: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"{name} must be a non-Boolean integer.")
    return raw


def _boolean(raw: Any, name: str) -> bool:
    if not isinstance(raw, bool):
        raise ValueError(f"{name} must be a Boolean.")
    return raw


def _expect(mapping: dict[str, Any], key: str, expected: Any) -> None:
    if mapping[key] != expected or type(mapping[key]) is not type(expected):
        raise ValueError(f"{key} must equal the pinned v1 value {expected!r}.")


def _expect_integer(mapping: dict[str, Any], key: str, expected: int) -> None:
    if _integer(mapping[key], key) != expected:
        raise ValueError(f"{key} must equal the pinned v1 value {expected}.")


def _exact_equal(observed: Any, expected: Any) -> bool:
    """Compare JSON values without Python's Boolean/integer aliasing."""

    if type(observed) is not type(expected):
        return False
    if isinstance(expected, dict):
        return set(observed) == set(expected) and all(
            _exact_equal(observed[key], value) for key, value in expected.items()
        )
    if isinstance(expected, list):
        return len(observed) == len(expected) and all(
            _exact_equal(left, right) for left, right in zip(observed, expected)
        )
    return observed == expected

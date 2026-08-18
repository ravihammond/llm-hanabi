"""Preset Game Corpus v1 production loader and validator behavior."""

import json
import subprocess
import sys
from copy import deepcopy
from importlib.resources import files

import pytest

from obl.obl_train.conventions.h_group.profiler.corpus import (
    PRESET_GAME_CORPUS_ID,
    PRESET_GAME_CORPUS_RESOURCE,
    PRESET_GAME_CORPUS_SHA256,
    decode_preset_game_corpus,
    load_preset_game_corpus_bytes,
    load_preset_game_corpus,
)
from obl.obl_train.conventions.h_group.profiler.corpus_publish import (
    publish_corpus_bytes,
)
from obl.obl_train.conventions.h_group.profiler.trusted_preset_games import (
    load_trusted_preset_games,
)


def test_trusted_loader_materializes_only_requested_ordered_prefix() -> None:
    """Runtime loading derives one requested game's deterministic coordinates."""

    games = load_trusted_preset_games(1)

    assert len(games) == 1
    assert games[0].case_id == "willflame_hgroup_level1_5p_v1_game_0"
    assert games[0].game_index == 0
    assert games[0].game_seed == 0
    assert len(games[0].canonical_action_ids) == 53


def test_trusted_loader_derives_requested_seed_contract_prefix() -> None:
    """Run Seed zero plus each ordered Game Index determines its Game Seed."""

    games = load_trusted_preset_games(3)

    assert len(games) == 3
    assert [game.game_index for game in games] == [0, 1, 2]
    assert [game.game_seed for game in games] == [0, 1, 2]


def test_timing_runtime_import_graph_excludes_corpus_validators() -> None:
    """Installed timing modules do not import either assurance subsystem."""

    script = """
import sys
from obl.obl_train.conventions.h_group.profiler import selected_rollout
from obl.obl_train.conventions.h_group.profiler import timing_configuration
from obl.obl_train.conventions.h_group.profiler import timing_report
from obl.obl_train.conventions.h_group.profiler import timing_structured
from obl.obl_train.conventions.h_group.profiler import trusted_preset_games
from obl.obl_train.conventions.h_group.profiler import worker
blocked = {'corpus_schema', 'corpus_validation'}
loaded = {name.rsplit('.', 1)[-1] for name in sys.modules}
raise SystemExit(1 if blocked & loaded else 0)
"""
    completed = subprocess.run(
        (sys.executable, "-c", script),
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr


def test_packaged_v1_has_fixed_identity_coordinates_and_natural_histories() -> None:
    """The package publishes exactly the immutable ten-game reference set."""

    corpus = load_preset_game_corpus()

    assert corpus.corpus_id == PRESET_GAME_CORPUS_ID
    assert corpus.run_seed == 0
    assert corpus.game_count == 10
    assert corpus.num_players == 5
    assert [game.game_index for game in corpus.games] == list(range(10))
    assert [game.game_seed for game in corpus.games] == list(range(10))
    assert len({len(game.canonical_action_ids) for game in corpus.games}) >= 2
    assert all(
        0 < len(game.canonical_action_ids) <= 72
        and all(0 <= action_id <= 47 for action_id in game.canonical_action_ids)
        for game in corpus.games
    )


def test_schema_rejects_boolean_canonical_action_version() -> None:
    """JSON Boolean aliases cannot satisfy integer schema identities."""

    resource = files("obl.obl_train.conventions.h_group.profiler").joinpath(
        "data", PRESET_GAME_CORPUS_RESOURCE
    )
    document = json.loads(resource.read_bytes())
    document["canonical_action_schema"]["schema_version"] = True

    with pytest.raises(ValueError, match="Canonical Action schema"):
        decode_preset_game_corpus(
            json.dumps(document).encode("utf-8"),
            validate_semantics=False,
        )


def test_resource_bytes_and_checksum_are_immutable() -> None:
    """Any byte rewrite of published v1 fails before corpus acceptance."""

    resource = files("obl.obl_train.conventions.h_group.profiler").joinpath(
        "data", PRESET_GAME_CORPUS_RESOURCE
    )
    payload = resource.read_bytes()

    assert PRESET_GAME_CORPUS_SHA256 == (
        "637d4f77e1e6591d773514b611e0e4633d4429cda951f7dbfc0976e467818205"
    )
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_preset_game_corpus_bytes(payload + b" ")


@pytest.mark.parametrize(
    "mutation",
    (
        "unknown_root",
        "missing_root",
        "wrong_version",
        "wrong_provenance",
        "boolean_integer",
        "wrong_topology",
        "duplicate_coordinates",
        "reordered_games",
        "invalid_layout",
        "count_mismatch",
        "sentinel_action",
        "empty_history",
        "oversized_history",
        "homogeneous_histories",
        "missing_terminal_fact",
        "unknown_history_field",
        "wrong_seed_contract",
    ),
)
def test_closed_schema_mutations_reject_the_whole_corpus(mutation: str) -> None:
    """Schema, coordinate, layout, history, and fact drift fails closed."""

    document = _resource_document()
    _apply_schema_mutation(document, mutation)

    with pytest.raises(ValueError):
        decode_preset_game_corpus(
            json.dumps(document).encode("utf-8"),
            validate_semantics=False,
        )


def test_duplicate_json_field_rejects_the_whole_corpus() -> None:
    """Duplicate JSON members cannot hide precedence errors."""

    payload = _resource_bytes().replace(
        b'"run_seed":0', b'"run_seed":0,"run_seed":0', 1
    )

    with pytest.raises(ValueError, match="Duplicate JSON fields"):
        decode_preset_game_corpus(payload, validate_semantics=False)


@pytest.mark.parametrize(
    "mutation",
    ("layout", "authority", "replay", "chronology", "terminal"),
)
def test_semantic_mutations_reject_the_whole_corpus(mutation: str) -> None:
    """Any semantic divergence aborts complete corpus acceptance."""

    document = _resource_document()
    game = document["games"][0]
    if mutation == "layout":
        game["seeded_initial_layout"]["deck_order"][0:2] = reversed(
            game["seeded_initial_layout"]["deck_order"][0:2]
        )
    elif mutation == "authority":
        game["history"]["canonical_action_ids"][0] = 0
    elif mutation == "replay":
        game["history"]["canonical_action_ids"][0] = 6
    elif mutation == "chronology":
        game["history"]["canonical_action_ids"].append(6)
        game["history"]["action_count"] += 1
        game["terminal_facts"]["authority_turn_count"] += 1
        game["terminal_facts"]["canonical_transition_count"] += 1
    else:
        game["terminal_facts"]["physical_fireworks_score"] += 1

    with pytest.raises(ValueError):
        decode_preset_game_corpus(json.dumps(document).encode("utf-8"))


def test_invalid_candidate_cannot_replace_a_durable_artifact(tmp_path) -> None:
    """A partial candidate fails before the atomic promotion boundary."""

    destination = tmp_path / PRESET_GAME_CORPUS_RESOURCE
    destination.write_bytes(b"previous durable artifact")
    document = _resource_document()
    document["games"].pop()

    with pytest.raises(ValueError, match="exactly ten games"):
        publish_corpus_bytes(json.dumps(document).encode("utf-8"), destination)

    assert destination.read_bytes() == b"previous durable artifact"


def _resource_bytes() -> bytes:
    """Return the exact package-owned corpus bytes."""

    return (
        files("obl.obl_train.conventions.h_group.profiler")
        .joinpath("data", PRESET_GAME_CORPUS_RESOURCE)
        .read_bytes()
    )


def _resource_document() -> dict[str, object]:
    """Return a mutable copy of the canonical corpus document."""

    return deepcopy(json.loads(_resource_bytes()))


def _apply_schema_mutation(document: dict[str, object], mutation: str) -> None:
    """Apply one table-driven closed-schema mutation."""

    games = document["games"]
    game = games[0]
    history = game["history"]
    if mutation == "unknown_root":
        document["unknown"] = None
    elif mutation == "missing_root":
        document.pop("corpus_id")
    elif mutation == "wrong_version":
        document["document_schema_version"] = 2
    elif mutation == "wrong_provenance":
        document["provenance"]["generator_version"] = 2
    elif mutation == "boolean_integer":
        game["game_index"] = False
    elif mutation == "wrong_topology":
        document["num_players"] = 4
    elif mutation == "duplicate_coordinates":
        games[1]["game_index"] = 0
    elif mutation == "reordered_games":
        games[0], games[1] = games[1], games[0]
    elif mutation == "invalid_layout":
        game["seeded_initial_layout"]["deck_order"][0][0] = 5
    elif mutation == "count_mismatch":
        history["action_count"] -= 1
    elif mutation == "sentinel_action":
        history["canonical_action_ids"][0] = 48
    elif mutation == "empty_history":
        history["canonical_action_ids"] = []
        history["action_count"] = 0
    elif mutation == "oversized_history":
        history["canonical_action_ids"] = [4] * 73
        history["action_count"] = 73
    elif mutation == "homogeneous_histories":
        actions = game["history"]["canonical_action_ids"]
        for item in games:
            item["history"]["canonical_action_ids"] = list(actions)
            item["history"]["action_count"] = len(actions)
            item["terminal_facts"]["authority_turn_count"] = len(actions)
            item["terminal_facts"]["canonical_transition_count"] = len(actions)
    elif mutation == "missing_terminal_fact":
        game["terminal_facts"].pop("life_tokens")
    elif mutation == "unknown_history_field":
        history["padding"] = -1
    else:
        document["game_seed_contract"]["contract_version"] = 2

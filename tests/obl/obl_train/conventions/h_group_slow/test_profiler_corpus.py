"""Trusted Preset Game action-sequence loading behavior."""

import json
from importlib.resources import files

import pytest

from obl.obl_train.conventions.h_group.profiler.trusted_preset_games import (
    PRESET_GAME_CORPUS_ID,
    PRESET_GAME_CORPUS_RESOURCE,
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

    assert [game.game_index for game in games] == [0, 1, 2]
    assert [game.game_seed for game in games] == [0, 1, 2]
    assert [game.case_id for game in games] == [
        f"{PRESET_GAME_CORPUS_ID}_game_{index}" for index in range(3)
    ]


@pytest.mark.parametrize("count", (0, 11, True, 1.0))
def test_trusted_loader_rejects_unsupported_requested_counts(count: object) -> None:
    """The operator-facing selection boundary accepts only supported counts."""

    with pytest.raises(ValueError, match="integer from 1 to 10"):
        load_trusted_preset_games(count)  # type: ignore[arg-type]


def test_packaged_asset_contains_only_ordered_action_sequences() -> None:
    """Committed trusted data contains no retired verification metadata."""

    resource = files("obl.obl_train.conventions.h_group.profiler").joinpath(
        "data", PRESET_GAME_CORPUS_RESOURCE
    )
    document = json.loads(resource.read_bytes())

    assert isinstance(document, list)
    assert len(document) == 10
    assert len({len(actions) for actions in document}) >= 2
    assert all(isinstance(actions, list) and actions for actions in document)
    assert all(type(action) is int for actions in document for action in actions)


def test_installed_runtime_has_no_retired_corpus_assurance_modules() -> None:
    """Verification and publication owners are absent from the runtime package."""

    package = files("obl.obl_train.conventions.h_group.profiler")

    assert not package.joinpath("corpus.py").is_file()
    assert not package.joinpath("corpus_schema.py").is_file()
    assert not package.joinpath("corpus_validation.py").is_file()
    assert not package.joinpath("corpus_generation.py").is_file()
    assert not package.joinpath("corpus_publish.py").is_file()
    assert not package.joinpath("corpus_types.py").is_file()

"""Milestone 1 contract tests for the dynamic Hanabi action codec."""

from __future__ import annotations

import pytest

from env.hanabi import HanabiEnv
from src.obl.obl_train.conventions.h_group.action_codec import ActionKind, HanabiActionCodec
from tests.obl.obl_train.conventions.h_group.fixtures.integration_cases import (
    default_layout,
    make_step_case,
    rotated_legal_deck_pairs,
)


@pytest.mark.jax
@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_codec_round_trips_every_real_environment_action_and_matches_labels(num_players: int) -> None:
    """Milestone 1 contract: the codec must mirror the real env action layout exactly."""

    env = HanabiEnv(num_agents=num_players)
    codec = HanabiActionCodec.from_env(env)

    assert codec.num_moves == env.num_moves
    assert codec.action_encoding() == env.action_encoding

    for action_id in range(env.num_moves):
        decoded = codec.decode(action_id, actor=0)
        assert codec.encode(decoded) == action_id
        assert codec.render(action_id) == env.action_encoding[action_id]


@pytest.mark.parametrize(
    ("num_players", "expected_hand_size"),
    [(2, 5), (3, 5), (4, 4), (5, 4)],
)
def test_codec_uses_environment_default_hand_size_by_player_count(num_players: int, expected_hand_size: int) -> None:
    """Milestone 1 contract: the codec layout must match the real environment's 5-card/4-card split."""

    layout = default_layout(num_players)
    codec = HanabiActionCodec(layout)

    assert layout.hand_size == expected_hand_size
    assert list(codec.discard_range) == list(range(expected_hand_size))
    assert list(codec.play_range) == list(range(expected_hand_size, 2 * expected_hand_size))


@pytest.mark.parametrize(
    "num_players",
    [2, 3, 4, 5],
)
def test_codec_decodes_relative_hint_targets_into_absolute_players(num_players: int) -> None:
    """Milestone 1 risk guard: relative-target clue decoding must stay correct in 3-5 player games."""

    codec = HanabiActionCodec(default_layout(num_players))

    for actor in range(num_players):
        for relative_target in range(1, num_players):
            expected_target = (actor + relative_target) % num_players
            color_action = codec.encode_color_hint(relative_target=relative_target, color_index=1)
            rank_action = codec.encode_rank_hint(relative_target=relative_target, rank_index=2)

            decoded_color = codec.decode(color_action, actor=actor)
            decoded_rank = codec.decode(rank_action, actor=actor)

            assert decoded_color.kind == ActionKind.REVEAL_COLOR
            assert decoded_color.relative_target == relative_target
            assert decoded_color.target_player == expected_target
            assert decoded_rank.kind == ActionKind.REVEAL_RANK
            assert decoded_rank.relative_target == relative_target
            assert decoded_rank.target_player == expected_target


@pytest.mark.jax
@pytest.mark.parametrize(("num_players", "start_offset"), [(3, 7), (5, 11)])
def test_codec_from_state_is_invariant_to_unrelated_hand_and_deck_contents(num_players: int, start_offset: int) -> None:
    """Milestone 1 invariance: codec behavior depends on topology, not legal deck contents."""

    case_a = make_step_case(num_players=num_players)
    case_b = make_step_case(num_players=num_players, deck_pairs=rotated_legal_deck_pairs(start_offset=start_offset))

    codec_a = HanabiActionCodec.from_state(case_a.state)
    codec_b = HanabiActionCodec.from_state(case_b.state)

    assert codec_a.num_moves == codec_b.num_moves
    assert codec_a.action_encoding() == codec_b.action_encoding()
    for action_id in range(codec_a.num_moves):
        assert codec_a.decode(action_id, actor=1) == codec_b.decode(action_id, actor=1)
        assert codec_a.render(action_id) == codec_b.render(action_id)


def test_codec_leaves_absolute_target_unresolved_without_actor_context() -> None:
    """Milestone 1 design guard: action records stay public and topology-based until an actor is supplied."""

    codec = HanabiActionCodec(default_layout(4))
    action_id = codec.encode_color_hint(relative_target=2, color_index=3)

    decoded = codec.decode(action_id)

    assert decoded.kind == ActionKind.REVEAL_COLOR
    assert decoded.relative_target == 2
    assert decoded.target_player is None
    assert decoded.hint_index == 3


@pytest.mark.parametrize(
    ("builder", "kwargs"),
    [
        ("encode_discard", {"slot": -1}),
        ("encode_play", {"slot": 5}),
        ("encode_color_hint", {"relative_target": 0, "color_index": 1}),
        ("encode_rank_hint", {"relative_target": 1, "rank_index": 5}),
    ],
)
def test_codec_rejects_out_of_range_inputs(builder: str, kwargs: dict[str, int]) -> None:
    """Milestone 1 risk guard: codec boundaries should fail loudly instead of silently drifting."""

    codec = HanabiActionCodec(default_layout(3))

    with pytest.raises(ValueError):
        getattr(codec, builder)(**kwargs)


def test_codec_rejects_invalid_action_id_and_actor() -> None:
    """Milestone 1 risk guard: decode should validate action-space bounds and actor indices."""

    codec = HanabiActionCodec(default_layout(5))

    with pytest.raises(ValueError):
        codec.decode(-1)

    with pytest.raises(ValueError):
        codec.decode(codec.num_moves)

    with pytest.raises(ValueError):
        codec.decode(codec.encode_noop(), actor=5)


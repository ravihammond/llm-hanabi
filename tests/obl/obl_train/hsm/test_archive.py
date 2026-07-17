"""Physical replay-spine tests through the public HSM archive operations."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train import hsm
from obl.obl_train.hsm import api
from obl.obl_train.hsm.archive import (
    ArchiveReplaySpine,
    CardZone,
    ReplayBoundaryRef,
)
from obl.obl_train.hsm.contract import (
    ActionKind,
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    BoundaryZeroGame,
    CanonicalTransition,
    GroundedRepair,
)


def _identity(color: int, rank: int) -> int:
    return color * 5 + rank


def test_replay_spine_is_part_of_the_public_hsm_contract() -> None:
    """Callers can select the production archive backend without a private import."""

    assert hsm.ArchiveReplaySpine is ArchiveReplaySpine
    assert hsm.ReplayBoundaryRef is ReplayBoundaryRef


def _standard_deck() -> list[int]:
    deck: list[int] = []
    for color in range(5):
        for rank, copies in enumerate((3, 2, 2, 2, 1)):
            deck.extend([_identity(color, rank)] * copies)
    return deck


def _boundary_zero_game(num_players: int = 2) -> BoundaryZeroGame:
    hand_size = 5 if num_players <= 3 else 4
    deck = _standard_deck()
    dealt = num_players * hand_size
    hand_identity = jnp.zeros(
        (MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.uint8
    )
    hand_valid = jnp.zeros((MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.bool_)
    for player in range(num_players):
        for slot in range(hand_size):
            index = player * hand_size + slot
            hand_identity = hand_identity.at[player, slot].set(deck[index])
            hand_valid = hand_valid.at[player, slot].set(True)

    draw_identity = jnp.zeros((MAX_CARDS,), dtype=jnp.uint8)
    draw_valid = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)
    for index, identity in enumerate(deck[dealt:]):
        draw_identity = draw_identity.at[index].set(identity)
        draw_valid = draw_valid.at[index].set(True)

    return BoundaryZeroGame(
        num_players=jnp.asarray(num_players, dtype=jnp.int8),
        hand_size=jnp.asarray(hand_size, dtype=jnp.int8),
        first_player=jnp.asarray(1, dtype=jnp.int8),
        initial_hand_valid=hand_valid,
        initial_hand_identity=hand_identity,
        draw_pile_valid=draw_valid,
        draw_pile_identity=draw_identity,
    )


def test_boundary_zero_assigns_contiguous_stable_cards_and_physical_state() -> None:
    """Boundary 0 is a complete game state with oldest cards in slot zero."""

    archive = api.initialize_archive(
        ArchiveReplaySpine(),
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )

    assert int(archive.generation_id) == 17
    assert int(archive.transition_count) == 0
    assert int(archive.card_count) == 10
    assert archive.boundary_valid.tolist()[:2] == [True, False]
    assert archive.hand_card_ids[0, 0].tolist() == [0, 1, 2, 3, 4]
    assert archive.hand_card_ids[0, 1].tolist() == [5, 6, 7, 8, 9]
    assert archive.card_birth_boundary[:10].tolist() == [0] * 10
    assert archive.card_zone[0, :10].tolist() == [int(CardZone.HAND)] * 10
    assert int(archive.current_player[0]) == 1
    assert int(archive.information_tokens[0]) == 8
    assert int(archive.life_tokens[0]) == 3


@pytest.mark.parametrize("num_players", (2, 3, 4, 5))
def test_boundary_zero_accepts_every_complete_standard_topology(
    num_players: int,
) -> None:
    """Every supported topology validates with its standard hand geometry."""

    archive = api.initialize_archive(
        ArchiveReplaySpine(),
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(num_players),
    )

    expected_hand_size = 5 if num_players <= 3 else 4
    assert int(archive.num_players) == num_players
    assert int(archive.hand_size) == expected_hand_size
    assert int(archive.card_count) == num_players * expected_hand_size


def test_discard_derives_compaction_draw_and_public_consequences() -> None:
    """One minimal action advances directly to its complete post-boundary state."""

    implementation = ArchiveReplaySpine()
    archive = api.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )

    archive = api.record_transition(
        implementation,
        archive,
        CanonicalTransition(
            action_kind=jnp.asarray(ActionKind.DISCARD, dtype=jnp.uint8),
            card_id=jnp.asarray(7, dtype=jnp.int8),
            target_player=jnp.asarray(-1, dtype=jnp.int8),
            clue_value=jnp.asarray(-1, dtype=jnp.int8),
            clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
        ),
    )

    assert int(archive.transition_count) == 1
    assert int(archive.card_count) == 11
    assert archive.hand_card_ids[1, 1].tolist() == [5, 6, 8, 9, 10]
    assert int(archive.card_zone[1, 7]) == int(CardZone.DISCARD)
    assert int(archive.card_destination[1, 7]) == 0
    assert int(archive.card_zone[1, 10]) == int(CardZone.HAND)
    assert int(archive.card_identity[10]) == _standard_deck()[10]
    assert int(archive.card_birth_boundary[10]) == 1
    assert int(archive.current_player[1]) == 0
    assert int(archive.transition_actor[0]) == 1
    assert int(archive.revealed_identity[0]) == _identity(0, 3)
    assert int(archive.drawn_card_id[0]) == 10


def test_clue_derives_touched_stable_cards_focus_and_token_change() -> None:
    """Clue consequences come from physical truth at the pre-boundary."""

    implementation = ArchiveReplaySpine()
    archive = api.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )

    archive = api.record_transition(
        implementation,
        archive,
        CanonicalTransition(
            action_kind=jnp.asarray(ActionKind.REVEAL_COLOR, dtype=jnp.uint8),
            card_id=jnp.asarray(-1, dtype=jnp.int8),
            target_player=jnp.asarray(0, dtype=jnp.int8),
            clue_value=jnp.asarray(0, dtype=jnp.int8),
            clue_is_color=jnp.asarray(True, dtype=jnp.bool_),
        ),
    )

    assert archive.touched_card_mask[0, :10].tolist() == [
        True,
        True,
        True,
        True,
        True,
        False,
        False,
        False,
        False,
        False,
    ]
    assert int(archive.focus_card_id[0]) == 4
    assert int(archive.information_tokens[1]) == 7
    assert int(archive.card_count) == 10
    assert int(archive.current_player[1]) == 0


def test_play_derives_success_board_change_reveal_and_replacement_draw() -> None:
    """Play outcome is reconstructed from the pre-boundary fireworks state."""

    implementation = ArchiveReplaySpine()
    archive = api.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )
    archive = api.record_transition(
        implementation,
        archive,
        CanonicalTransition(
            action_kind=jnp.asarray(ActionKind.REVEAL_COLOR, dtype=jnp.uint8),
            card_id=jnp.asarray(-1, dtype=jnp.int8),
            target_player=jnp.asarray(0, dtype=jnp.int8),
            clue_value=jnp.asarray(0, dtype=jnp.int8),
            clue_is_color=jnp.asarray(True, dtype=jnp.bool_),
        ),
    )

    archive = api.record_transition(
        implementation,
        archive,
        CanonicalTransition(
            action_kind=jnp.asarray(ActionKind.PLAY, dtype=jnp.uint8),
            card_id=jnp.asarray(0, dtype=jnp.int8),
            target_player=jnp.asarray(-1, dtype=jnp.int8),
            clue_value=jnp.asarray(-1, dtype=jnp.int8),
            clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
        ),
    )

    assert bool(archive.play_successful[1])
    assert int(archive.revealed_identity[1]) == _identity(0, 0)
    assert int(archive.fireworks[2, 0]) == 1
    assert int(archive.card_zone[2, 0]) == int(CardZone.FIREWORK)
    assert int(archive.card_destination[2, 0]) == 0
    assert int(archive.drawn_card_id[1]) == 10
    assert archive.hand_card_ids[2, 0].tolist() == [1, 2, 3, 4, 10]
    assert int(archive.life_tokens[2]) == 3


def test_replay_boundary_requires_the_exact_generation_and_recorded_prefix() -> None:
    """Persisted boundary coordinates cannot be clamped or reused by a game."""

    implementation = ArchiveReplaySpine()
    archive = api.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )

    boundary = implementation.replay_boundary(
        archive,
        ReplayBoundaryRef(
            generation_id=jnp.asarray(17, dtype=jnp.uint32),
            boundary=jnp.asarray(0, dtype=jnp.int16),
        ),
    )

    assert int(boundary.generation_id) == 17
    assert int(boundary.boundary) == 0
    assert boundary.hand_card_ids[1].tolist() == [5, 6, 7, 8, 9]
    with pytest.raises(ValueError, match="Generation"):
        implementation.replay_boundary(
            archive,
            ReplayBoundaryRef(
                generation_id=jnp.asarray(18, dtype=jnp.uint32),
                boundary=jnp.asarray(0, dtype=jnp.int16),
            ),
        )
    with pytest.raises(ValueError, match="recorded prefix"):
        implementation.replay_boundary(
            archive,
            ReplayBoundaryRef(
                generation_id=jnp.asarray(17, dtype=jnp.uint32),
                boundary=jnp.asarray(1, dtype=jnp.int16),
            ),
        )


def test_grounded_repairs_coalesce_and_accumulate_by_evidence_boundary() -> None:
    """Dense repairs intersect allowances and union exclusions monotonically."""

    implementation = ArchiveReplaySpine()
    archive = api.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )
    first = GroundedRepair(
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        available_from_boundary=jnp.asarray(0, dtype=jnp.int16),
        card_id=jnp.asarray(0, dtype=jnp.int8),
        allowed_identity_mask=jnp.asarray((1 << 0) | (1 << 1), dtype=jnp.uint32),
        excluded_identity_mask=jnp.asarray(1 << 2, dtype=jnp.uint32),
    )
    second = first.replace(
        allowed_identity_mask=jnp.asarray((1 << 0) | (1 << 2), dtype=jnp.uint32),
        excluded_identity_mask=jnp.asarray(1 << 3, dtype=jnp.uint32),
    )

    archive = api.admit_grounded_repair(implementation, archive, first)
    archive = api.admit_grounded_repair(implementation, archive, second)

    assert bool(archive.grounded_repair_valid[0, 0])
    assert int(archive.grounded_allowed_identity_mask[0, 0]) == 1 << 0
    assert int(archive.grounded_excluded_identity_mask[0, 0]) == (
        (1 << 2) | (1 << 3)
    )
    assert int(
        implementation.grounded_identity_domain(
            archive,
            ReplayBoundaryRef(
                generation_id=jnp.asarray(17, dtype=jnp.uint32),
                boundary=jnp.asarray(0, dtype=jnp.int16),
            ),
            card_id=0,
        )
    ) == 1 << 0


def test_invalid_grounded_facts_terminate_without_mutating_the_archive() -> None:
    """Wrong generations, pre-birth facts, and contradictions are fatal."""

    implementation = ArchiveReplaySpine()
    archive = api.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )
    archive = api.record_transition(
        implementation,
        archive,
        CanonicalTransition(
            action_kind=jnp.asarray(ActionKind.DISCARD, dtype=jnp.uint8),
            card_id=jnp.asarray(7, dtype=jnp.int8),
            target_player=jnp.asarray(-1, dtype=jnp.int8),
            clue_value=jnp.asarray(-1, dtype=jnp.int8),
            clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
        ),
    )
    tape_before = archive.transition_card_id
    base_repair = GroundedRepair(
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        available_from_boundary=jnp.asarray(1, dtype=jnp.int16),
        card_id=jnp.asarray(10, dtype=jnp.int8),
        allowed_identity_mask=jnp.asarray(1 << 5, dtype=jnp.uint32),
        excluded_identity_mask=jnp.asarray(0, dtype=jnp.uint32),
    )

    with pytest.raises(ValueError, match="precede"):
        api.admit_grounded_repair(
            implementation,
            archive,
            base_repair.replace(available_from_boundary=jnp.asarray(0)),
        )
    with pytest.raises(ValueError, match="invalid identity mask"):
        api.admit_grounded_repair(
            implementation,
            archive,
            base_repair.replace(
                allowed_identity_mask=jnp.asarray(1 << 25, dtype=jnp.uint32)
            ),
        )
    with pytest.raises(ValueError, match="inconsistent empty domain"):
        api.admit_grounded_repair(
            implementation,
            archive,
            base_repair.replace(
                excluded_identity_mask=jnp.asarray(1 << 5, dtype=jnp.uint32)
            ),
        )

    assert archive.grounded_repair_valid.sum() == 0
    assert jnp.array_equal(archive.transition_card_id, tape_before)


def test_last_draw_starts_one_final_turn_per_player_before_terminal() -> None:
    """Deck exhaustion records the complete terminal action before stopping."""

    implementation = ArchiveReplaySpine()
    archive = api.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )

    for _ in range(42):
        pre_boundary = int(archive.transition_count)
        actor = int(archive.current_player[pre_boundary])
        card_id = int(archive.hand_card_ids[pre_boundary, actor, 0])
        archive = api.record_transition(
            implementation,
            archive,
            CanonicalTransition(
                action_kind=jnp.asarray(ActionKind.DISCARD, dtype=jnp.uint8),
                card_id=jnp.asarray(card_id, dtype=jnp.int8),
                target_player=jnp.asarray(-1, dtype=jnp.int8),
                clue_value=jnp.asarray(-1, dtype=jnp.int8),
                clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
            ),
        )

    assert int(archive.draw_cursor) == 40
    assert int(archive.card_count) == 50
    assert archive.grounded_repair_valid.shape == (109, 50)
    assert archive.final_turns_remaining[40:43].tolist() == [2, 1, 0]
    assert not bool(archive.terminal[41])
    assert bool(archive.terminal[42])
    assert bool(archive.terminal_deck_exhausted[42])
    assert int(archive.transition_card_id[41]) >= 0
    with pytest.raises(ValueError, match="terminal"):
        api.record_transition(
            implementation,
            archive,
            CanonicalTransition(
                action_kind=jnp.asarray(ActionKind.DISCARD, dtype=jnp.uint8),
                card_id=jnp.asarray(archive.hand_card_ids[42, 1, 0], dtype=jnp.int8),
                target_player=jnp.asarray(-1, dtype=jnp.int8),
                clue_value=jnp.asarray(-1, dtype=jnp.int8),
                clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
            ),
        )


def test_failed_plays_derive_discard_and_life_terminal_condition() -> None:
    """A third failed play records its reveal and then terminates the archive."""

    implementation = ArchiveReplaySpine()
    archive = api.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )

    for card_id in (5, 3, 6):
        archive = api.record_transition(
            implementation,
            archive,
            CanonicalTransition(
                action_kind=jnp.asarray(ActionKind.PLAY, dtype=jnp.uint8),
                card_id=jnp.asarray(card_id, dtype=jnp.int8),
                target_player=jnp.asarray(-1, dtype=jnp.int8),
                clue_value=jnp.asarray(-1, dtype=jnp.int8),
                clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
            ),
        )

    assert archive.life_tokens[:4].tolist() == [3, 2, 1, 0]
    assert archive.play_successful[:3].tolist() == [False, False, False]
    assert bool(archive.terminal[3])
    assert bool(archive.terminal_life_exhausted[3])
    assert int(archive.card_zone[3, 6]) == int(CardZone.DISCARD)


def test_replaying_the_same_game_and_prefix_is_leafwise_deterministic() -> None:
    """Authority-neutral replay has no hidden source or mutable state."""

    implementation = ArchiveReplaySpine()
    transition = CanonicalTransition(
        action_kind=jnp.asarray(ActionKind.DISCARD, dtype=jnp.uint8),
        card_id=jnp.asarray(7, dtype=jnp.int8),
        target_player=jnp.asarray(-1, dtype=jnp.int8),
        clue_value=jnp.asarray(-1, dtype=jnp.int8),
        clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
    )

    def replay() -> hsm.HSMArchiveState:
        archive = api.initialize_archive(
            implementation,
            generation_id=jnp.asarray(17, dtype=jnp.uint32),
            boundary_zero_game=_boundary_zero_game(),
        )
        return api.record_transition(implementation, archive, transition)

    left_leaves = jax.tree_util.tree_leaves(replay())
    right_leaves = jax.tree_util.tree_leaves(replay())

    assert len(left_leaves) == len(right_leaves)
    assert all(
        bool(jnp.array_equal(left, right))
        for left, right in zip(left_leaves, right_leaves, strict=True)
    )

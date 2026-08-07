"""Physical replay-spine tests through the public HSM archive operations."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group import api
from obl.obl_train.conventions.h_group.archive import (
    ArchiveReplaySpine,
    CardZone,
    ReplayBoundaryRef,
)
from obl.obl_train.conventions.h_group.contract import (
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
    """Callers can select the canonical archive backend without a private import."""

    assert h_group.ArchiveReplaySpine is ArchiveReplaySpine
    assert h_group.ReplayBoundaryRef is ReplayBoundaryRef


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
    hand_identity = jnp.zeros((MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.uint8)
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


def test_boundary_zero_initialization_runs_under_jit() -> None:
    """The real public initializer composes in compiled JAX code."""

    implementation = ArchiveReplaySpine()
    compiled_initialize = jax.jit(
        lambda generation_id, game: api.initialize_archive(
            implementation,
            generation_id=generation_id,
            boundary_zero_game=game,
        )
    )

    archive = compiled_initialize(
        jnp.asarray(17, dtype=jnp.uint32),
        _boundary_zero_game(),
    )

    assert int(archive.generation_id) == 17
    assert int(archive.card_count) == 10
    assert archive.hand_card_ids[0, 1].tolist() == [5, 6, 7, 8, 9]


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
            action_kind=jnp.asarray(ActionKind.DISCARD, dtype=jnp.uint8),
            card_id=jnp.asarray(2, dtype=jnp.int8),
            target_player=jnp.asarray(-1, dtype=jnp.int8),
            clue_value=jnp.asarray(-1, dtype=jnp.int8),
            clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
        ),
    )

    assert int(archive.transition_count) == 2
    assert int(archive.card_count) == 11
    assert archive.hand_card_ids[2, 0].tolist() == [0, 1, 3, 4, 10]
    assert int(archive.card_zone[2, 2]) == int(CardZone.DISCARD)
    assert int(archive.card_destination[2, 2]) == 0
    assert int(archive.card_zone[2, 10]) == int(CardZone.HAND)
    assert int(archive.card_identity[10]) == _standard_deck()[10]
    assert int(archive.card_birth_boundary[10]) == 2
    assert int(archive.current_player[2]) == 1
    assert int(archive.transition_actor[1]) == 0
    assert int(archive.revealed_identity[1]) == _identity(0, 0)
    assert int(archive.drawn_card_id[1]) == 10


def test_discard_at_maximum_information_tokens_is_rejected() -> None:
    """Only accepted standard-Hanabi actions enter the transition tape."""

    implementation = ArchiveReplaySpine()
    archive = api.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )

    with pytest.raises(ValueError, match="maximum information tokens"):
        api.record_transition(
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

    assert int(archive.transition_count) == 0


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("action_kind", jnp.asarray(1.5, dtype=jnp.float32)),
        ("card_id", jnp.asarray([5], dtype=jnp.int8)),
        ("clue_is_color", jnp.asarray(0, dtype=jnp.int8)),
    ),
)
def test_transition_fields_require_their_fixed_scalar_schema(
    field: str,
    value: jnp.ndarray,
) -> None:
    """Malformed transition leaves terminate instead of being coerced."""

    implementation = ArchiveReplaySpine()
    archive = api.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )
    transition = CanonicalTransition(
        action_kind=jnp.asarray(ActionKind.PLAY, dtype=jnp.uint8),
        card_id=jnp.asarray(5, dtype=jnp.int8),
        target_player=jnp.asarray(-1, dtype=jnp.int8),
        clue_value=jnp.asarray(-1, dtype=jnp.int8),
        clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
    ).replace(**{field: value})

    with pytest.raises(ValueError, match="fixed scalar schema"):
        api.record_transition(implementation, archive, transition)

    assert int(archive.transition_count) == 0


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
            action_kind=jnp.asarray(ActionKind.REVEAL_RANK, dtype=jnp.uint8),
            card_id=jnp.asarray(-1, dtype=jnp.int8),
            target_player=jnp.asarray(0, dtype=jnp.int8),
            clue_value=jnp.asarray(0, dtype=jnp.int8),
            clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
        ),
    )

    assert archive.touched_card_mask[0, :10].tolist() == [
        True,
        True,
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    ]
    assert int(archive.focus_card_id[0]) == 0
    rank_one = sum(1 << identity for identity in range(0, 25, 5))
    not_rank_one = ((1 << 25) - 1) ^ rank_one
    assert archive.literal_gotten_before[1, :5].tolist() == [
        True,
        True,
        True,
        False,
        False,
    ]
    assert archive.literal_identity_mask_before[1, 0, :5].tolist() == [
        rank_one,
        rank_one,
        rank_one,
        not_rank_one,
        not_rank_one,
    ]
    assert int(archive.information_tokens[1]) == 7
    assert int(archive.card_count) == 10
    assert int(archive.current_player[1]) == 0


def test_transition_recording_runs_under_jit() -> None:
    """The real public transition reducer composes in compiled JAX code."""

    implementation = ArchiveReplaySpine()
    archive = api.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )
    transition = CanonicalTransition(
        action_kind=jnp.asarray(ActionKind.REVEAL_COLOR, dtype=jnp.uint8),
        card_id=jnp.asarray(-1, dtype=jnp.int8),
        target_player=jnp.asarray(0, dtype=jnp.int8),
        clue_value=jnp.asarray(0, dtype=jnp.int8),
        clue_is_color=jnp.asarray(True, dtype=jnp.bool_),
    )

    result = jax.jit(implementation.record_transition)(archive, transition)

    assert int(result.transition_count) == 1
    assert int(result.focus_card_id[0]) == 0
    assert int(result.information_tokens[1]) == 7


def test_card_transition_recording_runs_under_jit() -> None:
    """Compiled replay derives card movement, draw, and counters."""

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
    transition = CanonicalTransition(
        action_kind=jnp.asarray(ActionKind.DISCARD, dtype=jnp.uint8),
        card_id=jnp.asarray(2, dtype=jnp.int8),
        target_player=jnp.asarray(-1, dtype=jnp.int8),
        clue_value=jnp.asarray(-1, dtype=jnp.int8),
        clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
    )

    result = jax.jit(implementation.record_transition)(archive, transition)

    assert int(result.transition_count) == 2
    assert result.hand_card_ids[2, 0].tolist() == [0, 1, 3, 4, 10]
    assert int(result.card_zone[2, 2]) == int(CardZone.DISCARD)
    assert int(result.information_tokens[2]) == 8


def test_archive_operations_compose_with_jax_batch_and_control_flow() -> None:
    """Archive replay supports vmap, scan, and while-loop composition."""

    implementation = ArchiveReplaySpine()
    game = _boundary_zero_game()
    generations = jnp.asarray((17, 18), dtype=jnp.uint32)
    batched = jax.vmap(
        lambda generation_id: api.initialize_archive(
            implementation,
            generation_id=generation_id,
            boundary_zero_game=game,
        )
    )(generations)
    assert batched.generation_id.tolist() == [17, 18]

    archive = jax.tree_util.tree_map(lambda value: value[0], batched)
    transitions = CanonicalTransition(
        action_kind=jnp.asarray(
            (ActionKind.REVEAL_COLOR, ActionKind.REVEAL_COLOR), dtype=jnp.uint8
        ),
        card_id=jnp.asarray((-1, -1), dtype=jnp.int8),
        target_player=jnp.asarray((0, 1), dtype=jnp.int8),
        clue_value=jnp.asarray((0, 0), dtype=jnp.int8),
        clue_is_color=jnp.asarray((True, True), dtype=jnp.bool_),
    )

    scanned, _ = jax.lax.scan(
        lambda state, transition: (
            implementation.record_transition(state, transition),
            None,
        ),
        archive,
        transitions,
    )
    assert int(scanned.transition_count) == 2

    def record_rank_clue(state: h_group.HSMArchiveState) -> h_group.HSMArchiveState:
        boundary = state.transition_count
        actor = state.current_player[boundary]
        target = (actor + 1) % state.num_players
        card_id = state.hand_card_ids[boundary, target, 0]
        return implementation.record_transition(
            state,
            CanonicalTransition(
                action_kind=jnp.asarray(ActionKind.REVEAL_RANK, dtype=jnp.uint8),
                card_id=jnp.asarray(-1, dtype=jnp.int8),
                target_player=target,
                clue_value=(state.card_identity[card_id] % 5).astype(jnp.int8),
                clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
            ),
        )

    looped = jax.lax.while_loop(
        lambda state: state.transition_count < 2,
        record_rank_clue,
        archive,
    )
    assert int(looped.transition_count) == 2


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


def test_replay_boundary_lookup_runs_under_jit() -> None:
    """Generation-scoped physical lookup composes in compiled JAX code."""

    implementation = ArchiveReplaySpine()
    archive = api.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )
    reference = ReplayBoundaryRef(
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary=jnp.asarray(0, dtype=jnp.int16),
    )

    boundary = jax.jit(implementation.replay_boundary)(archive, reference)

    assert int(boundary.boundary) == 0
    assert boundary.hand_card_ids[1].tolist() == [5, 6, 7, 8, 9]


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
    assert int(archive.grounded_excluded_identity_mask[0, 0]) == ((1 << 2) | (1 << 3))
    assert (
        int(
            implementation.grounded_identity_domain(
                archive,
                ReplayBoundaryRef(
                    generation_id=jnp.asarray(17, dtype=jnp.uint32),
                    boundary=jnp.asarray(0, dtype=jnp.int16),
                ),
                card_id=0,
            )
        )
        == 1 << 0
    )


def test_grounded_repair_admission_runs_under_jit() -> None:
    """The dense Grounded Repair reducer composes in compiled JAX code."""

    implementation = ArchiveReplaySpine()
    archive = api.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )
    repair = GroundedRepair(
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        available_from_boundary=jnp.asarray(0, dtype=jnp.int16),
        card_id=jnp.asarray(0, dtype=jnp.int8),
        allowed_identity_mask=jnp.asarray((1 << 0) | (1 << 1), dtype=jnp.uint32),
        excluded_identity_mask=jnp.asarray(1 << 1, dtype=jnp.uint32),
    )

    result = jax.jit(implementation.admit_grounded_repair)(archive, repair)

    assert bool(result.grounded_repair_valid[0, 0])
    assert int(result.grounded_allowed_identity_mask[0, 0]) == 3
    assert int(result.grounded_excluded_identity_mask[0, 0]) == 2

    reference = ReplayBoundaryRef(
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary=jnp.asarray(0, dtype=jnp.int16),
    )
    compiled_domain = jax.jit(
        lambda value, coordinate: implementation.grounded_identity_domain(
            value,
            coordinate,
            card_id=0,
        )
    )

    assert int(compiled_domain(result, reference)) == 1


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
            action_kind=jnp.asarray(ActionKind.DISCARD, dtype=jnp.uint8),
            card_id=jnp.asarray(2, dtype=jnp.int8),
            target_player=jnp.asarray(-1, dtype=jnp.int8),
            clue_value=jnp.asarray(-1, dtype=jnp.int8),
            clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
        ),
    )
    tape_before = archive.transition_card_id
    base_repair = GroundedRepair(
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        available_from_boundary=jnp.asarray(2, dtype=jnp.int16),
        card_id=jnp.asarray(10, dtype=jnp.int8),
        allowed_identity_mask=jnp.asarray(1 << 5, dtype=jnp.uint32),
        excluded_identity_mask=jnp.asarray(0, dtype=jnp.uint32),
    )

    with pytest.raises(ValueError, match="precede"):
        api.admit_grounded_repair(
            implementation,
            archive,
            base_repair.replace(
                available_from_boundary=jnp.asarray(1, dtype=jnp.int16)
            ),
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

    for _ in range(41):
        pre_boundary = int(archive.transition_count)
        actor = int(archive.current_player[pre_boundary])
        target = (actor + 1) % 2
        target_card = int(archive.hand_card_ids[pre_boundary, target, 0])
        clue_rank = int(archive.card_identity[target_card]) % 5
        archive = api.record_transition(
            implementation,
            archive,
            CanonicalTransition(
                action_kind=jnp.asarray(ActionKind.REVEAL_RANK, dtype=jnp.uint8),
                card_id=jnp.asarray(-1, dtype=jnp.int8),
                target_player=jnp.asarray(target, dtype=jnp.int8),
                clue_value=jnp.asarray(clue_rank, dtype=jnp.int8),
                clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
            ),
        )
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
    assert archive.grounded_repair_valid.shape == (90, 50)
    assert archive.final_turns_remaining[80:83].tolist() == [2, 1, 0]
    assert not bool(archive.terminal[81])
    assert bool(archive.terminal[82])
    assert bool(archive.terminal_deck_exhausted[82])
    assert int(archive.transition_card_id[81]) >= 0
    with pytest.raises(ValueError, match="terminal"):
        api.record_transition(
            implementation,
            archive,
            CanonicalTransition(
                action_kind=jnp.asarray(ActionKind.DISCARD, dtype=jnp.uint8),
                card_id=jnp.asarray(archive.hand_card_ids[82, 1, 0], dtype=jnp.int8),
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

    replacement = api.initialize_archive(
        implementation,
        generation_id=jnp.asarray(18, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )

    assert int(replacement.generation_id) == 18
    assert int(replacement.transition_count) == 0
    assert int(archive.generation_id) == 17
    assert bool(archive.terminal[3])
    assert int(archive.revealed_identity[2]) == _identity(0, 2)


def test_final_transition_and_dense_repair_cells_are_usable() -> None:
    """The 89th transition succeeds and the 90th exceeds the shared bound."""

    implementation = ArchiveReplaySpine()
    archive = api.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )
    final_pre_boundary = 88
    archive = archive.replace(
        transition_count=jnp.asarray(final_pre_boundary, dtype=jnp.int16),
        boundary_valid=archive.boundary_valid.at[final_pre_boundary].set(True),
        current_player=archive.current_player.at[final_pre_boundary].set(
            archive.current_player[0]
        ),
        information_tokens=archive.information_tokens.at[final_pre_boundary].set(8),
        life_tokens=archive.life_tokens.at[final_pre_boundary].set(3),
        hand_card_ids=archive.hand_card_ids.at[final_pre_boundary].set(
            archive.hand_card_ids[0]
        ),
        card_zone=archive.card_zone.at[final_pre_boundary].set(archive.card_zone[0]),
        card_owner_seat=archive.card_owner_seat.at[final_pre_boundary].set(
            archive.card_owner_seat[0]
        ),
        card_slot=archive.card_slot.at[final_pre_boundary].set(archive.card_slot[0]),
        card_destination=archive.card_destination.at[final_pre_boundary].set(
            archive.card_destination[0]
        ),
        fireworks=archive.fireworks.at[final_pre_boundary].set(archive.fireworks[0]),
        discard_counts=archive.discard_counts.at[final_pre_boundary].set(
            archive.discard_counts[0]
        ),
    )
    transition = CanonicalTransition(
        action_kind=jnp.asarray(ActionKind.REVEAL_COLOR, dtype=jnp.uint8),
        card_id=jnp.asarray(-1, dtype=jnp.int8),
        target_player=jnp.asarray(0, dtype=jnp.int8),
        clue_value=jnp.asarray(0, dtype=jnp.int8),
        clue_is_color=jnp.asarray(True, dtype=jnp.bool_),
    )

    archive = api.record_transition(implementation, archive, transition)

    assert int(archive.transition_count) == 89
    assert bool(archive.boundary_valid[89])
    with pytest.raises(ValueError, match="capacity exhausted"):
        api.record_transition(implementation, archive, transition)

    repair = GroundedRepair(
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        available_from_boundary=jnp.asarray(89, dtype=jnp.int16),
        card_id=jnp.asarray(0, dtype=jnp.int8),
        allowed_identity_mask=jnp.asarray(1, dtype=jnp.uint32),
        excluded_identity_mask=jnp.asarray(0, dtype=jnp.uint32),
    )
    archive = api.admit_grounded_repair(implementation, archive, repair)

    assert bool(archive.grounded_repair_valid[89, 0])


def test_replaying_the_same_game_and_prefix_is_leafwise_deterministic() -> None:
    """Authority-neutral replay has no hidden source or mutable state."""

    implementation = ArchiveReplaySpine()
    transition = CanonicalTransition(
        action_kind=jnp.asarray(ActionKind.DISCARD, dtype=jnp.uint8),
        card_id=jnp.asarray(2, dtype=jnp.int8),
        target_player=jnp.asarray(-1, dtype=jnp.int8),
        clue_value=jnp.asarray(-1, dtype=jnp.int8),
        clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
    )

    def replay() -> h_group.HSMArchiveState:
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
        return api.record_transition(implementation, archive, transition)

    left_leaves = jax.tree_util.tree_leaves(replay())
    right_leaves = jax.tree_util.tree_leaves(replay())

    assert len(left_leaves) == len(right_leaves)
    assert all(
        bool(jnp.array_equal(left, right))
        for left, right in zip(left_leaves, right_leaves, strict=True)
    )

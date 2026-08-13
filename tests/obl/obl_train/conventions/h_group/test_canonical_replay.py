"""Behavioral evidence for the durable canonical replay interface."""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group.replay import (
    BoundaryZeroGame,
    CanonicalReplay,
    GroundedRepair,
    HSMEvaluationRequest,
    ReplayBoundaryRef,
)

_FULL_IDENTITY_MASK = (1 << 25) - 1
_MAX_ACTIONS = 51
_MAX_CARDS = 50
_MAX_HAND_SIZE = 5
_MAX_PLAYERS = 5


def _identity_deck_with_prefix(prefix: tuple[int, ...] = ()) -> tuple[int, ...]:
    """Return a complete standard Deck Order with the requested prefix."""

    deck = [
        identity for identity in range(25) for _ in range((3, 2, 2, 2, 1)[identity % 5])
    ]
    for destination, identity in enumerate(prefix):
        source = deck.index(identity, destination)
        deck[destination], deck[source] = deck[source], deck[destination]
    return tuple(deck)


def _boundary_zero_game(prefix: tuple[int, ...] = ()) -> BoundaryZeroGame:
    """Build one two-player authority-neutral initial game."""

    identities = _identity_deck_with_prefix(prefix)
    dealt = 10
    initial_hand_valid = (
        jnp.zeros((_MAX_PLAYERS, _MAX_HAND_SIZE), dtype=jnp.bool_).at[:2].set(True)
    )
    initial_hand_identity = (
        jnp.zeros((_MAX_PLAYERS, _MAX_HAND_SIZE), dtype=jnp.uint8)
        .at[:2]
        .set(jnp.asarray(identities[:dealt], dtype=jnp.uint8).reshape((2, 5)))
    )
    draw_count = _MAX_CARDS - dealt
    draw_pile_valid = (
        jnp.zeros((_MAX_CARDS,), dtype=jnp.bool_).at[:draw_count].set(True)
    )
    draw_pile_identity = (
        jnp.zeros((_MAX_CARDS,), dtype=jnp.uint8)
        .at[:draw_count]
        .set(jnp.asarray(identities[dealt:], dtype=jnp.uint8))
    )
    return BoundaryZeroGame(
        num_players=jnp.asarray(2, dtype=jnp.int8),
        hand_size=jnp.asarray(5, dtype=jnp.int8),
        first_player=jnp.asarray(0, dtype=jnp.int8),
        initial_hand_valid=initial_hand_valid,
        initial_hand_identity=initial_hand_identity,
        draw_pile_valid=draw_pile_valid,
        draw_pile_identity=draw_pile_identity,
    )


def _authority_state(
    actor_identities: tuple[int, ...] = (0, 0, 0, 1, 1),
    visible_identities: tuple[int, ...] = (2, 2, 3, 3, 4),
    *,
    forbidden_value: int = 0,
) -> SimpleNamespace:
    """Build a JAXMARL-shaped authority state with ignored decoy fields."""

    identities = _identity_deck_with_prefix(actor_identities + visible_identities)
    cards = jnp.stack(
        [
            jnp.outer(
                jax.nn.one_hot(identity // 5, 5),
                jax.nn.one_hot(identity % 5, 5),
            )
            for identity in identities
        ]
    )
    return SimpleNamespace(
        player_hands=cards[:10].reshape((2, 5, 5, 5)),
        deck=jnp.zeros_like(cards).at[10:].set(cards[10:]),
        cur_player_idx=jnp.asarray((1, 0), dtype=jnp.int8),
        later_physical_evidence=forbidden_value,
        assumed_convention_compliance=bool(forbidden_value),
        convention_derived_assumption=forbidden_value,
        physical_truth_overlay=forbidden_value,
    )


def _initialize(
    replay: CanonicalReplay,
    generation_id: int,
    *,
    prefix: tuple[int, ...] = (),
):
    """Initialize one replay lane from an explicit Boundary-zero game."""

    return replay.initialize(
        generation_id=jnp.asarray(generation_id, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(prefix),
    )


def _advance(replay: CanonicalReplay, lane, action_id: int):
    """Advance one worked authority-legal Canonical Action ID."""

    return replay.advance(
        lane,
        selected_action_id=jnp.asarray(action_id, dtype=jnp.int8),
    )


def _reference(archive, boundary: int) -> ReplayBoundaryRef:
    """Return one exact generation-scoped Replay Boundary reference."""

    return ReplayBoundaryRef(
        generation_id=archive.generation_id,
        boundary=jnp.asarray(boundary, dtype=jnp.int16),
    )


def _request(
    replay: CanonicalReplay,
    archive,
    *,
    boundary: int,
    perspective_player: int,
) -> HSMEvaluationRequest:
    """Build one observer-relative profiler request for replay inspection."""

    return replay.profile_evaluation_request(
        archive,
        boundary=jnp.asarray(boundary, dtype=jnp.int16),
        perspective_player=jnp.asarray(perspective_player, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((_MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True),
    )


def _prepared_equal(first, second) -> bool:
    """Return whether two durable prepared-boundary values are identical."""

    return bool(
        jax.tree_util.tree_all(jax.tree_util.tree_map(jnp.array_equal, first, second))
    )


@pytest.mark.parametrize(
    ("final_action_id", "expected_zone"),
    ((0, "discard"), (5, "firework")),
    ids=("discard", "firework"),
)
def test_stable_card_id_survives_slot_compaction_and_zone_change(
    final_action_id: int,
    expected_zone: str,
) -> None:
    """Follow one Stable Card from slot one through slot zero into a zone."""

    replay = CanonicalReplay()
    lane = _initialize(replay, 301, prefix=(1, 0))

    assert replay.hand(lane.archive, _reference(lane.archive, 0), player=0) == (
        0,
        1,
        2,
        3,
        4,
    )
    initial = replay.card_location(lane.archive, _reference(lane.archive, 0), card_id=1)
    lane = _advance(replay, lane, 5)
    compacted = replay.card_location(
        lane.archive, _reference(lane.archive, 1), card_id=1
    )
    lane = _advance(replay, lane, 10)
    lane = _advance(replay, lane, final_action_id)
    final = replay.card_location(lane.archive, _reference(lane.archive, 3), card_id=1)

    assert (initial.card_id, initial.zone, initial.player, initial.slot) == (
        1,
        "hand",
        0,
        1,
    )
    assert (compacted.card_id, compacted.zone, compacted.player, compacted.slot) == (
        1,
        "hand",
        0,
        0,
    )
    assert (final.card_id, final.zone, final.player, final.slot) == (
        1,
        expected_zone,
        None,
        None,
    )
    assert replay.hand(lane.archive, _reference(lane.archive, 3), player=0) == (
        2,
        3,
        4,
        10,
        11,
    )
    assert replay.accepted_action_ids(lane.archive) == (5, 10, final_action_id)


def test_replay_chronology_remains_independent_across_interleaved_lanes() -> None:
    """Interleaving immutable lanes cannot mix their accepted chronology."""

    replay = CanonicalReplay()
    first = _initialize(replay, 401, prefix=(1, 0))
    second = _initialize(replay, 402, prefix=(1, 0))
    isolated_second = _advance(replay, _initialize(replay, 402, prefix=(1, 0)), 5)

    first = _advance(replay, first, 5)
    second = _advance(replay, second, 5)
    first = _advance(replay, first, 10)

    assert replay.accepted_action_ids(first.archive) == (5, 10)
    assert replay.accepted_action_ids(second.archive) == (5,)
    assert replay.accepted_action_ids(isolated_second.archive) == (5,)
    assert replay.hand(
        second.archive, _reference(second.archive, 1), player=0
    ) == replay.hand(
        isolated_second.archive,
        _reference(isolated_second.archive, 1),
        player=0,
    )
    assert int(first.archive.generation_id) == 401
    assert int(second.archive.generation_id) == 402


def test_grounded_repair_is_scoped_and_reaches_observer_preparation() -> None:
    """A valid repair narrows one eligible card without rewriting history."""

    replay = CanonicalReplay()
    lane = _advance(replay, _initialize(replay, 701), 10)
    archive = lane.archive
    request = _request(replay, archive, boundary=1, perspective_player=1)
    baseline_card = replay.observer_identity_domain(archive, request, card_id=5)
    baseline_neighbor = replay.observer_identity_domain(archive, request, card_id=6)
    allowed = (1 << 2) | (1 << 3)
    repaired = replay.admit_grounded_repair(
        archive,
        GroundedRepair(
            generation_id=archive.generation_id,
            available_from_boundary=jnp.asarray(1, dtype=jnp.int16),
            card_id=jnp.asarray(5, dtype=jnp.int8),
            allowed_identity_mask=jnp.asarray(allowed, dtype=jnp.uint32),
            excluded_identity_mask=jnp.asarray(0, dtype=jnp.uint32),
        ),
    )

    assert (
        replay.grounded_identity_domain(repaired, _reference(repaired, 0), card_id=5)
        == _FULL_IDENTITY_MASK
    )
    assert (
        replay.grounded_identity_domain(repaired, _reference(repaired, 1), card_id=5)
        == allowed
    )
    assert replay.observer_identity_domain(repaired, request, card_id=5) == allowed
    assert (
        replay.observer_identity_domain(repaired, request, card_id=6)
        == baseline_neighbor
    )
    assert baseline_card != allowed


@pytest.mark.parametrize(
    ("generation_id", "boundary", "allowed", "message"),
    (
        (703, 1, 1 << 2, "Generation ID"),
        (702, 2, 1 << 2, "outside the recorded prefix"),
        (702, 1, 1 << 3, "inconsistent empty domain"),
    ),
    ids=("wrong-generation", "future-boundary", "wrong-physical-truth"),
)
def test_grounded_repair_rejects_invalid_scope_and_truth(
    generation_id: int,
    boundary: int,
    allowed: int,
    message: str,
) -> None:
    """Grounded Repair admission rejects invalid scope and physical truth."""

    replay = CanonicalReplay()
    archive = _advance(replay, _initialize(replay, 702), 10).archive
    repair = GroundedRepair(
        generation_id=jnp.asarray(generation_id, dtype=jnp.uint32),
        available_from_boundary=jnp.asarray(boundary, dtype=jnp.int16),
        card_id=jnp.asarray(5, dtype=jnp.int8),
        allowed_identity_mask=jnp.asarray(allowed, dtype=jnp.uint32),
        excluded_identity_mask=jnp.asarray(0, dtype=jnp.uint32),
    )

    with pytest.raises(ValueError, match=message):
        replay.admit_grounded_repair(archive, repair)


def test_terminal_transition_precedes_archive_generation_replacement() -> None:
    """Reset retains the terminal completed lane and starts Boundary zero anew."""

    replay = CanonicalReplay()
    lane = _initialize(replay, 801, prefix=(1, 2, 0, 0, 1, 6))
    lane = _advance(replay, lane, 5)
    lane = _advance(replay, lane, 5)

    result = replay.advance_with_reset(
        lane,
        selected_action_id=jnp.asarray(5, dtype=jnp.int8),
        reset_requested=jnp.asarray(True, dtype=jnp.bool_),
        reset_generation_id=jnp.asarray(802, dtype=jnp.uint32),
        reset_authority_state=_authority_state(),
    )
    completed = replay.boundary(
        result.completed_lane.archive,
        _reference(result.completed_lane.archive, 3),
    )

    assert replay.accepted_action_ids(result.completed_lane.archive) == (5, 5, 5)
    assert bool(completed.terminal)
    assert int(completed.life_tokens) == 0
    assert int(result.completed_lane.archive.generation_id) == 801
    assert replay.accepted_action_ids(result.active_lane.archive) == ()
    assert int(result.active_lane.archive.generation_id) == 802
    assert bool(result.generation_was_reset)


def test_forbidden_authority_inputs_are_inert_with_visible_control() -> None:
    """Hidden truth and semantic/overlay decoys cannot alter preparation."""

    def prepare(state: SimpleNamespace):
        """Normalize and prepare one observer-equivalent authority state."""

        replay = CanonicalReplay()
        lane = replay.initialize_from_authority(
            generation_id=jnp.asarray(901, dtype=jnp.uint32),
            authority_state=state,
        )
        return replay.prepare(
            lane.archive,
            _request(replay, lane.archive, boundary=0, perspective_player=0),
        )

    visible_hand = (1, 2, 5, 3, 4)
    baseline = prepare(
        _authority_state((5, 6, 7, 8, 9), visible_hand, forbidden_value=0)
    )
    forbidden_variant = prepare(
        _authority_state((10, 11, 12, 13, 14), visible_hand, forbidden_value=15)
    )
    visible_control = prepare(
        _authority_state((5, 6, 7, 8, 9), (5, 5, 6, 7, 8), forbidden_value=0)
    )

    assert _prepared_equal(baseline, forbidden_variant)
    assert not _prepared_equal(baseline, visible_control)


def test_later_transition_evidence_is_masked_from_earlier_preparation() -> None:
    """A later accepted clue cannot alter Boundary-zero preparation."""

    replay = CanonicalReplay()
    boundary_zero = _initialize(replay, 902)
    later_clue = _advance(replay, boundary_zero, 10)
    request = _request(
        replay,
        boundary_zero.archive,
        boundary=0,
        perspective_player=0,
    )

    before = replay.prepare(boundary_zero.archive, request)
    after = replay.prepare(later_clue.archive, request)

    assert _prepared_equal(before, after)

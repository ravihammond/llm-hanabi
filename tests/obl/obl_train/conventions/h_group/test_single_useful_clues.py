"""A focused useful promise can make every other touched card Trash."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group import HSM
from obl.obl_train.conventions.h_group.machine import _evaluate_actions_profiled
from obl.obl_train.conventions.h_group.profiler.inspection import inspect_boundary
from obl.obl_train.conventions.h_group.profiler.text import render_boundary
from obl.obl_train.conventions.h_group.topology import Topology
from obl.obl_train.conventions.h_group.types import CardNoteKind, RouteKind
from tests.obl.obl_train.conventions.h_group.test_profiler import (
    _boundary_config,
    _note,
)
from tests.obl.obl_train.conventions.h_group.test_semantic_examples import (
    _after_clue,
    _authority_boundary,
    _card,
)

PREFIX = (
    28,
    7,
    9,
    4,
    14,
    46,
    4,
    12,
    5,
    26,
    16,
    5,
    0,
    7,
    4,
    23,
    31,
    6,
    2,
    7,
    29,
    7,
    5,
    2,
    13,
    0,
)


def _duplicate_boundary() -> object:
    """Build two known G2s with only one retained useful-card promise."""

    authority = _authority_boundary(
        2,
        {0: (0, 5, 10, 15, 20), 1: (11, 11, 2, 7, 17)},
        fireworks=(2, 2, 1, 2, 2),
    )
    authority = _after_clue(authority, target=1, rank=1)
    return _after_clue(authority, target=1, color=2)


def _single_useful_boundary(side_identity: int = 11) -> object:
    """Leave G2 as the only useful rank two with slot two as the clue focus."""

    return _authority_boundary(
        2,
        {0: (0, 5, 10, 15, 20), 1: (2, side_identity, 11, 7, 17)},
        fireworks=(2, 2, 1, 2, 2),
    )


def _promise_copy(
    state: object, owner: int, slot: int, identity: int, *, batch: int = 0
) -> object:
    """Retain a useful promise in every initial observer root."""

    return state.replace(
        good_touch_card_id=state.good_touch_card_id.at[batch, 0].set(
            state.hand_card_ids[batch, owner, slot]
        ),
        good_touch_identity_mask=state.good_touch_identity_mask.at[batch, 0].set(
            1 << identity
        ),
        good_touch_variant_bits=state.good_touch_variant_bits.at[batch, 0].set(3),
    )


def _trash_side_boundary(kind: str) -> object:
    """Build played, blocked, or externally promised rank-two side cards."""

    identity = {"played": 1, "blocked": 6, "promised": 21}[kind]
    authority = _single_useful_boundary(identity)
    if kind == "blocked":
        return authority.replace(
            fireworks=authority.fireworks.at[0, 1].set(0),
            score=authority.score - 2,
            discard_pile=authority.discard_pile.at[0, :3, 1, 0].set(1),
            player_hands=authority.player_hands.at[0, 0, 1].set(_card(8)),
        )
    if kind == "promised":
        return authority.replace(
            fireworks=authority.fireworks.at[0, 4, 1].set(0),
            score=authority.score - 1,
            player_hands=authority.player_hands.at[0, 0, 0].set(_card(21)),
            card_knowledge=authority.card_knowledge.at[0, 0, 0].set(
                jax.nn.one_hot(21, 25)
            ),
            ranks_revealed=authority.ranks_revealed.at[0, 0, 0, 1].set(1),
        )
    return authority


def _additional_observer_variant(state: object) -> object:
    """Retain a second compatible interpretation for the first observer."""

    return state.replace(
        variant_outer=state.variant_outer.at[0, 2].set(0),
        variant_guard_masks=state.variant_guard_masks.at[0, 2].set(
            state.variant_guard_masks[0, 0]
        ),
        variant_early_game=state.variant_early_game.at[0, 2].set(True),
    )


@pytest.mark.jax
def test_promised_copy_stays_playable_beside_a_clued_duplicate() -> None:
    """The promised G2 plays while its literally identified duplicate discards."""

    authority = _duplicate_boundary()
    machine = HSM(Topology.standard(2))
    state = machine.initialize(authority)
    state = _promise_copy(state, 1, 0, 11)
    result = machine.evaluate_actions(
        state, authority, jnp.asarray([[5, 6, 1]]), jnp.asarray([[True] * 3])
    )

    assert result.capacity_overflow.tolist() == [[False, False, False]]
    assert result.follows.tolist() == [[True, False, True]]
    assert result.violations.tolist() == [[False, True, False]]


@pytest.mark.jax
def test_rank_two_clue_reserves_green_two_and_marks_its_side_trash() -> None:
    """Bob's clue identifies Cathy's G2 focus and the redundant touched R2."""

    before = inspect_boundary(
        replace(_boundary_config(), turn=26, preset_actions=PREFIX)
    )
    clue = next(row for row in before.actions if row["action_id"] == 29)
    assert clue["follows"] and clue["good_touch"]
    assert clue["focus_slot"] == 3
    assert clue["play_meaning"] and clue["direct_route"]

    after = inspect_boundary(
        replace(_boundary_config(), turn=27, preset_actions=(*PREFIX, 29))
    )
    cards = {row["hand_slot"]: row for row in after.beliefs if row["seat"] == 2}
    assert _note(cards[3], "Good Touch")["possibilities"] == "G2"
    assert _note(cards[3], "Play")["possibilities"] == "G2"
    assert _note(cards[2], "Grounded")["possibilities"] == "R2,Y2,G2,W2"
    assert _note(cards[2], "Trash")["possibilities"] == "R2,Y2,G2,W2"
    assert {note["label"] for note in cards[2]["notes"]} == {"Grounded", "Trash"}
    actions = {row["action_id"]: row for row in after.actions}
    assert actions[7]["follows"] and actions[6]["violations"]
    assert actions[2]["follows"] and actions[2]["known_trash"]
    assert after.hsm_call_count == 1
    assert not after.existing_capacity_overflow
    assert after.hsm_state_bytes == 5013
    assert (
        "Card 2 (R2):\n  Grounded: R2,Y2,G2,W2\n  Trash: R2,Y2,G2,W2\nCard 3"
        in render_boundary(after)
    )


@pytest.mark.jax
def test_duplicate_green_twos_reserve_only_the_focused_copy() -> None:
    """A rank-two clue can identify which of two G2s supplies the useful copy."""

    authority = _single_useful_boundary()
    machine = HSM(Topology.standard(2))
    after = _after_clue(authority, target=1, rank=1)
    update = jax.jit(machine.step_selected)(
        machine.initialize(authority),
        authority,
        after,
        jnp.asarray([16]),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    assert update.follows.tolist() == [True]
    assert update.violations.tolist() == [False]
    assert update.capacity_overflow.tolist() == [False]
    response = jax.jit(machine.evaluate_actions)(
        update.next_state,
        after,
        jnp.asarray([[7, 6, 1]]),
        jnp.asarray([[True] * 3]),
    )
    assert response.follows.tolist() == [[True, False, True]]
    assert response.violations.tolist() == [[False, True, False]]


@pytest.mark.jax
def test_every_trash_source_supports_the_same_batched_clue_inference() -> None:
    """Played, blocked, and promised sides all leave only the useful G2 focus."""

    boundaries = [
        _trash_side_boundary(kind) for kind in ("played", "blocked", "promised")
    ]
    authority = jax.tree.map(lambda *values: jnp.concatenate(values), *boundaries)
    after = jax.tree.map(
        lambda *values: jnp.concatenate(values),
        *[_after_clue(boundary, target=1, rank=1) for boundary in boundaries],
    )
    machine = HSM(Topology.standard(2))
    state = _promise_copy(machine.initialize(authority), 0, 0, 21, batch=2)
    update = jax.jit(machine.step_selected)(
        state,
        authority,
        after,
        jnp.full((3,), 16),
        jnp.ones(3, dtype=bool),
        jnp.zeros(3, dtype=bool),
    )
    assert update.follows.tolist() == [True, True, True]
    assert update.capacity_overflow.tolist() == [False, False, False]
    response = jax.jit(machine.evaluate_actions)(
        update.next_state,
        after,
        jnp.asarray([[7, 6, 1]] * 3),
        jnp.ones((3, 3), dtype=bool),
    )
    assert response.follows.tolist() == [[True, False, True]] * 3
    assert response.violations.tolist() == [[False, True, False]] * 3


@pytest.mark.jax
@pytest.mark.parametrize("reason", ("future-useful", "promised-focus", "all-trash"))
def test_single_useful_exception_requires_a_new_unique_useful_focus(
    reason: str,
) -> None:
    """Visible G2 alone cannot justify side Trash or displace an older promise."""

    authority = _single_useful_boundary(1)
    if reason == "future-useful":
        authority = authority.replace(
            fireworks=authority.fireworks.at[0, 4].set(0), score=authority.score - 2
        )
    elif reason == "all-trash":
        authority = authority.replace(
            fireworks=authority.fireworks.at[0, 2, 1].set(1), score=authority.score + 1
        )
    else:
        authority = authority.replace(
            player_hands=authority.player_hands.at[0, 0, 0].set(_card(11))
        )
    machine = HSM(Topology.standard(2))
    state = machine.initialize(authority)
    if reason == "promised-focus":
        state = _promise_copy(state, 0, 0, 11)
    result = jax.jit(machine.evaluate_actions)(
        state, authority, jnp.asarray([[16]]), jnp.asarray([[True]])
    )
    assert result.follows.tolist() == [[False]]
    assert result.violations.tolist() == [[True]]
    assert result.capacity_overflow.tolist() == [[False]]


@pytest.mark.jax
def test_a_useful_identity_in_another_observer_variant_vetoes_the_exception() -> None:
    """A possible useful W2 prevents the receiver from inferring only G2."""

    authority = _authority_boundary(
        2,
        {0: (16, 2, 7, 12, 22), 1: (3, 1, 11, 8, 23)},
        fireworks=(2, 2, 1, 1, 2),
    )
    machine = HSM(Topology.standard(2))
    state = _additional_observer_variant(machine.initialize(authority))
    state = _promise_copy(state, 0, 0, 16).replace(
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(1)
    )
    profiled = jax.jit(_evaluate_actions_profiled, static_argnums=(4,))(
        state, authority, jnp.asarray([[16]]), jnp.asarray([[True]]), machine.topology
    )
    assert profiled.result.follows.tolist() == [[False]]
    assert profiled.result.violations.tolist() == [[True]]
    assert profiled.result.capacity_overflow.tolist() == [[False]]
    assert profiled.evidence.good_touch.tolist() == [[False]]
    trash = int(profiled.evidence.card_note_masks[0, 1, 2, CardNoteKind.TRASH])
    assert not trash & (1 << 16)


@pytest.mark.jax
def test_side_trash_must_hold_in_every_compatible_interpretation() -> None:
    """A side that could still supply B2 cannot be excused as known Trash."""

    authority = _authority_boundary(
        2,
        {0: (21, 2, 7, 12, 17), 1: (3, 21, 11, 8, 23)},
        fireworks=(2, 2, 1, 2, 1),
    )
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 1, 2].set(jax.nn.one_hot(11, 25))
    )
    machine = HSM(Topology.standard(2))
    state = _additional_observer_variant(machine.initialize(authority))
    state = _promise_copy(state, 0, 0, 21).replace(
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(1)
    )
    result = jax.jit(machine.evaluate_actions)(
        state, authority, jnp.asarray([[16]]), jnp.asarray([[True]])
    )
    assert result.follows.tolist() == [[False]]
    assert result.violations.tolist() == [[True]]
    assert result.capacity_overflow.tolist() == [[False]]


@pytest.mark.jax
def test_disagreeing_foci_do_not_reserve_a_useful_copy() -> None:
    """A retained Finesse changes one interpretation's focus, blocking the clue."""

    authority = _authority_boundary(
        2,
        {0: (0, 5, 12, 15, 20), 1: (11, 11, 3, 8, 23)},
        fireworks=(2, 2, 1, 2, 2),
    )
    machine = HSM(Topology.standard(2))
    original = machine.initialize(authority)
    state = _additional_observer_variant(original)
    state = state.replace(
        route_variant_bits=state.route_variant_bits.at[0, 0].set(4),
        route_focus_card_id=state.route_focus_card_id.at[0, 0].set(2),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(1 << 12),
        route_final_kind=state.route_final_kind.at[0, 0].set(int(RouteKind.PLAY)),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, 0, 0, 0].set(5),
        route_candidate_counts=state.route_candidate_counts.at[0, 0, 0].set(1),
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks.at[
            0, 0, 0
        ].set(1 << 11),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 0, 0].set(
            int(RouteKind.FINESSE)
        ),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, 0, 0].set(1),
        route_prerequisite_count=state.route_prerequisite_count.at[0, 0].set(1),
    )
    evaluate = jax.jit(machine.evaluate_actions)
    arguments = (authority, jnp.asarray([[16]]), jnp.asarray([[True]]))
    assert evaluate(original, *arguments).follows.tolist() == [[True]]
    result = evaluate(state, *arguments)
    assert result.follows.tolist() == [[False]]
    assert result.violations.tolist() == [[True]]
    assert result.capacity_overflow.tolist() == [[False]]


@pytest.mark.jax
def test_single_useful_clue_does_not_commit_partial_meanings_on_overflow() -> None:
    """A full fact store leaves the accepted clue literal and records overflow."""

    authority = _single_useful_boundary()
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 0, 0].set(_card(2))
    )
    machine = HSM(Topology.standard(2))
    state = machine.initialize(authority)
    state = state.replace(
        good_touch_card_id=jnp.zeros_like(state.good_touch_card_id),
        good_touch_identity_mask=jnp.full_like(state.good_touch_identity_mask, 1 << 2),
        good_touch_variant_bits=jnp.full_like(state.good_touch_variant_bits, 3),
    )
    after = _after_clue(authority, target=1, rank=1)
    update = jax.jit(machine.step_selected)(
        state,
        authority,
        after,
        jnp.asarray([16]),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    assert update.follows.tolist() == [False]
    assert update.violations.tolist() == [False]
    assert update.capacity_overflow.tolist() == [True]
    assert update.next_state.capacity_overflow.tolist() == [True]
    assert jnp.array_equal(
        update.next_state.good_touch_card_id, state.good_touch_card_id
    )
    assert jnp.array_equal(
        update.next_state.route_variant_bits, state.route_variant_bits
    )

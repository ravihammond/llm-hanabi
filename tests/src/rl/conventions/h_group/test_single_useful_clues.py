# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check clues that touch one useful card and redundant side cards.

Build hands with duplicate, played, blocked, or promised cards and compare the
resulting clue and response actions. Check agreement across observer views and
avoid adding partial meanings when storage fills.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import semantic_model
from rl.hsm_profiler import boundary_inspection
from rl.hsm_profiler import report_text
from tests.src.rl.hsm_profiler import (
    profiler_test_support as profiler_cases,
)
from tests.src.rl.conventions.h_group import (
    semantic_test_fixtures as semantic_cases,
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
    """Build a hand with two clued copies of green two.

    Create a two-player position where green two is playable and place two
    copies at the start of the second hand. Apply rank-two and green clues to
    establish their literal knowledge.

    Returns:
        A one-game authority state containing the doubly clued green-two copies.
    """

    # Prepare the hand containing two separately clued copies of green two.
    authority = semantic_cases.authority_boundary(
        2,
        {0: (0, 5, 10, 15, 20), 1: (11, 11, 2, 7, 17)},
        fireworks=(2, 2, 1, 2, 2),
    )
    authority = semantic_cases.after_clue(authority, target=1, rank=1)
    return semantic_cases.after_clue(authority, target=1, color=2)


def _single_useful_boundary(side_identity: int = 11) -> object:
    """Build the hand used for single-useful rank-two clues.

    Set the fireworks so green two is the next green play and place it in the
    second hand beside the chosen side card. Keep the other hands and cards
    fixed across the clue cases.

    Args:
        side_identity: Identity index placed in the second hand's slot one;
            defaults to another green two.

    Returns:
        A one-game two-player authority state before the rank-two clue.
    """

    # Prepare the recipient hand used to distinguish single-useful rank-two clues.
    return semantic_cases.authority_boundary(
        2,
        {0: (0, 5, 10, 15, 20), 1: (2, side_identity, 11, 7, 17)},
        fireworks=(2, 2, 1, 2, 2),
    )


def _promise_copy(
    state: object, owner: int, slot: int, identity: int, *, batch: int = 0
) -> object:
    """Attach a Good Touch promise to one physical card.

    Replace the first Good Touch record in the chosen game with the selected
    hand card and identity bit. Assign the promise to the first two variants so
    duplicate-copy tests can reserve that identity.

    Args:
        state: HSM state whose first Good Touch record is replaced.
        owner: Physical player seat holding the promised card.
        slot: Hand slot containing the promised card.
        identity: Identity index promised for that card.
        batch: Game index at which to write the promise.

    Returns:
        A replaced state with the chosen card, identity mask, and membership
        bits in its first Good Touch record.
    """

    # Attach the useful promise to the chosen physical card.
    return state.replace(
        good_touch_card_id=state.good_touch_card_id.at[batch, 0].set(
            state.hand_card_ids[batch, owner, slot]
        ),
        good_touch_identity_mask=state.good_touch_identity_mask.at[
            batch, 0
        ].set(1 << identity),
        good_touch_variant_bits=state.good_touch_variant_bits.at[batch, 0].set(
            3
        ),
    )


def _trash_side_boundary(kind: str) -> object:
    """Build a clue case with a chosen reason for side-card Trash.

    Choose an already played red two, a blocked yellow two, or a blue two with
    another known copy. Adjust fireworks, discards, or the other hand as needed
    for the selected case.

    Args:
        kind: Trash case: played, blocked, or promised. The promised case needs
            a Good Touch record added by the caller.

    Returns:
        A one-game authority state containing the requested side-card case.
    """

    # Prepare the clue boundary with the requested source of side-card Trash knowledge.
    identity = {"played": 1, "blocked": 6, "promised": 21}[kind]
    authority = _single_useful_boundary(identity)
    if kind == "blocked":
        return authority.replace(
            fireworks=authority.fireworks.at[0, 1].set(0),
            score=authority.score - 2,
            discard_pile=authority.discard_pile.at[0, :3, 1, 0].set(1),
            player_hands=authority.player_hands.at[0, 0, 1].set(
                semantic_cases.card(8)
            ),
        )
    if kind == "promised":
        return authority.replace(
            fireworks=authority.fireworks.at[0, 4, 1].set(0),
            score=authority.score - 1,
            player_hands=authority.player_hands.at[0, 0, 0].set(
                semantic_cases.card(21)
            ),
            card_knowledge=authority.card_knowledge.at[0, 0, 0].set(
                jax.nn.one_hot(21, 25)
            ),
            ranks_revealed=authority.ranks_revealed.at[0, 0, 0, 1].set(1),
        )
    return authority


def _additional_observer_variant(state: object) -> object:
    """Add a second view for observer zero.

    Copy the first variant's guard masks into variant row two and give it the
    same outer observer. Leave all existing route and Good Touch memberships
    unchanged.

    Args:
        state: HSM state whose third variant row is available for the copied
            view.

    Returns:
        A replaced state with variant row two assigned to observer zero.
    """

    # Clone an observer-zero interpretation before applying its alternative
    # restrictions.
    return state.replace(
        variant_outer=state.variant_outer.at[0, 2].set(0),
        variant_guard_masks=state.variant_guard_masks.at[0, 2].set(
            state.variant_guard_masks[0, 0]
        ),
    )


@pytest.mark.jax
def test_promised_copy_stays_playable_beside_a_clued_duplicate() -> None:
    """Check the promised copy and its clued duplicate separately.

    Reserve the first of two clued green twos with a Good Touch promise. Require
    playing that copy and discarding the duplicate to follow, while playing the
    duplicate violates without overflowing.
    """

    # Inspect the promised green two and its clued duplicate as separate physical cards.
    authority = _duplicate_boundary()
    machine = h_group.HSM(game_topology.Topology.standard(2))
    state = machine.initialize(authority)
    state = _promise_copy(state, 1, 0, 11)
    result = machine.evaluate_actions(
        state, authority, jnp.asarray([[5, 6, 1]]), jnp.asarray([[True] * 3])
    )

    assert result.capacity_overflow.tolist() == [[False, False, False]]
    assert result.follows.tolist() == [[True, False, True]]
    assert result.violations.tolist() == [[False, True, False]]


@pytest.mark.jax
def test_rank_two_clue_reserves_green_two_and_marks_its_side_discardable() -> None:
    """Check a recorded rank-two clue and its redundant side card.

    Replay the preset history and give action 29, then compare the green-two
    focus and fully redundant side-card notes. Check the follow and violation
    actions, distinct Trash/Duplicated text, state size, and clear overflow flags.
    """

    # Accept the rank-two clue and inspect its useful reservation and redundant side
    # card.
    before = boundary_inspection.inspect_boundary(
        dataclasses.replace(
            profiler_cases.boundary_config(), turn=26, preset_actions=PREFIX
        )
    )
    clue = next(row for row in before.actions if row["action_id"] == 29)
    assert clue["follows"] and clue["good_touch"]
    assert clue["focus_slot"] == 3
    assert clue["play_meaning"] and clue["direct_route"]

    after = boundary_inspection.inspect_boundary(
        dataclasses.replace(
            profiler_cases.boundary_config(),
            turn=27,
            preset_actions=(*PREFIX, 29),
        )
    )
    cards = {row["hand_slot"]: row for row in after.beliefs if row["seat"] == 2}
    assert profiler_cases.note(cards[3], "Good Touch")["possibilities"] == "G2"
    assert profiler_cases.note(cards[3], "Play")["possibilities"] == "G2"
    assert (
        profiler_cases.note(cards[2], "Grounded")["possibilities"]
        == "R2,Y2,G2,W2"
    )
    # R2, Y2 and W2 are already played. G2 is still useful, but the focus
    # reserves its independent copy, making the side card's G2 Duplicated.
    assert profiler_cases.note(cards[2], "Trash")["possibilities"] == "R2,Y2,W2"
    assert profiler_cases.note(cards[2], "Duplicated")["possibilities"] == "G2"
    assert {note["label"] for note in cards[2]["notes"]} == {
        "Grounded",
        "Trash",
        "Duplicated",
    }
    actions = {row["action_id"]: row for row in after.actions}
    assert actions[7]["follows"] and actions[6]["violations"]
    assert actions[2]["follows"] and actions[2]["known_trash"]
    assert after.hsm_call_count == 1
    assert not after.existing_capacity_overflow
    # Count the documented compact layout: hands, 32 observers and their guards,
    # two flags, 64 touch records, relationship words, and 64 four-stage Routes.
    players, hand = after.num_players, after.hand_size
    expected_bytes = (players * hand + 32 * (1 + 4 * hand) + 2 + 64 * 10
                      + 50 * (players - 1) * 4 * 4 + 64 * (51 + 4 * hand))
    assert after.hsm_state_bytes == expected_bytes
    assert (
        "Card 2 (R2):\n  Grounded: R2,Y2,G2,W2\n  Trash: R2,Y2,W2\n"
        "  Duplicated: G2\n  Clued ✓\nCard 3"
        in report_text.render_boundary(after)
    )


@pytest.mark.jax
def test_duplicate_green_twos_reserve_only_the_focused_copy() -> None:
    """Check that a rank-two clue reserves one of two green twos.

    Apply the selected clue through the compiled step and require it to follow
    without overflow. Evaluate the response to confirm that only the focused
    copy can be played and the duplicate can be discarded.
    """

    # Clue the duplicate green twos and require the useful promise to belong only to the
    # focus.
    authority = _single_useful_boundary()
    machine = h_group.HSM(game_topology.Topology.standard(2))
    after = semantic_cases.after_clue(authority, target=1, rank=1)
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
    """Check the same clue across three reasons for side-card Trash.

    Batch the played, blocked, and promised side-card positions and add the
    promised-copy record to the third game. Apply the clue and compare the same
    following play, violating duplicate play, and following discard in every
    game.
    """

    # Batch the three Trash explanations and compare their resulting clue meanings.
    boundaries = [
        _trash_side_boundary(kind) for kind in ("played", "blocked", "promised")
    ]
    authority = jax.tree.map(
        lambda *values: jnp.concatenate(values), *boundaries
    )
    after = jax.tree.map(
        lambda *values: jnp.concatenate(values),
        *[
            semantic_cases.after_clue(boundary, target=1, rank=1)
            for boundary in boundaries
        ],
    )
    machine = h_group.HSM(game_topology.Topology.standard(2))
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
@pytest.mark.parametrize(
    "reason", ("future-useful", "promised-focus", "all-trash")
)
def test_single_useful_exception_requires_a_new_unique_useful_focus(
    reason: str,
) -> None:
    """Check cases that prevent the single-useful clue exception.

    Modify the common hand so a side card remains useful, the focus identity is
    already promised, or every touched card is Trash. Require the rank-two clue
    to violate without a follow result or overflow.

    Args:
        reason: Case that defeats the exception: future-useful, promised-focus,
            or all-trash.
    """

    # Vary the focus conditions and reject the exception without a new unique useful
    # card.
    authority = _single_useful_boundary(1)
    if reason == "future-useful":
        authority = authority.replace(
            fireworks=authority.fireworks.at[0, 4].set(0),
            score=authority.score - 2,
        )
    elif reason == "all-trash":
        authority = authority.replace(
            fireworks=authority.fireworks.at[0, 2, 1].set(1),
            score=authority.score + 1,
        )
    else:
        authority = authority.replace(
            player_hands=authority.player_hands.at[0, 0, 0].set(
                semantic_cases.card(11)
            )
        )
    machine = h_group.HSM(game_topology.Topology.standard(2))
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
def test_useful_identity_in_another_variant_vetoes_exception() -> None:
    """Check that another view can keep a side identity useful.

    Add a second view for observer zero and promise white two only in the first
    view. Require the rank-two clue to violate and its reported Duplicated mask to
    exclude the identity that remains useful in the other view.
    """

    # Keep a side identity useful in an alternative interpretation and reject the shared
    # exception.
    authority = semantic_cases.authority_boundary(
        2,
        {0: (16, 2, 7, 12, 22), 1: (3, 1, 11, 8, 23)},
        fireworks=(2, 2, 1, 1, 2),
    )
    machine = h_group.HSM(game_topology.Topology.standard(2))
    state = _additional_observer_variant(machine.initialize(authority))
    state = _promise_copy(state, 0, 0, 16).replace(
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(1)
    )
    profiled = jax.jit(
        semantic_model.evaluate_actions_profiled, static_argnums=(4,)
    )(
        state,
        authority,
        jnp.asarray([[16]]),
        jnp.asarray([[True]]),
        machine.topology,
    )
    assert profiled.result.follows.tolist() == [[False]]
    assert profiled.result.violations.tolist() == [[True]]
    assert profiled.result.capacity_overflow.tolist() == [[False]]
    assert profiled.evidence.good_touch.tolist() == [[False]]
    duplicated = int(
        profiled.evidence.card_note_masks[0, 1, 2, hsm_types.CardNoteKind.DUPLICATED]
    )
    assert not duplicated & (1 << 16)


@pytest.mark.jax
def test_side_trash_must_hold_in_every_compatible_interpretation() -> None:
    """Check that side-card Trash agrees across compatible views.

    Give the focus exact green-two knowledge and promise the duplicate blue two
    in only one observer view. Require the clue to violate because the other
    view still allows a useful side card.
    """

    # Compare compatible interpretations and require agreement on the side card’s Trash
    # status.
    authority = semantic_cases.authority_boundary(
        2,
        {0: (21, 2, 7, 12, 17), 1: (3, 21, 11, 8, 23)},
        fireworks=(2, 2, 1, 2, 1),
    )
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 1, 2].set(
            jax.nn.one_hot(11, 25)
        )
    )
    machine = h_group.HSM(game_topology.Topology.standard(2))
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
    """Check that different focus choices block a shared reservation.

    Compare the ordinary duplicate-green-two clue with a second observer view
    containing a Finesse through one copy. Require the original clue to follow
    and the changed state to violate without overflow.
    """

    # Give interpretations different focus choices and require no shared useful
    # reservation.
    authority = semantic_cases.authority_boundary(
        2,
        {0: (0, 5, 12, 15, 20), 1: (11, 11, 3, 8, 23)},
        fireworks=(2, 2, 1, 2, 2),
    )
    machine = h_group.HSM(game_topology.Topology.standard(2))
    original = machine.initialize(authority)
    state = _additional_observer_variant(original)
    prerequisite_masks = state.route_prerequisite_identity_masks
    state = candidate_storage.update(state,
        route_variant_bits=state.route_variant_bits.at[0, 0].set(4),
        route_focus_card_id=state.route_focus_card_id.at[0, 0].set(2),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(1 << 12),
        route_final_kind=state.route_final_kind.at[0, 0].set(
            int(hsm_types.RouteKind.PLAY)
        ),
        route_candidate_card_ids=state.route_candidate_card_ids.at[
            0, 0, 0, 0
        ].set(5),
        route_candidate_counts=state.route_candidate_counts.at[0, 0, 0].set(1),
        route_prerequisite_identity_masks=prerequisite_masks.at[0, 0, 0].set(
            1 << 11
        ),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 0, 0].set(
            int(hsm_types.RouteKind.FINESSE)
        ),
        route_prerequisite_owners=state.route_prerequisite_owners.at[
            0, 0, 0
        ].set(1),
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
def test_single_useful_clue_overflow_commits_no_partial_meanings() -> None:
    """Check that a full promise store rejects partial clue updates.

    Fill every Good Touch record before applying the single-useful clue. Require
    overflow without follow or violation, and compare the resulting Good Touch
    card IDs and route memberships with their original arrays.
    """

    # Fill the promise store, apply the clue, and check that overflow leaves no partial
    # meaning.
    authority = _single_useful_boundary()
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 0, 0].set(
            semantic_cases.card(2)
        )
    )
    machine = h_group.HSM(game_topology.Topology.standard(2))
    state = machine.initialize(authority)
    state = state.replace(
        good_touch_card_id=jnp.zeros_like(state.good_touch_card_id),
        good_touch_identity_mask=jnp.full_like(
            state.good_touch_identity_mask, 1 << 2
        ),
        good_touch_variant_bits=jnp.full_like(state.good_touch_variant_bits, 3),
    )
    after = semantic_cases.after_clue(authority, target=1, rank=1)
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


def completion_boundary(*, ambiguous_focus: bool = False) -> object:
    """Arrange an off-chop blue five connected through a blue-four finesse.

    Args:
        ambiguous_focus: Whether the receiver can also interpret its focus as B4.

    Returns:
        A three-player boundary where blue one through three are already played.
    """
    # Bob supplies B4 from finesse position; Cathy's untouched chop is not blue.
    authority = semantic_cases.authority_boundary(
        3,
        {0: (0, 5, 10, 15, 6), 1: (1, 7, 11, 16, 23),
         2: (2, 17, 20, 24, 12)},
        fireworks=(0, 0, 0, 0, 3),
    )
    if ambiguous_focus:
        return authority

    # Negative-four knowledge isolates the completion exception before ambiguity.
    return authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 2, 3].set(
            jnp.arange(25) % 5 != 3
        )
    )


@pytest.mark.jax
def test_off_chop_finesse_accounts_for_every_remaining_blue_identity() -> None:
    """Accept the B4-to-B5 completion despite touching the receiver's trash B1."""
    # Evaluate the blue clue with no chop protection available to excuse its side.
    authority = completion_boundary()
    machine = h_group.HSM(game_topology.Topology.standard(3))
    profiled = jax.jit(
        semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
    )(
        machine.initialize(authority), authority, jnp.asarray([[19]]),
        jnp.asarray([[True]]), machine.topology,
    )

    # The complete connection itself justifies Good Touch and retains delayed B5.
    assert profiled.evidence.finesse_route.tolist() == [[True]]
    assert int(profiled.evidence.meaning_identities.delayed_play[0, 0]) == 1 << 24
    assert profiled.evidence.focus_good_touch.tolist() == [[True]]
    assert profiled.evidence.save_principle.tolist() == [[False]]
    assert profiled.evidence.good_touch.tolist() == [[True]]
    assert profiled.evidence.minimum_value.tolist() == [[True]]
    assert profiled.result.follows.tolist() == [[True]]
    assert profiled.result.violations.tolist() == [[False]]
    assert profiled.result.capacity_overflow.tolist() == [[False]]


def _supported_completion_boundary(connection_kind: str, blocked: bool):
    """Arrange a complete useful stack with the requested supplier knowledge.

    Args:
        connection_kind: Whether the supplier is a finesse, prompt, or known play.
        blocked: Whether exhausted blue fours limit useful completion to B3.

    Returns:
        The authority boundary and its last useful blue identity index.
    """
    # An exhausted rank makes higher cards useless without demanding a final five.
    authority = completion_boundary(ambiguous_focus=True)
    supplier, focus = (21, 22) if blocked else (23, 24)
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 1, 4].set(
            semantic_cases.card(supplier)
        ).at[0, 2, 3].set(semantic_cases.card(focus)),
        card_knowledge=authority.card_knowledge.at[0, 2, 3].set(
            jnp.arange(25) % 5 != supplier % 5
        ),
    )
    if blocked:
        authority = authority.replace(
            fireworks=authority.fireworks.at[0, 4].set(jnp.arange(5) < 1),
            score=authority.score - 2,
            discard_pile=authority.discard_pile.at[0, :2, 4, 3].set(1),
        )

    # Existing color knowledge prompts; exact identity knowledge supplies a play.
    if connection_kind != "finesse":
        knowledge = (jnp.arange(25) >= 20 if connection_kind == "prompt"
                     else jax.nn.one_hot(supplier, 25))
        authority = authority.replace(
            card_knowledge=authority.card_knowledge.at[0, 1, 4].set(knowledge),
            colors_revealed=authority.colors_revealed.at[0, 1, 4, 4].set(1),
        )
    return authority, focus


@pytest.mark.jax
@pytest.mark.parametrize(
    ("connection_kind", "blocked"),
    [("prompt", False), ("established", False), ("finesse", True),
     ("prompt", True), ("established", True)],
)
def test_completion_uses_supported_connections_and_remaining_useful_ranks(
    connection_kind: str, blocked: bool,
) -> None:
    """Accept supported completion through five or the last reachable useful rank.

    Args:
        connection_kind: Knowledge making the supplier a finesse, prompt, or play.
        blocked: Whether exhausted blue fours prevent reaching blue five.
    """
    # All cases use an off-chop focus, so Save Principle cannot hide bad touch.
    authority, focus = _supported_completion_boundary(connection_kind, blocked)
    machine = h_group.HSM(game_topology.Topology.standard(3))
    profiled = jax.jit(
        semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
    )(
        machine.initialize(authority), authority, jnp.asarray([[19]]),
        jnp.asarray([[True]]), machine.topology,
    )

    # The connection covers every useful blue identity while the side stays trash.
    assert profiled.evidence.good_touch.tolist() == [[True]]
    assert profiled.evidence.focus_good_touch.tolist() == [[True]]
    assert profiled.evidence.save_principle.tolist() == [[False]]
    assert profiled.evidence.finesse_route.tolist() == [[connection_kind == "finesse"]]
    assert profiled.evidence.prompt_route.tolist() == [[connection_kind == "prompt"]]
    assert profiled.evidence.direct_route.tolist() == [[connection_kind == "established"]]
    assert int(profiled.evidence.meaning_identities.delayed_play[0, 0]) == 1 << focus
    assert profiled.result.follows.tolist() == [[True]]
    assert profiled.result.violations.tolist() == [[False]]
    assert profiled.result.capacity_overflow.tolist() == [[False]]


@pytest.mark.jax
def test_incomplete_stack_cannot_use_a_side_cards_negative_clue_as_completion():
    """Reject side trash when B5 remains useful despite the side's negative five."""
    # B3 connects to B4, but no part of the clue accounts for the still-useful B5.
    authority = completion_boundary(ambiguous_focus=True)
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 1, 4].set(
            semantic_cases.card(22)
        ).at[0, 2, 3].set(semantic_cases.card(23)),
        fireworks=authority.fireworks.at[0, 4].set(jnp.arange(5) < 2),
        score=authority.score - 1,
        card_knowledge=authority.card_knowledge.at[0, 2, 3].set(
            jnp.arange(25) % 5 != 2
        ).at[0, 2, 2].set(jnp.arange(25) % 5 != 4),
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    profiled = jax.jit(
        semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
    )(
        machine.initialize(authority), authority, jnp.asarray([[19]]),
        jnp.asarray([[True]]), machine.topology,
    )

    # Narrowing one side card cannot manufacture proof that the stack is covered.
    assert profiled.evidence.focus_good_touch.tolist() == [[True]]
    assert profiled.evidence.save_principle.tolist() == [[False]]
    assert profiled.evidence.good_touch.tolist() == [[False]]
    assert profiled.result.follows.tolist() == [[False]]
    assert profiled.result.violations.tolist() == [[True]]
    assert profiled.result.capacity_overflow.tolist() == [[False]]


@pytest.mark.jax
def test_completion_requires_a_supported_missing_rank():
    """Reject the blue-five clue when no player can supply its missing blue four."""
    # A played B3 in the only finesse position cannot connect the off-chop B5.
    authority = completion_boundary()
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 1, 4].set(
            semantic_cases.card(22)
        )
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    profiled = jax.jit(
        semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
    )(
        machine.initialize(authority), authority, jnp.asarray([[19]]),
        jnp.asarray([[True]]), machine.topology,
    )

    # Seeing the last blue identity does not prove the absent prerequisite.
    assert profiled.evidence.finesse_route.tolist() == [[False]]
    assert int(profiled.evidence.meaning_identities.delayed_play[0, 0]) == 0
    assert profiled.evidence.good_touch.tolist() == [[False]]
    assert profiled.evidence.save_principle.tolist() == [[False]]
    assert profiled.result.follows.tolist() == [[False]]
    assert profiled.result.violations.tolist() == [[True]]
    assert profiled.result.capacity_overflow.tolist() == [[False]]

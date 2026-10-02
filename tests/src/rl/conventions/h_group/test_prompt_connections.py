# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check Prompt alternatives and response timing in observer views.

Build stored connections with multiple candidates or waiting steps. Compare
possible identities, current notes, and action classifications to check that
later promises narrow candidates without making waiting cards ready early.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import authority as authority_lib
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import route_constraints
from rl.conventions.h_group import semantic_model
from tests.src.rl.conventions.h_group import (
    semantic_test_fixtures as semantic_cases,
)
from tests.src.rl.conventions.h_group.finesse_connection_test_support import (
    three_responder_boundary,
)

_profile_actions = jax.jit(
    semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
)


def _self_prompt_boundary():
    """Arrange the documented W2 and W3 Prompts before a focused rank clue.

    Returns:
        The three-player HSM, authority boundary, and retained Prompt chain.
    """
    # Cathy holds the two white connectors that Alice wants to straighten out.
    authority = semantic_cases.authority_boundary(
        3, {0: (0, 5, 11, 15, 22), 1: (4, 10, 21, 18, 20),
            2: (16, 17, 13, 20, 13)},
        fireworks=(0, 0, 1, 1, 2),
    )
    authority = semantic_cases.after_clue(
        authority, target=2, color=3, next_player=0,
    )
    authority = semantic_cases.after_clue(
        authority, target=1, color=3, next_player=0,
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    connectors = state.hand_card_ids[0, 2, :2]

    # Both existing roles belong to the same complete W4 connection.
    state = candidate_storage.update(state,
        route_variant_bits=state.route_variant_bits.at[0, 0].set(7),
        route_group_id=state.route_group_id.at[0, 0].set(0),
        route_focus_card_id=state.route_focus_card_id.at[0, 0].set(
            state.hand_card_ids[0, 1, 3]
        ),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(1 << 18),
        route_final_kind=state.route_final_kind.at[0, 0].set(
            int(hsm_types.RouteKind.PLAY)
        ),
        route_prerequisite_count=state.route_prerequisite_count.at[0, 0].set(2),
        route_candidate_card_ids=state.route_candidate_card_ids.at[
            0, 0, :2, 0
        ].set(connectors),
        route_candidate_counts=state.route_candidate_counts.at[0, 0, :2].set(1),
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks.at[
            0, 0, :2
        ].set(jnp.asarray([1 << 16, 1 << 17], dtype=jnp.uint32)),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 0, :2].set(
            int(hsm_types.RouteKind.PROMPT)
        ),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, 0, :2].set(2),
    )
    return machine, authority, state


@pytest.mark.jax
def test_self_prompt_replaces_only_the_refocused_connector():
    """Replace W3's old Prompt with Play while keeping W2's current Prompt."""
    # The original notes prove that W3 really has a Prompt role to retire.
    machine, authority, state = _self_prompt_boundary()
    before = _profile_actions(
        state, authority, jnp.asarray([[27]]), jnp.asarray([[True]]),
        machine.topology,
    )
    prompt = int(hsm_types.CardNoteKind.PROMPT)
    play = int(hsm_types.CardNoteKind.PLAY)
    assert before.evidence.card_note_masks[0, 2, :2, prompt].tolist() == [
        1 << 16, 1 << 17,
    ]

    # Alice's real rank-three clue focuses W3 without touching its W2 supplier.
    after, update = semantic_cases.selected_turn(
        state, authority, 27, num_players=3,
    )
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]
    profiled = _profile_actions(
        update.next_state, after, jnp.asarray([[5]]), jnp.asarray([[True]]),
        machine.topology,
    )
    notes = profiled.evidence.card_note_masks[0]
    assert notes[2, :2, prompt].tolist() == [1 << 16, 0]
    assert int(notes[2, 1, play]) == 1 << 17
    assert int(notes[1, 3, play]) == 1 << 18
    assert int(profiled.evidence.ready_masks[0, 2, 0, 1]) == 1 << 16
    assert int(profiled.evidence.ready_masks[0, 2, 1, 0]) == 0

    # The returned state must release that obsolete role rather than hide it.
    retained = update.next_state
    refocused_id = state.hand_card_ids[0, 2, 1]
    includes_w3 = jnp.any(
        retained.route_candidate_card_ids[0] == refocused_id, axis=-1,
    )
    prompt_steps = retained.route_prerequisite_kinds[0] == int(
        hsm_types.RouteKind.PROMPT
    )
    active = retained.route_variant_bits[0, :, None] != 0
    assert not bool(jnp.any(active & prompt_steps & includes_w3))


def _finesse_refocus_boundary():
    """Place the waiting W3 at Cathy's original unclued Finesse position.

    Returns:
        The HSM, literal authority boundary, and retained white connection.
    """
    # Reuse the same W2-to-W4 connection with W3 arriving after the white clue.
    machine, authority, previous = _self_prompt_boundary()
    cards = jnp.stack([semantic_cases.card(i) for i in (16, 13, 13, 20, 17)])
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 2].set(cards),
        card_knowledge=authority.card_knowledge.at[0, 2, 1:].set(1),
        colors_revealed=authority.colors_revealed.at[0, 2, 1:].set(0),
        ranks_revealed=authority.ranks_revealed.at[0, 2, 1:].set(0),
    )
    state = machine.initialize(authority)
    connection = {
        name: getattr(previous, name)
        for name in previous.__dataclass_fields__ if name.startswith("route_")
    }

    # Preserve the earlier Prompt while recording W3's independent blind role.
    connection["route_candidate_card_ids"] = connection[
        "route_candidate_card_ids"
    ].at[0, 0, 1, 0].set(state.hand_card_ids[0, 2, 4])
    connection["route_prerequisite_kinds"] = connection[
        "route_prerequisite_kinds"
    ].at[0, 0, 1].set(int(hsm_types.RouteKind.FINESSE))
    return machine, authority, candidate_storage.update(state, **connection)


@pytest.mark.jax
def test_focused_play_replaces_the_same_cards_waiting_finesse():
    """Retire W3's waiting Finesse after an explicit focused Play clue."""
    # W3 begins literally unclued, with only its waiting Finesse explanation.
    machine, authority, state = _finesse_refocus_boundary()
    before = _profile_actions(
        state, authority, jnp.asarray([[27]]), jnp.asarray([[True]]),
        machine.topology,
    )
    finesse = int(hsm_types.CardNoteKind.FINESSE)
    prompt = int(hsm_types.CardNoteKind.PROMPT)
    play = int(hsm_types.CardNoteKind.PLAY)
    assert int(before.evidence.card_note_masks[0, 2, 4, finesse]) == 1 << 17
    assert not bool(jnp.any(authority.colors_revealed[0, 2, 4]))

    # The accepted rank-three clue replaces that role without skipping W2.
    after, update = semantic_cases.selected_turn(
        state, authority, 27, num_players=3,
    )
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]
    profiled = _profile_actions(
        update.next_state, after, jnp.asarray([[5]]), jnp.asarray([[True]]),
        machine.topology,
    )
    notes = profiled.evidence.card_note_masks[0]
    assert int(notes[2, 4, finesse]) == 0
    assert int(notes[2, 4, play]) == 1 << 17
    assert int(notes[2, 0, prompt]) == 1 << 16
    assert int(notes[1, 3, play]) == 1 << 18
    assert int(profiled.evidence.ready_masks[0, 2, 0, 1]) == 1 << 16
    assert int(profiled.evidence.ready_masks[0, 2, 4, 0]) == 0

    # The obsolete role is absent from returned storage as well as the notes.
    retained = update.next_state
    refocused = state.hand_card_ids[0, 2, 4]
    includes_w3 = jnp.any(retained.route_candidate_card_ids[0] == refocused, axis=-1)
    active = retained.route_variant_bits[0, :, None] != 0
    finesses = retained.route_prerequisite_kinds[0] == int(hsm_types.RouteKind.FINESSE)
    assert not bool(jnp.any(active & finesses & includes_w3))


@pytest.mark.jax
def test_focused_play_replaces_one_conditional_finesse_candidate():
    """Promote Cathy's candidate while retaining Donald's compatible response."""
    # Alice's actual red clue records the original three-player response window.
    machine, authority, state = three_responder_boundary()
    cathy_card = state.hand_card_ids[0, 2, 3]
    donald_card = state.hand_card_ids[0, 3, 3]
    authority, first = semantic_cases.selected_turn(
        state, authority, 23, num_players=5,
    )
    assert first.follows.tolist() == [True]
    original = first.next_state
    conditional = int(hsm_types.RouteKind.CONDITIONAL_FINESSE)
    original_candidates = jnp.any(
        original.route_candidate_card_ids[0] == cathy_card, axis=-1,
    )
    original_steps = original_candidates & (
        original.route_prerequisite_kinds[0] == conditional
    ) & (original.route_variant_bits[0, :, None] != 0)
    assert bool(jnp.any(original_steps & (original.route_prerequisite_owners[0] == -1)))
    groups = original.route_group_id[0][jnp.any(original_steps, axis=-1)]

    # Bob defers with a real rank-one clue focusing Cathy's original candidate.
    after, second = semantic_cases.selected_turn(
        original, authority, 28, num_players=5,
    )
    assert second.follows.tolist() == [True]
    assert second.capacity_overflow.tolist() == [False]
    profiled = _profile_actions(
        second.next_state, after, jnp.asarray([[7]]), jnp.asarray([[True]]),
        machine.topology,
    )
    notes = profiled.evidence.card_note_masks[0]
    assert int(notes[2, 3, hsm_types.CardNoteKind.PLAY]) & 1
    assert int(notes[2, 3, hsm_types.CardNoteKind.FINESSE]) == 0
    assert int(notes[4, 0, hsm_types.CardNoteKind.PLAY]) & 2
    assert profiled.result.follows.tolist() == [[True]]

    # Cathy can still explain her own card as another one with Donald supplying R1.
    retained = second.next_state
    memberships = jnp.bitwise_or.reduce(jnp.where(
        retained.variant_outer[0] == 2,
        jnp.uint32(1) << jnp.arange(retained.variant_outer.shape[1], dtype=jnp.uint32), 0,
    ))
    active = ((retained.route_variant_bits[0] & memberships) != 0) & jnp.isin(
        retained.route_group_id[0], groups,
    )
    candidates = retained.route_candidate_card_ids[0]
    focused = jnp.any(candidates == cathy_card, axis=-1) & active[:, None]
    other = jnp.any(candidates == donald_card, axis=-1) & active[:, None]
    kinds = retained.route_prerequisite_kinds[0]
    assert bool(jnp.any(focused & (kinds == int(hsm_types.RouteKind.PLAY))
                        & (retained.route_prerequisite_owners[0] == 2)))
    assert not bool(jnp.any(focused & (kinds == conditional)))
    assert bool(jnp.any(other & (kinds == conditional)))


def _two_candidate_refocus_boundary():
    """Retain two possible R1 suppliers before refocusing only the newer card.

    Returns:
        The two-player HSM, authority boundary, and ordered Prompt state.
    """
    # Alice can supply R1 from either card; her other possibilities differ.
    state, authority, topology = semantic_cases.prompt_projection_case(False)
    physical = jnp.stack([semantic_cases.card(i) for i in (20, 0, 2, 7, 12)])
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 0].set(physical),
        ranks_revealed=authority.ranks_revealed.at[0, 0, :2, 0].set(1),
        cur_player_idx=jax.nn.one_hot(1, 2)[None],
    )

    # A rank-one re-clue focuses the higher slot, leaving the older card touched.
    # Keep both original candidates in their actual leftmost-first order.
    candidates = state.hand_card_ids[0, 0, jnp.asarray([1, 0])]
    state = state.replace(
        route_group_id=state.route_group_id.at[0, 0].set(0),
        route_candidate_card_ids=state.route_candidate_card_ids.at[
            0, 0, 0, :2
        ].set(candidates),
    )
    return h_group.HSM(topology), authority, state


@pytest.mark.jax
def test_refocusing_one_prompt_candidate_preserves_the_other_candidate():
    """Replace only the focused candidate's role within an ambiguous Prompt."""
    # In Alice's view, either clued card can still supply Bob's missing R1.
    machine, authority, state = _two_candidate_refocus_boundary()
    inspected = authority.replace(cur_player_idx=jax.nn.one_hot(0, 2)[None])
    before = _profile_actions(
        state, inspected, jnp.asarray([[6]]), jnp.asarray([[True]]),
        machine.topology,
    )
    prompt = int(hsm_types.CardNoteKind.PROMPT)
    play = int(hsm_types.CardNoteKind.PLAY)
    assert before.evidence.card_note_masks[0, 0, :2, prompt].tolist() == [1, 1]

    # Bob's rank-one clue makes only Alice's newer card a focused Play.
    after, update = semantic_cases.selected_turn(
        state, authority, 15, num_players=2,
    )
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]
    profiled = _profile_actions(
        update.next_state, after, jnp.asarray([[6]]), jnp.asarray([[True]]),
        machine.topology,
    )
    notes = profiled.evidence.card_note_masks[0]
    assert notes[0, :2, prompt].tolist() == [1, 0]
    assert int(notes[0, 1, play]) == (1 << 0) | (1 << 10)
    assert int(notes[1, 0, play]) == 1 << 1
    assert profiled.result.follows.tolist() == [[True]]

    # Current eligibility removes the focused role while original prefix
    # positions remain available to the frozen identity condition.
    retained = update.next_state
    original = retained.route_candidate_card_ids[0]
    candidates = jnp.where(route_constraints.eligible(retained)[0], original, -1)
    active = retained.route_variant_bits[0, :, None] != 0
    prompts = active & (
        retained.route_prerequisite_kinds[0] == int(hsm_types.RouteKind.PROMPT)
    )
    focused = jnp.any(candidates == state.hand_card_ids[0, 0, 1], axis=-1)
    older = jnp.any(candidates == state.hand_card_ids[0, 0, 0], axis=-1)
    assert not bool(jnp.any(prompts & focused))
    assert bool(jnp.any(prompts & older))
    assert bool(jnp.all(~prompts | route_constraints.stages(retained)[0]))
    assert bool(jnp.all(jnp.where(
        prompts[..., None], original == state.route_candidate_card_ids[0, 0], True
    )))


@pytest.mark.jax
def test_refocus_capacity_includes_the_split_existing_connection():
    """Reject a clue whose new Play fits but whose preserved alternatives do not."""
    # One retained Prompt leaves one free row in both observers' route bank.
    original_machine, authority, original = _two_candidate_refocus_boundary()
    machine = h_group.HSM(original_machine.topology, route_capacity=2)
    routes = {
        name: getattr(original, name)[:, :2]
        for name in original.__dataclass_fields__ if name.startswith("route_")
    }
    routes["route_variant_bits"] = routes["route_variant_bits"].at[0, 0].set(3)
    state = candidate_storage.update(machine.initialize(authority), **routes)
    assert int(jnp.sum(state.route_variant_bits != 0)) == 1

    # The focused Play needs one row, and splitting the old Prompt needs another.
    candidate = _profile_actions(
        state, authority, jnp.asarray([[15]]), jnp.asarray([[True]]),
        machine.topology,
    )
    assert candidate.result.capacity_overflow.tolist() == [[True]]
    assert candidate.result.follows.tolist() == [[False]]
    assert candidate.result.violations.tolist() == [[False]]
    assert state.capacity_overflow.tolist() == [False]

    # An actual accepted clue must not leave either half of that replacement.
    after = semantic_cases.after_clue(
        authority, target=0, rank=0, next_player=0,
    )
    update = jax.jit(machine.step_selected)(
        state, authority, after, jnp.asarray([15]),
        jnp.asarray([True]), jnp.asarray([False]),
    )
    assert update.capacity_overflow.tolist() == [True]
    assert update.follows.tolist() == [False]
    assert update.violations.tolist() == [False]
    for name in state.__dataclass_fields__:
        if name.startswith(("route_", "good_touch_")):
            assert jnp.array_equal(getattr(update.next_state, name), getattr(state, name))


@pytest.mark.jax
def test_refocus_shares_identical_partially_completed_connections():
    """Keep one advanced connection shared by all observers after refocusing."""
    # W2 has reached the stack, leaving W3 as the old connection's current step.
    original_machine, authority, original = _self_prompt_boundary()
    authority = authority.replace(
        fireworks=authority.fireworks.at[0, 3, 1].set(1),
        score=authority.score + 1,
    )
    machine = h_group.HSM(original_machine.topology, route_capacity=2)
    routes = {
        name: getattr(original, name)[:, :2]
        for name in original.__dataclass_fields__ if name.startswith("route_")
    }
    routes["route_cursor"] = routes["route_cursor"].at[0, 0].set(1)
    state = candidate_storage.update(machine.initialize(authority), **routes)
    candidate = _profile_actions(
        state, authority, jnp.asarray([[27]]), jnp.asarray([[True]]),
        machine.topology,
    )
    assert candidate.result.follows.tolist() == [[True]]
    assert candidate.result.capacity_overflow.tolist() == [[False]]

    # All three observers accept the same direct W3 Play and advanced W4 link.
    after = semantic_cases.after_clue(authority, target=2, rank=2, next_player=1)
    update = jax.jit(machine.step_selected)(
        state, authority, after, jnp.asarray([27]),
        jnp.asarray([True]), jnp.asarray([False]),
    )
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]
    retained = update.next_state
    live = retained.route_variant_bits[0] != 0
    connection = live & (retained.route_focus_card_id[0] == state.hand_card_ids[0, 1, 3])
    assert int(jnp.sum(live)) == 2
    assert int(jnp.sum(connection)) == 1
    assert retained.route_cursor[0][connection].tolist() == [1]
    assert retained.route_variant_bits[0][connection].tolist() == [7]
    assert retained.route_prerequisite_kinds[0, :, 1][connection].tolist() == [
        int(hsm_types.RouteKind.PLAY),
    ]

    # Shared storage preserves readiness without advancing W4 prematurely.
    profiled = _profile_actions(
        retained, after, jnp.asarray([[5]]), jnp.asarray([[True]]), machine.topology,
    )
    assert int(profiled.evidence.ready_masks[0, 2, 1, 0]) == 1 << 17
    assert int(profiled.evidence.card_note_masks[0, 1, 3, hsm_types.CardNoteKind.PLAY]) == 1 << 18
    assert int(profiled.evidence.ready_masks[0, 1, 3, 0]) == 0


@pytest.mark.jax
def test_prompt_preserves_the_ordered_candidate_disjunction() -> None:
    """Check that a Prompt keeps both possible supplier cards.

    Project a two-candidate R1 Prompt without excluding either card. Check that
    both cards retain their different literal alternatives and both carry an R1
    Prompt meaning.
    """

    # Build the Prompt connection and inspect both supplier alternatives in their
    # original order.
    state, authority, topology = semantic_cases.prompt_projection_case(False)
    views, _ = authority_lib.project_safe_actions(
        state, authority, jnp.asarray([[0]]), topology, variant_limit=1
    )

    first = (1 << 0) | (1 << 20)
    second = (1 << 0) | (1 << 10)
    assert views.semantic_identity_masks[0, 0, 0, :2].tolist() == [
        first,
        second,
    ]
    assert (
        int(views.card_notes.masks[0, 0, 0, 0, hsm_types.CardNoteKind.PROMPT])
        == 1
    )
    assert (
        int(views.card_notes.masks[0, 0, 0, 1, hsm_types.CardNoteKind.PROMPT])
        == 1
    )


@pytest.mark.jax
def test_later_promise_redirects_the_current_prompt_candidate() -> None:
    """Check that another promise selects the remaining Prompt candidate.

    Project the same connection after the first card is promised as B1. Check
    that its Prompt note clears and the second card becomes the exact R1
    supplier.
    """

    # Add the independent promise and inspect the remaining current Prompt supplier.
    state, authority, topology = semantic_cases.prompt_projection_case(True)
    views, _ = authority_lib.project_safe_actions(
        state, authority, jnp.asarray([[0]]), topology, variant_limit=1
    )

    assert views.semantic_identity_masks[0, 0, 0, :2].tolist() == [1 << 20, 1]
    prompt = views.card_notes.masks[0, 0, 0, :2, hsm_types.CardNoteKind.PROMPT]
    assert prompt.tolist() == [0, 1]


@pytest.mark.jax
def test_future_prompt_is_not_charged_twice_by_a_prospective_clue() -> None:
    """Reuse a waiting R2 Prompt through inspection and a real selected clue."""
    # Paired Prompts charge useful copies within complete choices, so their
    # supported notes need not appear in unconditional baseline promise flags.
    state, authority, topology = semantic_cases.future_prompt_reuse_case()
    action = jnp.asarray([[15]], dtype=jnp.int32)
    legal = jnp.asarray([[True]])
    views, _ = authority_lib.project_safe_actions(
        state, authority, action, topology, all_outer=True, variant_limit=3,
    )
    bob_r2 = int(state.hand_card_ids[0, 1, 1])
    assert (
        int(views.card_notes.masks[0, 2, 1, 1, hsm_types.CardNoteKind.PROMPT])
        == 2
    )

    # Reusing that supplier must support the actual delayed R3 without a new copy.
    profile = _profile_actions(state, authority, action, legal, topology)
    assert profile.result.follows.tolist() == [[True]]
    assert profile.result.violations.tolist() == [[False]]
    assert profile.result.capacity_overflow.tolist() == [[False]]
    assert int(profile.evidence.meaning_identities.delayed_play[0, 0]) & (1 << 2)

    # The same real clue keeps the original waiting supplier in Cathy's view.
    after, selected = semantic_cases.selected_turn(
        state, authority, 15, num_players=3,
    )
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == [False]
    assert int(selected.next_state.hand_card_ids[0, 1, 1]) == bob_r2
    retained, _ = authority_lib.project_safe_actions(
        selected.next_state, after, jnp.asarray([[0]]), topology,
        all_outer=True, variant_limit=selected.next_state.variant_outer.shape[1],
    )
    notes, _ = semantic_cases.observer_card_notes(retained, observer=2)
    assert int(notes[1, 1, hsm_types.CardNoteKind.PROMPT]) == 2
    assert not bool(jnp.any(retained.capacity_overflow))


@pytest.mark.jax
def test_waiting_prompt_is_visible_without_premature_responses() -> None:
    """Check that a waiting Prompt does not force an early play.

    Give Alice an independently known B1 and inspect the same connection on
    Alice's and Bob's turns. Keep Bob's waiting R2 note while checking that only
    each actor's currently supported first play follows.
    """

    # Project the waiting Prompt note while rejecting an immediate mandatory response.
    state, authority, topology = semantic_cases.future_prompt_reuse_case()
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 0, 0].set(
            jax.nn.one_hot(20, 25).reshape(5, 5)
        ),
        card_knowledge=authority.card_knowledge.at[0, 0, 0].set(
            jax.nn.one_hot(20, 25)
        ),
    )
    state = state.replace(
        route_variant_bits=state.route_variant_bits.at[0, 0].set(7)
    )
    state = jax.tree.map(lambda value: jnp.repeat(value, 2, axis=0), state)
    authority = jax.tree.map(
        lambda value: jnp.repeat(value, 2, axis=0), authority
    )
    authority = authority.replace(
        cur_player_idx=jax.nn.one_hot(jnp.asarray([0, 1]), 3)
    )
    work = semantic_model._classify_action_matrix(
        state,
        authority,
        jnp.asarray([[5, 6], [5, 6]]),
        jnp.ones((2, 2), dtype=jnp.bool_),
        topology,
        variant_limit=3,
    )

    assert (
        int(
            work.views.card_notes.masks[
                0, 0, 1, 1, hsm_types.CardNoteKind.PROMPT
            ]
        )
        == 2
    )
    assert work.result.follows.tolist() == [[True, False], [True, False]]
    assert work.result.violations.tolist() == [[False, True], [False, True]]
    assert not bool(jnp.any(work.result.capacity_overflow))


@pytest.mark.jax
def test_waiting_finesse_is_gotten_only_in_its_observer_membership() -> None:
    """Check that a waiting Finesse protects only its member views.

    Replace the future R2 Prompt with an unclued Finesse in Cathy's
    interpretation. Project all observers and check that its note is visible but
    not ready, and only Cathy's view marks the card gotten.
    """

    # Project the waiting Finesse and restrict its useful-card protection to member
    # interpretations.
    state, authority, topology = semantic_cases.future_prompt_reuse_case()
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 1, 1].set(1),
        ranks_revealed=authority.ranks_revealed.at[0, 1, 1].set(0),
    )
    state = state.replace(
        variant_guard_masks=state.variant_guard_masks.at[0, 1, 1].set(
            hsm_types.FULL_IDENTITY_MASK
        ),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 0, 1].set(
            int(hsm_types.RouteKind.FINESSE)
        ),
    )
    views, _ = authority_lib.project_safe_actions(
        state,
        authority,
        jnp.asarray([[5]]),
        topology,
        all_outer=True,
        variant_limit=3,
    )
    bob_r2 = int(state.hand_card_ids[0, 1, 1])

    assert views.variant_active[0].tolist() == [True, True, True]
    assert (
        int(views.card_notes.masks[0, 2, 1, 1, hsm_types.CardNoteKind.FINESSE])
        == 2
    )
    assert int(views.card_notes.ready_masks[0, 2, 1, 1, 2]) == 0
    assert views.gotten[0, :, bob_r2].tolist() == [False, False, True]

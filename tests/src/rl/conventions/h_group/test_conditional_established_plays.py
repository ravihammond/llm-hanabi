# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Retain established Play dependencies alongside independent clue meanings."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import semantic_model
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.conventions.h_group import test_finesse_connections
from tests.src.rl.conventions.h_group.established_play_test_support import (
    _unknown_established_one_boundary,
    _rank_three_supplier_boundary,
    _delayed_save_boundary,
    _two_stage_established_boundary,
)

_profile_actions = jax.jit(
    semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
)
_step_selected = jax.jit(h_group.HSM.step_selected, static_argnums=(0,))


@pytest.mark.jax
@pytest.mark.parametrize("observer", [0, 1, 2], ids=["giver", "recipient", "third"])
def test_unknown_established_one_keeps_paired_plays_and_independent_saves(observer):
    """Keep all Play branches and R2/B2 Saves without a new response obligation.

    Args:
        observer: Seat whose model of Bob is inspected after the selected clue.
    """
    # Select the actual clue before reading each observer's recipient model.
    machine, authority = _unknown_established_one_boundary()
    after = semantic_test_fixtures.after_clue(authority, target=1, rank=1)
    update = _step_selected(
        machine,
        machine.initialize(authority), authority, after,
        jnp.asarray([21]), jnp.asarray([True]), jnp.asarray([False]),
    )
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]

    inspected = after.replace(cur_player_idx=jax.nn.one_hot(observer, 3)[None])
    result = _profile_actions(
        update.next_state, inspected, jnp.asarray([[5]]),
        jnp.asarray([[True]]), machine.topology,
    )
    focus = result.evidence.card_note_masks[0, 1, 0]
    rank_twos = sum(1 << identity for identity in range(1, 25, 5))
    assert int(focus[int(hsm_types.CardNoteKind.PLAY)]) == rank_twos
    assert int(result.evidence.ready_masks[0, 1, 0, 0]) == (1 << 6) | (1 << 11)
    assert int(focus[int(hsm_types.CardNoteKind.TWO_SAVE)]) == (1 << 1) | (1 << 21)

    # Conditional established dependencies create neither new responses nor views.
    connector = result.evidence.card_note_masks[0, 1, 1]
    assert int(connector[int(hsm_types.CardNoteKind.PROMPT)]) == 0
    assert int(connector[int(hsm_types.CardNoteKind.FINESSE)]) == 0
    assert int(jnp.sum(update.next_state.variant_outer >= 0)) == 3


@pytest.mark.jax
def test_possible_connector_in_givers_hand_does_not_establish_follow():
    """Require giver proof before reporting a recipient's possible connection."""
    # Alice's ready one could be red or blue; Bob's actual red two needs red.
    authority = semantic_test_fixtures.authority_boundary(
        3, {0: (20, 8, 13, 18, 23), 1: (7, 1, 12, 17, 22),
            2: (4, 9, 14, 19, 24)},
        fireworks=(0, 0, 0, 0, 0),
    )
    ones = jnp.isin(jnp.arange(25), jnp.asarray([0, 20]))
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, 0].set(ones),
        ranks_revealed=authority.ranks_revealed.at[0, 0, 0, 0].set(1),
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    result = _profile_actions(
        machine.initialize(authority), authority, jnp.asarray([[21]]),
        jnp.asarray([[True]]), machine.topology,
    )

    # A possible red connector alone cannot justify a positive clue explanation.
    assert result.result.capacity_overflow.tolist() == [[False]]
    assert result.result.follows.tolist() == [[False]]
    assert result.result.violations.tolist() == [[True]]
    assert result.evidence.play_meaning.tolist() == [[False]]
    assert result.evidence.direct_route.tolist() == [[False]]
    assert all(mask.tolist() == [[0]] for mask in result.evidence.meaning_identities)


@pytest.mark.jax
@pytest.mark.parametrize("supplier", [0, 1, 2], ids=["giver", "recipient", "third"])
@pytest.mark.parametrize("observer", [0, 1, 2])
def test_rank_three_connections_respect_supplier_visibility(supplier, observer):
    """Keep higher-rank dependencies according to each observer's information.

    Args:
        supplier: Seat holding the established rank-two supplier.
        observer: Seat whose recipient interpretation is inspected.
    """
    # Y3 is immediately playable, independently justifying the actual clue.
    machine, authority = _rank_three_supplier_boundary(supplier)
    state = machine.initialize(authority)
    before = _profile_actions(
        state, authority, jnp.asarray([[22]]), jnp.asarray([[True]]), machine.topology,
    )
    delayed = 0 if supplier == 0 else (1 << 2) | (1 << 17) | (1 << 22)
    if supplier == 2:
        delayed = 1 << 22
    assert int(before.evidence.meaning_identities.delayed_play[0, 0]) == delayed
    after = semantic_test_fixtures.after_clue(authority, target=1, rank=2)
    update = _step_selected(
        machine, state, authority, after,
        jnp.asarray([22]), jnp.asarray([True]), jnp.asarray([False]),
    )
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]
    inspected = after.replace(cur_player_idx=jax.nn.one_hot(observer, 3)[None])
    result = _profile_actions(
        update.next_state, inspected, jnp.asarray([[5]]),
        jnp.asarray([[True]]), machine.topology,
    )
    focus = result.evidence.card_note_masks[0, 1, 0]
    expected = (1 << 7) | (1 << 12)
    if supplier != 0:
        expected |= 1 << 22
        if supplier == 1 or observer == supplier:
            expected |= (1 << 2) | (1 << 17)
    assert int(focus[int(hsm_types.CardNoteKind.PLAY)]) == expected
    assert int(result.evidence.ready_masks[0, 1, 0, 0]) == (1 << 7) | (1 << 12)
    notes = result.evidence.card_note_masks[0, supplier, 1]
    assert int(notes[int(hsm_types.CardNoteKind.PROMPT)]) == 0
    assert int(notes[int(hsm_types.CardNoteKind.FINESSE)]) == 0
    assert int(jnp.sum(update.next_state.variant_outer >= 0)) == 3


def _weak_good_touch_supplier_boundary():
    """Give Bob an established W2/B2 using only weak positive information.

    Returns:
        The HSM, authority, and retained weak touch before Alice's rank clue.
    """
    # Literal rank information stays broad; only the earlier weak touch excludes
    # the other colors. Both retained possibilities are immediately playable.
    machine, authority = _rank_three_supplier_boundary(1)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 1, 1].set(
            jnp.arange(25) % 5 == 1
        )
    )
    state = machine.initialize(authority)
    state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, 0].set(
            state.hand_card_ids[0, 1, 1]
        ),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 0].set(
            (1 << 16) | (1 << 21)
        ),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(7),
        good_touch_evidence_kind=(
            state.good_touch_evidence_kind.at[0, 0].set(int(hsm_types.EvidenceKind.WEAK_POSITIVE))
        ),
    )
    return machine, authority, state


@pytest.mark.jax
def test_weak_good_touch_established_supplier_retains_its_dependency():
    """Remove a delayed W3 when literal blue disproves its weak W2 supplier."""
    # The real Y3 focus independently justifies Alice's clue. Its W3 alternative
    # must nevertheless stay paired with Bob's clued W2/B2 supplier.
    machine, authority, state = _weak_good_touch_supplier_boundary()
    before = _profile_actions(
        state, authority, jnp.asarray([[22]]), jnp.asarray([[True]]), machine.topology,
    )
    assert before.result.follows.tolist() == [[True]]
    assert int(before.evidence.meaning_identities.delayed_play[0, 0]) & (1 << 17)
    clued = semantic_test_fixtures.after_clue(
        authority, target=1, rank=2, next_player=2,
    )
    clue = _step_selected(
        machine, state, authority, clued, jnp.asarray([22]),
        jnp.asarray([True]), jnp.asarray([False]),
    )
    assert clue.follows.tolist() == [True]
    assert clue.capacity_overflow.tolist() == [False]
    inspected = clued.replace(cur_player_idx=jax.nn.one_hot(1, 3)[None])
    retained = _profile_actions(
        clue.next_state, inspected, jnp.asarray([[6]]), jnp.asarray([[True]]),
        machine.topology,
    )
    assert retained.result.follows.tolist() == [[True]]
    focus = retained.evidence.card_note_masks[0, 1, 0]
    assert int(focus[hsm_types.CardNoteKind.PLAY]) & (1 << 17)
    connector = retained.evidence.card_note_masks[0, 1, 1]
    assert int(connector[hsm_types.CardNoteKind.GOOD_TOUCH]) == (1 << 16) | (1 << 21)
    assert int(connector[hsm_types.CardNoteKind.PLAY]) == (1 << 16) | (1 << 21)
    assert int(connector[hsm_types.CardNoteKind.PROMPT]) == 0

    # Cathy's blue clue identifies B2 without literally excluding W3 on the old
    # focus. Only the retained supplier relationship can remove that W3 Play.
    narrowed = semantic_test_fixtures.after_clue(
        clued, target=1, color=4, next_player=1,
    )
    reclued = _step_selected(
        machine, clue.next_state, clued, narrowed, jnp.asarray([19]),
        jnp.asarray([True]), jnp.asarray([False]),
    )
    assert reclued.capacity_overflow.tolist() == [False]
    result = _profile_actions(
        reclued.next_state, narrowed, jnp.asarray([[5]]), jnp.asarray([[True]]),
        machine.topology,
    )
    notes = result.evidence.card_note_masks[0, 1]
    assert not int(notes[0, hsm_types.CardNoteKind.PLAY]) & (1 << 17)
    immediate = (1 << 7) | (1 << 12)
    assert int(notes[0, hsm_types.CardNoteKind.PLAY]) & immediate == immediate
    assert int(notes[1, hsm_types.CardNoteKind.GOOD_TOUCH]) == 1 << 21
    assert int(notes[1, hsm_types.CardNoteKind.PROMPT]) == 0
    assert not bool(jnp.any(notes[:, hsm_types.CardNoteKind.FINESSE] & (1 << 16)))
    assert result.result.capacity_overflow.tolist() == [[False]]


@pytest.mark.jax
@pytest.mark.parametrize("save_class", ["five", "critical"])
@pytest.mark.parametrize("observer", [0, 1, 2], ids=["giver", "recipient", "third"])
def test_delayed_plays_coexist_with_other_save_classes(save_class, observer):
    """Retain distinct ready, delayed, and protective sets through a real clue.

    Args:
        save_class: Save eligibility being exercised alongside a connection.
        observer: Seat whose recipient interpretation is inspected.
    """
    # The physical ready focus independently justifies Follow; the recipient
    # also keeps the connected colors and their separately eligible Saves.
    machine, authority, rank, kind, ready, delayed, saved = _delayed_save_boundary(
        save_class
    )
    after = semantic_test_fixtures.after_clue(authority, target=1, rank=rank)
    update = _step_selected(
        machine, machine.initialize(authority), authority, after,
        jnp.asarray([20 + rank]), jnp.asarray([True]), jnp.asarray([False]),
    )
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]
    inspected = after.replace(cur_player_idx=jax.nn.one_hot(observer, 3)[None])
    result = _profile_actions(
        update.next_state, inspected, jnp.asarray([[5]]),
        jnp.asarray([[True]]), machine.topology,
    )
    focus = result.evidence.card_note_masks[0, 1, 0]
    assert int(focus[int(hsm_types.CardNoteKind.PLAY)]) == ready | delayed
    assert int(focus[int(kind)]) == saved
    assert int(result.evidence.ready_masks[0, 1, 0, 0]) == ready
    supplier = result.evidence.card_note_masks[0, 1, 1]
    assert int(supplier[int(hsm_types.CardNoteKind.PROMPT)]) == 0
    assert int(supplier[int(hsm_types.CardNoteKind.FINESSE)]) == 0
    assert result.result.capacity_overflow.tolist() == [[False]]
    assert int(jnp.sum(update.next_state.variant_outer >= 0)) == 3


@pytest.mark.jax
@pytest.mark.parametrize("observer", [0, 1, 2], ids=["giver", "supplier", "recipient"])
def test_two_stage_connection_reuses_waiting_established_play(observer):
    """Reuse waiting Plays while carrying supplier deductions into the focus.

    Args:
        observer: Seat whose interpretation of Cathy's new Play is inspected.
    """
    # Every new rank-three alternative must agree with Bob's retained rank-two
    # explanation, including its original rank-one dependency.
    machine, state, authority = _two_stage_established_boundary()
    if observer == 1:
        # Before the new clue, Bob retains every paired red, white, and blue Play.
        original = _profile_actions(
            state, authority.replace(cur_player_idx=jax.nn.one_hot(1, 3)[None]),
            jnp.asarray([[5]]), jnp.asarray([[True]]), machine.topology,
        )
        original_notes = original.evidence.card_note_masks[0, 1, :2]
        assert original_notes[:, hsm_types.CardNoteKind.PLAY].tolist() == [
            (1 << 0) | (1 << 15) | (1 << 20),
            (1 << 1) | (1 << 16) | (1 << 21),
        ]
    after = semantic_test_fixtures.after_clue(authority, target=2, rank=2)
    update = _step_selected(
        machine, state, authority, after, jnp.asarray([27]),
        jnp.asarray([True]), jnp.asarray([False]),
    )
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]
    inspected = after.replace(cur_player_idx=jax.nn.one_hot(observer, 3)[None])
    result = _profile_actions(
        update.next_state, inspected, jnp.asarray([[5]]),
        jnp.asarray([[True]]), machine.topology,
    )
    focus = result.evidence.card_note_masks[0, 2, 0]
    assert int(focus[int(hsm_types.CardNoteKind.PLAY)]) == 1 << 2
    assert int(result.evidence.ready_masks[0, 2, 0, 0]) == 0
    suppliers = result.evidence.card_note_masks[0, 1, :2]
    if observer == 1:
        # Seeing Cathy's R3 proves Bob's R1/R2 and narrows his model of Cathy.
        assert suppliers[:, int(hsm_types.CardNoteKind.PLAY)].tolist() == [
            1 << 0, 1 << 1
        ]
    assert jnp.all(suppliers[:, int(hsm_types.CardNoteKind.PROMPT)] == 0)
    assert jnp.all(suppliers[:, int(hsm_types.CardNoteKind.FINESSE)] == 0)
    assert int(jnp.sum(update.next_state.variant_outer >= 0)) == 3


def _two_stage_boundary_with_matching_draw():
    """Prepare a real replacement draw after establishing both prerequisites.

    Returns:
        HSM, retained state, and authority with Bob acting and R2 next to draw.
    """
    # This fixture starts with empty fireworks, so the shared full-deck helper
    # can subtract exactly the dealt cards from the standard physical deck.
    machine, state, authority = _two_stage_established_boundary()
    identities = jnp.argmax(authority.player_hands[0].reshape(3, 5, 25), axis=-1)
    hands = {seat: tuple(hand) for seat, hand in enumerate(identities.tolist())}
    authority = test_finesse_connections.complete_deck(authority, hands)
    undrawn = jnp.argmax(authority.deck[0, 15:].reshape(-1, 25), axis=-1)
    matching = 15 + int(jnp.argmax(undrawn == 1))
    first, red_two = authority.deck[0, 15], authority.deck[0, matching]
    authority = authority.replace(
        deck=authority.deck.at[0, 15].set(red_two).at[0, matching].set(first)
    )

    # Retain the rank-three clue before testing what happens to its suppliers.
    after = semantic_test_fixtures.after_clue(authority, target=2, rank=2)
    clue = _step_selected(
        machine, state, authority, after, jnp.asarray([27]),
        jnp.asarray([True]), jnp.asarray([False]),
    )
    assert clue.follows.tolist() == [True]
    assert clue.capacity_overflow.tolist() == [False]
    return machine, clue.next_state, after


@pytest.mark.jax
@pytest.mark.parametrize("action", [5, 1, 6], ids=["advance", "discard", "fail"])
def test_two_stage_dependency_tracks_original_cards_through_real_removal(action):
    """Keep a shifted original supplier and reject matching replacement draws.

    Args:
        action: Play R1, discard waiting R2, or unsuccessfully play waiting R2.
    """
    # Playing R1 completes only the first stage. Removing R2 instead destroys
    # the future stage, even though the next draw happens to be another R2.
    machine, state, before = _two_stage_boundary_with_matching_draw()
    original = int(state.hand_card_ids[0, 1, 1])
    after, update = semantic_test_fixtures.selected_turn(
        state, before, action, num_players=3
    )
    assert update.capacity_overflow.tolist() == [False]
    assert int(jnp.argmax(after.player_hands[0, 1, -1])) == 1
    replacement = int(update.next_state.hand_card_ids[0, 1, -1])
    assert replacement >= 0 and replacement != original

    inspected = after.replace(cur_player_idx=jax.nn.one_hot(1, 3)[None])
    result = _profile_actions(
        update.next_state, inspected, jnp.asarray([[5]]),
        jnp.asarray([[True]]), machine.topology,
    )
    notes = result.evidence.card_note_masks
    expected = 4 if action == 5 else 0
    assert int(notes[0, 2, 0, int(hsm_types.CardNoteKind.PLAY)]) == expected
    assert int(result.evidence.ready_masks[0, 2, 0, 0]) == 0
    assert result.result.capacity_overflow.tolist() == [[False]]
    assert jnp.all(notes[..., int(hsm_types.CardNoteKind.PROMPT)] == 0)
    assert jnp.all(notes[..., int(hsm_types.CardNoteKind.FINESSE)] == 0)
    if action == 5:
        # The original R2 is now slot zero and ready; Cathy still waits for it.
        assert int(update.next_state.hand_card_ids[0, 1, 0]) == original
        assert int(notes[0, 1, 0, int(hsm_types.CardNoteKind.PLAY)]) == 2
        assert int(result.evidence.ready_masks[0, 1, 0, 0]) == 2
        assert update.follows.tolist() == [True]
    else:
        assert not bool(jnp.any(update.next_state.hand_card_ids == original))
        assert int(jnp.sum(after.fireworks[0, 0])) == 0
        if action == 6:
            assert int(jnp.sum(after.life_tokens)) == (
                int(jnp.sum(before.life_tokens)) - 1
            )


def _install_shared_connector_groups(state, group_count):
    """Give each independent clue an immediate or shared connected explanation.

    Args:
        state: Initialized three-player state with Bob's ambiguous one and twos.
        group_count: Number of independent groups alternating between the twos.

    Returns:
        State retaining each group's separate immediate and delayed Play rows.
    """
    # Every group allows immediate Y2 or R2 through the same original R1 card.
    # Distinct group IDs require the retained explanations to agree jointly.
    rows = jnp.arange(2 * group_count)
    delayed = rows[1::2]
    focuses = state.hand_card_ids[0, 1, 1 + (rows // 2) % 2]
    play = int(hsm_types.RouteKind.PLAY)
    return candidate_storage.update(state,
        route_variant_bits=state.route_variant_bits.at[0, rows].set(7),
        route_group_id=state.route_group_id.at[0, rows].set(
            (rows // 2).astype(jnp.int8)
        ),
        route_focus_card_id=state.route_focus_card_id.at[0, rows].set(focuses),
        route_identity_mask=state.route_identity_mask.at[0, rows].set(
            jnp.where(rows % 2 == 0, jnp.uint32(64), jnp.uint32(2))
        ),
        route_final_kind=state.route_final_kind.at[0, rows].set(play),
        route_prerequisite_count=state.route_prerequisite_count.at[0, delayed].set(1),
        route_candidate_card_ids=state.route_candidate_card_ids.at[
            0, delayed, 0, 0
        ].set(state.hand_card_ids[0, 1, 0]),
        route_candidate_counts=state.route_candidate_counts.at[0, delayed, 0].set(1),
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks.at[
            0, delayed, 0
        ].set(1),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[
            0, delayed, 0
        ].set(play),
        route_prerequisite_owners=state.route_prerequisite_owners.at[
            0, delayed, 0
        ].set(1),
    )


def _shared_connector_boundary(group_count):
    """Retain clues whose useful-copy constraints jointly identify a supplier.

    Args:
        group_count: Independent immediate-or-delayed groups in Bob's hand.

    Returns:
        HSM, retained state, and authority with Bob acting.
    """
    # Literal knowledge alone leaves Bob's one red or white. Each two can be
    # red or yellow, but two useful cards cannot reserve the same identity.
    authority = semantic_test_fixtures.authority_boundary(
        3, {0: (2, 7, 12, 17, 22), 1: (0, 1, 6, 19, 24),
            2: (3, 8, 13, 18, 23)},
        fireworks=(0, 1, 0, 0, 0),
    )
    masks = jnp.asarray([32769, 66, 66], dtype=jnp.uint32)
    knowledge = authority.player_hands.reshape(1, 3, 5, 25)
    authority = authority.replace(
        card_knowledge=knowledge.at[0, 1, :3].set(
            (masks[:, None] & hsm_types.IDENTITY_BITS) != 0
        ),
        ranks_revealed=authority.ranks_revealed.at[
            0, 1, jnp.arange(3), jnp.asarray([0, 1, 1])
        ].set(1),
        cur_player_idx=jax.nn.one_hot(1, 3)[None],
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    promised = min(group_count, 2) + 1
    state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, :promised].set(
            state.hand_card_ids[0, 1, :promised]
        ),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, :promised].set(
            masks[:promised]
        ),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, :promised].set(7),
    )
    # Its earlier Play clue is independent of the later two-card connections.
    # This makes stored readiness observable separately from known playability.
    row = 2 * group_count
    state = state.replace(
        route_variant_bits=state.route_variant_bits.at[0, row].set(7),
        route_group_id=state.route_group_id.at[0, row].set(group_count),
        route_focus_card_id=state.route_focus_card_id.at[0, row].set(
            state.hand_card_ids[0, 1, 0]
        ),
        route_identity_mask=state.route_identity_mask.at[0, row].set(32769),
        route_final_kind=state.route_final_kind.at[0, row].set(
            int(hsm_types.RouteKind.PLAY)
        ),
    )
    return machine, _install_shared_connector_groups(state, group_count), authority


@pytest.mark.jax
@pytest.mark.parametrize("group_count", [1, 2], ids=["one-clue-control", "joint-clues"])
def test_independent_groups_jointly_constrain_the_shared_established_supplier(group_count):
    """Require complete joint explanations while preserving literal knowledge.

    Args:
        group_count: One clue leaves the supplier ambiguous; two establish R1.
    """
    # Each clue alone permits its immediate Y2 branch with a white supplier.
    # Together only one Y2 plus one connected R2 survives, establishing R1.
    machine, state, authority = _shared_connector_boundary(group_count)
    result = _profile_actions(
        state, authority, jnp.asarray([[5]]), jnp.asarray([[True]]),
        machine.topology,
    )
    assert result.result.follows.tolist() == [[True]]
    assert result.result.violations.tolist() == [[False]]
    assert result.result.capacity_overflow.tolist() == [[False]]
    notes = result.evidence.card_note_masks[0, 1]
    assert int(notes[0, int(hsm_types.CardNoteKind.GROUNDED)]) == 32769
    supplier = 32769 if group_count == 1 else 1
    assert int(notes[0, int(hsm_types.CardNoteKind.PLAY)]) == supplier
    assert int(result.evidence.ready_masks[0, 1, 0, 0]) == supplier
    assert notes[1:group_count + 1, int(hsm_types.CardNoteKind.PLAY)].tolist() == (
        [66] * group_count
    )
    assert result.evidence.ready_masks[0, 1, 1:group_count + 1, 0].tolist() == (
        [64] * group_count
    )
    assert jnp.all(notes[:, int(hsm_types.CardNoteKind.PROMPT)] == 0)
    assert jnp.all(notes[:, int(hsm_types.CardNoteKind.FINESSE)] == 0)


@pytest.mark.jax
def test_later_clue_reclaims_a_route_without_complete_group_support():
    """Retire W1 after two useful-two groups jointly establish the R1 supplier."""
    # Preserve the earlier supplier's R1-or-W1 meaning as two equivalent records.
    machine, state, authority = _shared_connector_boundary(1)
    supplier = state.hand_card_ids[0, 1, 0]
    records = {
        name: getattr(state, name).at[0, 3].set(getattr(state, name)[0, 2])
        for name in state.__dataclass_fields__ if name.startswith("route_")
    }
    records["route_identity_mask"] = records["route_identity_mask"].at[
        0, 2
    ].set(1).at[0, 3].set(1 << 15)
    state = candidate_storage.update(state, **records)
    before = _profile_actions(
        state, authority, jnp.asarray([[5]]), jnp.asarray([[True]]), machine.topology,
    )
    play = int(hsm_types.CardNoteKind.PLAY)
    grounded = int(hsm_types.CardNoteKind.GROUNDED)
    assert int(before.evidence.card_note_masks[0, 1, 0, play]) == 1 | (1 << 15)
    assert int(before.evidence.card_note_masks[0, 1, 0, grounded]) == 1 | (1 << 15)

    # Alice refocuses the second known two; this adds a promise, not literal facts.
    authority = authority.replace(cur_player_idx=jax.nn.one_hot(0, 3)[None])
    after = semantic_test_fixtures.after_clue(
        authority, target=1, rank=1, next_player=1,
    )
    assert jnp.array_equal(after.card_knowledge, authority.card_knowledge)
    update = _step_selected(
        machine, state, authority, after, jnp.asarray([21]),
        jnp.asarray([True]), jnp.asarray([False]),
    )
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]

    # Two useful twos cannot both be Y2, so their shared supplier must be R1.
    retained = update.next_state
    result = _profile_actions(
        retained, after, jnp.asarray([[5]]), jnp.asarray([[True]]), machine.topology,
    )
    notes = result.evidence.card_note_masks[0, 1]
    assert int(notes[0, grounded]) == 1 | (1 << 15)
    assert int(notes[0, play]) == 1
    assert int(result.evidence.ready_masks[0, 1, 0, 0]) == 1
    assert notes[1:3, play].tolist() == [66, 66]
    assert result.evidence.ready_masks[0, 1, 1:3, 0].tolist() == [64, 64]
    assert result.result.capacity_overflow.tolist() == [[False]]

    # The disproved W1 alternative leaves storage despite its literal overlap.
    live = retained.route_variant_bits[0] != 0
    supplier_routes = live & (retained.route_focus_card_id[0] == supplier)
    assert bool(jnp.any(supplier_routes & (retained.route_identity_mask[0] == 1)))
    obsolete = supplier_routes & (
        (retained.route_identity_mask[0] & (1 << 15)) != 0
    )
    assert not bool(jnp.any(obsolete))
    for focus in state.hand_card_ids[0, 1, 1:3]:
        assert bool(jnp.any(live & (retained.route_focus_card_id[0] == focus)))


@pytest.mark.jax
def test_complete_choice_exhaustion_reports_overflow_without_partial_meanings():
    """Expose exhausted joint repair in both inspection and selected updates."""
    # Nine independent two-way groups require 512 combinations, beyond the
    # bounded repair budget. Repeated focuses do not make those groups optional.
    machine, state, before = _shared_connector_boundary(9)
    result = _profile_actions(
        state, before, jnp.asarray([[5]]), jnp.asarray([[True]]),
        machine.topology,
    )
    assert result.result.capacity_overflow.tolist() == [[True]]
    assert result.result.follows.tolist() == [[False]]
    assert result.result.violations.tolist() == [[False]]
    assert state.capacity_overflow.tolist() == [False]
    assert jnp.all(
        result.evidence.card_note_masks[0, 1, :, int(hsm_types.CardNoteKind.PLAY)] == 0
    )

    # A real successful play still moves the physical hand; incomplete semantic
    # support must stay operationally explicit and become sticky in HSM state.
    after = _after_connector_play(before, 0, slot=0)
    selected = _step_selected(
        machine, state, before, after, jnp.asarray([5]),
        jnp.asarray([True]), jnp.asarray([False]),
    )
    assert selected.capacity_overflow.tolist() == [True]
    assert selected.follows.tolist() == [False]
    assert selected.violations.tolist() == [False]
    assert selected.next_state.capacity_overflow.tolist() == [True]


@pytest.mark.jax
def test_finesse_choice_overflow_preserves_existing_clue_meanings():
    """Expose exhausted Finesse alternatives without changing retained meanings."""
    # Nine independent Play-or-Finesse groups need 512 complete choices, so
    # inspection must report overflow before a clue can install new meanings.
    machine, state, before = _shared_connector_boundary(9)
    pending = jnp.arange(state.route_prerequisite_kinds.shape[-1])[None, None]
    pending = pending < state.route_prerequisite_count[..., None]
    state = state.replace(
        route_prerequisite_kinds=jnp.where(
            pending, int(hsm_types.RouteKind.FINESSE), state.route_prerequisite_kinds,
        ).astype(jnp.int8),
    )
    before = before.replace(cur_player_idx=jax.nn.one_hot(0, 3)[None])
    inspected = _profile_actions(
        state, before, jnp.asarray([[21]]), jnp.asarray([[True]]), machine.topology,
    )
    assert inspected.result.follows.tolist() == [[False]]
    assert inspected.result.violations.tolist() == [[False]]
    assert inspected.result.capacity_overflow.tolist() == [[True]]
    assert state.capacity_overflow.tolist() == [False]

    # The physical clue is accepted, but incomplete interpretation cannot add facts.
    after = semantic_test_fixtures.after_clue(
        before, target=1, rank=1, next_player=1,
    )
    assert jnp.array_equal(after.card_knowledge, before.card_knowledge)
    selected = _step_selected(
        machine, state, before, after, jnp.asarray([21]),
        jnp.asarray([True]), jnp.asarray([False]),
    )
    assert selected.capacity_overflow.tolist() == [True]
    assert selected.next_state.capacity_overflow.tolist() == [True]
    assert selected.follows.tolist() == [False]
    assert selected.violations.tolist() == [False]

    # Incomplete support cannot leave newly accepted records behind a failed result.
    for name in state.__dataclass_fields__:
        if name.startswith(("route_", "good_touch_")):
            assert jnp.array_equal(getattr(selected.next_state, name), getattr(state, name))


def _correlated_trash_boundary():
    """Retain two explanations that reserve red one on different cards.

    Returns:
        HSM, retained state, and a three-player boundary with Bob acting.
    """
    # In Bob's model of Cathy, either her focus is R1 or his connector is R1.
    authority = semantic_test_fixtures.authority_boundary(
        3, {0: (2, 7, 12, 17, 22), 1: (0, 8, 13, 18, 23),
            2: (1, 9, 14, 19, 15)},
        fireworks=(0, 0, 0, 0, 0),
    )
    knowledge = authority.player_hands.reshape(1, 3, 5, 25)
    ones = jnp.isin(jnp.arange(25), jnp.asarray([0, 15]))
    red = jnp.isin(jnp.arange(25), jnp.asarray([0, 1]))
    authority = authority.replace(
        card_knowledge=knowledge.at[0, 1, 0].set(ones).at[0, 2, 0].set(red)
        .at[0, 2, 4].set(ones),
        ranks_revealed=authority.ranks_revealed.at[0, 1, 0, 0].set(1),
        cur_player_idx=jax.nn.one_hot(1, 3)[None],
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    connector, focus = state.hand_card_ids[0, 1, 0], state.hand_card_ids[0, 2, 0]
    play = int(hsm_types.RouteKind.PLAY)
    candidates = state.route_candidate_card_ids.at[0, 1, 0, 0].set(connector)
    prerequisites = state.route_prerequisite_identity_masks.at[0, 1, 0].set(1)
    state = candidate_storage.update(state,
        good_touch_card_id=state.good_touch_card_id.at[0, 0].set(connector),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 0].set(32769),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(7),
        route_variant_bits=state.route_variant_bits.at[0, :2].set(7),
        route_group_id=state.route_group_id.at[0, :2].set(0),
        route_focus_card_id=state.route_focus_card_id.at[0, :2].set(focus),
        route_identity_mask=state.route_identity_mask.at[0, :2].set(
            jnp.array([1, 2], dtype=jnp.uint32)
        ),
        route_final_kind=state.route_final_kind.at[0, :2].set(play),
        route_prerequisite_count=state.route_prerequisite_count.at[0, 1].set(1),
        route_candidate_card_ids=candidates,
        route_candidate_counts=state.route_candidate_counts.at[0, 1, 0].set(1),
        route_prerequisite_identity_masks=prerequisites,
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 1, 0].set(play),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, 1, 0].set(1),
    )
    return machine, state, authority


@pytest.mark.jax
def test_conditional_choices_reserve_a_copy_even_when_the_supplier_varies():
    """Reject fictitious useful R1 support assembled from incompatible choices."""
    # The target remains an ordinary R1 copy, but every explanation reserves R1.
    machine, state, authority = _correlated_trash_boundary()
    result = _profile_actions(
        state, authority, jnp.asarray([[5]]), jnp.asarray([[True]]),
        machine.topology,
    )
    notes = result.evidence.card_note_masks[0, 2, 4]
    assert result.result.capacity_overflow.tolist() == [[False]]
    assert int(notes[int(hsm_types.CardNoteKind.GROUNDED)]) == 32769
    assert int(notes[int(hsm_types.CardNoteKind.DUPLICATED)]) == 1


def _prospective_save_boundary():
    """Retain paired red/white suppliers beside a new recipient's red two.

    Returns:
        HSM, retained state, and a boundary before Alice's rank-two clue.
    """
    # The red explanation reserves R2 on Bob's already-clued supplier. The white
    # explanation leaves Bob's R2 useful, but cannot supply its red connection.
    authority = semantic_test_fixtures.authority_boundary(
        3, {0: (17, 15, 4, 8, 13), 1: (1, 16, 9, 14, 19),
            2: (2, 7, 12, 22, 23)},
        fireworks=(0, 0, 0, 0, 0),
    )
    masks = jnp.asarray([131076, 32769, 65538], dtype=jnp.uint32)
    knowledge = authority.player_hands.reshape(1, 3, 5, 25)
    authority = authority.replace(
        card_knowledge=knowledge.at[0, 0, :2].set(
            (masks[:2, None] & hsm_types.IDENTITY_BITS) != 0
        ).at[0, 1, 1].set((masks[2] & hsm_types.IDENTITY_BITS) != 0),
        ranks_revealed=authority.ranks_revealed.at[
            0, 0, jnp.arange(2), jnp.asarray([2, 0])
        ].set(1).at[0, 1, 1, 1].set(1),
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    focus = state.hand_card_ids[0, 0, 0]
    suppliers = jnp.stack((state.hand_card_ids[0, 0, 1], state.hand_card_ids[0, 1, 1]))
    play, prompt = int(hsm_types.RouteKind.PLAY), int(hsm_types.RouteKind.PROMPT)
    state = candidate_storage.update(state,
        good_touch_card_id=state.good_touch_card_id.at[0, :2].set(suppliers),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, :2].set(masks[1:]),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, :2].set(7),
        route_variant_bits=state.route_variant_bits.at[0, :2].set(7),
        route_group_id=state.route_group_id.at[0, :2].set(0),
        route_focus_card_id=state.route_focus_card_id.at[0, :2].set(focus),
        route_identity_mask=state.route_identity_mask.at[0, :2].set(
            jnp.asarray([4, 131072], dtype=jnp.uint32)
        ),
        route_final_kind=state.route_final_kind.at[0, :2].set(play),
        route_prerequisite_count=state.route_prerequisite_count.at[0, :2].set(2),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, :2, :2, 0].set(
            jnp.broadcast_to(suppliers, (2, 2))
        ),
        route_candidate_counts=state.route_candidate_counts.at[0, :2, :2].set(1),
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks.at[
            0, :2, :2
        ].set(jnp.asarray([[1, 2], [32768, 65536]], dtype=jnp.uint32)),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, :2, :2].set(
            jnp.asarray([[play, prompt], [play, prompt]], dtype=jnp.int8)
        ),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, :2, :2].set(
            jnp.asarray([[0, 1], [0, 1]], dtype=jnp.int8)
        ),
    )
    return machine, state, authority


@pytest.mark.jax
def test_prospective_save_cannot_validate_an_incompatible_delayed_play():
    """Keep R2 Save without borrowing its support for an impossible connection."""
    # A complete retained explanation must support each new meaning separately.
    machine, state, authority = _prospective_save_boundary()
    result = _profile_actions(
        state, authority, jnp.asarray([[21]]), jnp.asarray([[True]]),
        machine.topology,
    )
    assert result.result.capacity_overflow.tolist() == [[False]]
    assert result.result.follows.tolist() == [[True]]
    assert result.result.violations.tolist() == [[False]]
    assert result.evidence.two_save_meaning.tolist() == [[True]]
    assert result.evidence.play_meaning.tolist() == [[False]]


@pytest.mark.jax
@pytest.mark.parametrize("observer", [0, 1, 2], ids=["giver", "recipient", "third"])
@pytest.mark.parametrize("color", [0, 3, 4], ids=["red", "white", "blue"])
def test_literal_connector_color_removes_only_incompatible_delayed_play(color, observer):
    """Remove incompatible dependencies while preserving independent Saves.

    Args:
        color: Revealed connector color, still unknown when the two was clued.
        observer: Seat whose model of Bob is inspected after the later clue.
    """
    # Retain the rank clue, then let Cathy supply literal connector information.
    machine, authority = _unknown_established_one_boundary(color)
    after = semantic_test_fixtures.after_clue(
        authority, target=1, rank=1, next_player=2
    )
    update = _step_selected(
        machine,
        machine.initialize(authority), authority, after,
        jnp.asarray([21]), jnp.asarray([True]), jnp.asarray([False]),
    )
    narrowed = semantic_test_fixtures.after_clue(
        after, target=1, color=color, next_player=1
    )
    reclued = _step_selected(
        machine,
        update.next_state, after, narrowed,
        jnp.asarray([15 + color]), jnp.asarray([True]), jnp.asarray([False]),
    )
    inspected = narrowed.replace(cur_player_idx=jax.nn.one_hot(observer, 3)[None])
    result = _profile_actions(
        reclued.next_state, inspected, jnp.asarray([[5]]),
        jnp.asarray([[True]]), machine.topology,
    )

    # The untouched focus excludes that color too; no delayed branch remains.
    # Independent red/blue Saves survive unless that same literal clue rules out
    # their color. White Save was already excluded by the known off-chop W2.
    focus = result.evidence.card_note_masks[0, 1, 0]
    immediate = (1 << 6) | (1 << 11)
    saves = ((1 << 1) | (1 << 21)) & ~(1 << (5 * color + 1))
    assert int(focus[int(hsm_types.CardNoteKind.PLAY)]) == immediate
    assert int(result.evidence.ready_masks[0, 1, 0, 0]) == immediate
    assert int(focus[int(hsm_types.CardNoteKind.TWO_SAVE)]) == saves
    connector = result.evidence.card_note_masks[0, 1, 1]
    assert int(connector[int(hsm_types.CardNoteKind.PROMPT)]) == 0
    assert int(connector[int(hsm_types.CardNoteKind.FINESSE)]) == 0
    assert reclued.capacity_overflow.tolist() == [False]
    assert result.result.capacity_overflow.tolist() == [[False]]


@pytest.mark.jax
def test_literal_connector_clue_reclaims_unsupported_delayed_routes():
    """Remove disproved connections while preserving independently saved identities."""
    # Bob's unknown one supports three delayed colors beside direct and Save cases.
    machine, authority = _unknown_established_one_boundary(3)
    state = machine.initialize(authority)
    focus_id = state.hand_card_ids[0, 1, 0]
    after = semantic_test_fixtures.after_clue(
        authority, target=1, rank=1, next_player=2,
    )
    first = _step_selected(
        machine, state, authority, after, jnp.asarray([21]),
        jnp.asarray([True]), jnp.asarray([False]),
    )
    assert first.follows.tolist() == [True]
    stored = first.next_state
    focused = (stored.route_focus_card_id[0] == focus_id) & (stored.route_variant_bits[0] != 0)
    assert bool(jnp.any(focused & (stored.route_prerequisite_count[0] > 0)))

    # White excludes R1/B1 suppliers and excludes W2 on the untouched old focus.
    narrowed = semantic_test_fixtures.after_clue(
        after, target=1, color=3, next_player=1,
    )
    second = _step_selected(
        machine, stored, after, narrowed, jnp.asarray([18]),
        jnp.asarray([True]), jnp.asarray([False]),
    )
    assert second.follows.tolist() == [True]
    assert second.capacity_overflow.tolist() == [False]
    retained = second.next_state
    focused = (retained.route_focus_card_id[0] == focus_id) & (retained.route_variant_bits[0] != 0)
    assert not bool(jnp.any(focused & (retained.route_prerequisite_count[0] > 0)))

    # R2 and B2 still have independent Save explanations; their identities survive.
    immediate = (1 << 6) | (1 << 11)
    saves = (1 << 1) | (1 << 21)
    kinds = retained.route_final_kind[0] & hsm_types.ROUTE_KIND_MASK
    for kind, expected in ((hsm_types.RouteKind.PLAY, immediate),
                           (hsm_types.RouteKind.SAVE, saves)):
        masks = jnp.where(focused & (kinds == int(kind)), retained.route_identity_mask[0], 0)
        assert int(jnp.bitwise_or.reduce(masks)) == expected
    result = _profile_actions(
        retained, narrowed, jnp.asarray([[5]]), jnp.asarray([[True]]), machine.topology,
    )
    notes = result.evidence.card_note_masks[0, 1, 0]
    assert int(notes[int(hsm_types.CardNoteKind.PLAY)]) == immediate
    assert int(notes[int(hsm_types.CardNoteKind.TWO_SAVE)]) == saves
    assert int(result.evidence.ready_masks[0, 1, 0, 0]) == immediate
    assert result.result.capacity_overflow.tolist() == [[False]]


def _after_connector_play(authority, color, slot=1):
    """Reveal Bob's original one and compact his hand without a draw.

    Args:
        authority: Three-player fixture after Bob's rank-two clue.
        color: Physical color of the successfully revealed one.
        slot: Original supplier's hand slot before compaction.

    Returns:
        A partial engine boundary after successfully playing Bob's slot one.
    """
    # Move the same surviving cards and their literal knowledge together.
    fields = {}
    for name in (
        "player_hands", "card_knowledge", "colors_revealed", "ranks_revealed"
    ):
        values = getattr(authority, name)
        shifted = values.at[:, 1, slot:-1].set(values[:, 1, slot + 1:])
        fields[name] = shifted.at[:, 1, -1].set(0)
    return authority.replace(
        **fields,
        fireworks=authority.fireworks.at[:, color, 0].set(1),
        score=authority.score + 1,
        turn=authority.turn + 1,
        cur_player_idx=jax.nn.one_hot(2, 3)[None],
    )


@pytest.mark.jax
@pytest.mark.parametrize("color", [0, 3, 4], ids=["red", "white", "blue"])
def test_successful_connector_revelation_preserves_independent_saves(color):
    """Resolve only matching Plays while keeping independent Saves and vetoes.

    Args:
        color: Revealed supplier color, unknown when the two was clued.
    """
    # Give the ambiguous two before publicly answering its matching dependency.
    machine, authority = _unknown_established_one_boundary(color)
    clued = semantic_test_fixtures.after_clue(authority, target=1, rank=1)
    clue = _step_selected(
        machine, machine.initialize(authority), authority, clued,
        jnp.asarray([21]), jnp.asarray([True]), jnp.asarray([False]),
    )
    revealed = _after_connector_play(clued, color)
    played = _step_selected(
        machine, clue.next_state, clued, revealed,
        jnp.asarray([6]), jnp.asarray([True]), jnp.asarray([False]),
    )
    assert played.follows.tolist() == [True]
    assert played.capacity_overflow.tolist() == [False]

    # One dependent Play becomes ready; independent Saves still veto playing
    # an identity that is not yet ready on its own firework stack.
    bob = revealed.replace(cur_player_idx=jax.nn.one_hot(1, 3)[None])
    result = _profile_actions(
        played.next_state, bob, jnp.asarray([[5]]),
        jnp.asarray([[True]]), machine.topology,
    )
    focus = result.evidence.card_note_masks[0, 1, 0]
    ready = (1 << 6) | (1 << 11) | (1 << (5 * color + 1))
    assert int(focus[int(hsm_types.CardNoteKind.PLAY)]) == ready
    assert int(result.evidence.ready_masks[0, 1, 0, 0]) == ready
    independent = ((1 << 1) | (1 << 21)) & ~(1 << (5 * color + 1))
    assert int(focus[int(hsm_types.CardNoteKind.TWO_SAVE)]) & independent == independent
    assert result.result.follows.tolist() == [[False]]
    assert result.result.capacity_overflow.tolist() == [[False]]

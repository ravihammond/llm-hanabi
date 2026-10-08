# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Learn hidden identities from trusted discards through selected advancement."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_relationships
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import semantic_model
from tests.src.rl.conventions.h_group import semantic_test_fixtures as cases
from tests.src.rl.conventions.h_group.finesse_connection_test_support import (
    complete_deck,
)


_profile = jax.jit(
    semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
)


def _saved_two_boundary():
    """Arrange a saved R2/G2 beside Alice's independently known R2.

    Returns:
        Machine, physically consistent authority, and retained convention state.
    """
    # Both physical R2 copies are in hands. Bob can still imagine G2 because
    # Alice's visible R2 leaves one physical copy available in either case.
    hands = {0: (5, 1, 12, 18, 24), 1: (0, 1, 7, 16, 22)}
    authority = complete_deck(cases.authority_boundary(
        2, hands, fireworks=(0, 0, 0, 0, 0)
    ), hands)
    red_two, either_two = 1 << 1, (1 << 1) | (1 << 11)
    masks = jnp.asarray([red_two, either_two], jnp.uint32)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, :, 1].set(
            (masks[:, None] & hsm_types.IDENTITY_BITS) != 0
        ),
        ranks_revealed=authority.ranks_revealed.at[0, :, 1, 1].set(1),
        info_tokens=jnp.zeros_like(authority.info_tokens).at[0, :5].set(1),
    )
    machine = h_group.HSM(game_topology.Topology.standard(2))
    state = machine.initialize(authority).replace(early_game_active=jnp.asarray([False]))

    # A clue stores its positive touch separately from its Save meaning. Keep
    # both original masks intact without demanding two distinct useful copies.
    for owner, mask in enumerate((red_two, either_two)):
        state = observer_state.insert_good_touch_facts(
            state, valid=jnp.asarray([True]), card_id=state.hand_card_ids[:, owner, 1],
            identity_mask=jnp.asarray([mask], jnp.uint32),
            variant_bits=jnp.asarray([3], jnp.uint32), requires_useful_copy=False,
        )
    state = state.replace(
        route_variant_bits=state.route_variant_bits.at[0, 0].set(3),
        route_group_id=state.route_group_id.at[0, 0].set(0),
        route_focus_card_id=state.route_focus_card_id.at[0, 0].set(state.hand_card_ids[0, 1, 1]),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(either_two),
        route_final_kind=state.route_final_kind.at[0, 0].set(
            int(hsm_types.RouteKind.SAVE) | hsm_types.SAVE_TWO_FLAG
        ),
    )
    return machine, authority, state


def _bob_evidence(machine, authority, state):
    """Inspect Bob's canonical convention evidence without advancing any cards.

    Args:
        machine: Standard two-player HSM used for the real selected action.
        authority: Current physically consistent game boundary.
        state: Matching convention state before or after Alice's discard.

    Returns:
        Profiler evidence produced by the shared production classifier.
    """
    # Selecting Bob's observer frame reveals his knowledge rather than Alice's
    # visible certainty about the actual card in his hand.
    observed = authority.replace(
        cur_player_idx=jnp.zeros_like(authority.cur_player_idx).at[0, 1].set(1)
    )
    return _profile(
        state, observed, jnp.asarray([[0]], jnp.int32),
        jnp.asarray([[True]]), machine.topology,
    ).evidence


def _two_supplier_boundary():
    """Arrange two ambiguous playable suppliers beside Alice's unclued R3.

    Returns:
        Machine, physically consistent authority, and original saved meanings.
    """
    # Keep the original saved-two setup, adding a weak second possible supplier.
    machine, authority, state = _saved_two_boundary()
    either_two = jnp.uint32((1 << 1) | (1 << 11))
    hands = {0: (5, 1, 2, 18, 24), 1: (0, 1, 11, 16, 22)}
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 0, 2].set(cases.card(2))
        .at[0, 1, 2].set(cases.card(11)),
        fireworks=authority.fireworks.at[0, jnp.asarray([0, 2]), 0].set(1),
        score=jnp.asarray([2], authority.score.dtype),
        card_knowledge=authority.card_knowledge.at[0, 1, 2].set(
            (either_two & hsm_types.IDENTITY_BITS) != 0
        ),
        ranks_revealed=authority.ranks_revealed.at[0, 1, 2, 1].set(1),
        num_cards_dealt=authority.num_cards_dealt + 2,
        remaining_deck_size=authority.remaining_deck_size - 2,
    )
    # The two public ones have already left hands; remove their copies from the
    # undrawn deck alongside the ten current cards before any real selected turn.
    authority = complete_deck(authority, {**hands, 2: (0, 10)})
    state = state.replace(
        variant_guard_masks=state.variant_guard_masks.at[0, 1, 2].set(either_two)
    )
    state = observer_state.insert_good_touch_facts(
        state, valid=jnp.asarray([True]), card_id=state.hand_card_ids[:, 1, 2],
        identity_mask=jnp.asarray([either_two], jnp.uint32),
        variant_bits=jnp.asarray([3], jnp.uint32), requires_useful_copy=False,
    )
    return machine, authority, state


@pytest.mark.jax
def test_trusted_discard_identifies_saved_two_without_creating_prompt():
    """Learn R2 from Alice's trusted discard and restore Bob's useful Save."""
    machine, authority, state = _saved_two_boundary()
    before = _bob_evidence(machine, authority, state)
    notes = before.card_note_masks[0, 1, 1]

    # Bob genuinely considers both identities before seeing the action. Alice
    # duplicates only R2, so his compact Good Touch assumption currently says G2.
    assert int(notes[hsm_types.CardNoteKind.TWO_SAVE]) == (1 << 1) | (1 << 11)
    assert int(notes[hsm_types.CardNoteKind.GOOD_TOUCH]) == 1 << 11
    assert int(notes[hsm_types.CardNoteKind.DUPLICATED]) == 1 << 1
    assert int(before.note_identities[0, 1, 1]) == 1 << 11

    # Slot one is positively clued and cannot be Chop. Its trusted discard
    # therefore teaches Bob that his saved card supplies the necessary R2.
    after, update = cases.selected_turn(state, authority, 1, num_players=2)
    assert update.follows.tolist() == [True]
    assert update.violations.tolist() == [False]
    assert update.capacity_overflow.tolist() == [False]
    evidence = _bob_evidence(machine, after, update.next_state)
    notes = evidence.card_note_masks[0, 1, 1]

    # The removed duplicate restores usefulness; identity evidence supplies no
    # new Prompt, Finesse, or ready response on the saved stable card.
    assert int(notes[hsm_types.CardNoteKind.TWO_SAVE]) == 1 << 1
    assert int(notes[hsm_types.CardNoteKind.GOOD_TOUCH]) == 1 << 1
    assert int(notes[hsm_types.CardNoteKind.DUPLICATED]) == 0
    assert int(notes[hsm_types.CardNoteKind.PROMPT]) == 0
    assert int(notes[hsm_types.CardNoteKind.FINESSE]) == 0
    assert int(evidence.note_identities[0, 1, 1]) == 1 << 1
    assert not bool(jnp.any(evidence.ready_masks[0, 1, 1]))


@pytest.mark.jax
@pytest.mark.parametrize("capacity", [0, 1], ids=["empty-bank", "short-bank"])
def test_discard_relationship_allocation_failure_preserves_evidence_and_lifecycle(capacity):
    """Skip an incomplete deduction while preserving the original verdict.

    Args:
        capacity: Synthetic relationship capacity below target ID one's slot.
    """
    machine, authority, state = _saved_two_boundary()
    state = state.replace(relation_words=state.relation_words[:, :capacity])
    original_target = int(state.hand_card_ids[0, 0, 1])
    saved_card = int(state.hand_card_ids[0, 1, 1])
    assert original_target == 1
    classified = _profile(
        state, authority, jnp.asarray([[1]], jnp.int32),
        jnp.asarray([[True]]), machine.topology,
    )
    assert classified.result.follows.tolist() == [[True]]
    assert classified.result.capacity_overflow.tolist() == [[False]]
    after, update = cases.selected_turn(state, authority, 1, num_players=2)
    retained = update.next_state
    assert update.capacity_overflow.tolist() == retained.capacity_overflow.tolist() == [False]
    assert update.follows.tolist() == [True]
    assert update.violations.tolist() == [False]
    assert retained.relation_words.shape == state.relation_words.shape
    assert jnp.array_equal(retained.relation_words, state.relation_words)

    # The failed allocation must not rewrite Bob's surviving raw Save or touch.
    for field in ("route_focus_card_id", "route_identity_mask", "route_final_kind", "route_variant_bits"):
        assert jnp.array_equal(getattr(retained, field), getattr(state, field))
    original_touch = state.good_touch_card_id == saved_card
    surviving_touch = retained.good_touch_card_id == saved_card
    assert int(jnp.sum(original_touch)) == int(jnp.sum(surviving_touch)) == 1
    for field in ("good_touch_identity_mask", "good_touch_variant_bits", "good_touch_evidence_kind"):
        assert jnp.array_equal(getattr(retained, field)[surviving_touch], getattr(state, field)[original_touch])

    # Public removal and replacement proceed despite the failed semantic write.
    assert original_target not in retained.hand_card_ids[0, 0].tolist()
    assert int(retained.hand_card_ids[0, 1, 1]) == saved_card
    assert int(retained.hand_card_ids[0, 0, 4]) == int(authority.num_cards_dealt[0])
    assert int(after.num_cards_dealt[0]) == int(authority.num_cards_dealt[0]) + 1
    assert int(jnp.sum(after.remaining_deck_size[0])) == int(jnp.sum(authority.remaining_deck_size[0])) - 1
    assert jnp.array_equal(after.player_hands[0, 0, 4], authority.deck[0, authority.num_cards_dealt[0]])
    assert int(jnp.sum(after.discard_pile[0, :, 0, 1])) == 1
    assert jnp.array_equal(after.fireworks, authority.fireworks)
    views, _ = cases.project_views(
        retained, after, jnp.asarray([[0]], jnp.int32), machine.topology,
        all_outer=True, variant_limit=2,
    )
    assert not bool(jnp.any(views.capacity_overflow))
    active_bob = views.variant_active[0] & (views.outer_observer[0] == 1)
    supported = jnp.bitwise_or.reduce(jnp.where(active_bob, views.semantic_identity_masks[0, :, 1, 1], 0))
    assert int(supported) == (1 << 1) | (1 << 11)


@pytest.mark.jax
def test_failed_discard_allocation_preserves_prior_relationship_and_complete_lifecycle_state():
    """Keep prior evidence and the trusted verdict when a new record cannot fit."""
    machine, authority, state = _saved_two_boundary()
    # Make the preexisting identity record redundant with public literal facts.
    # This controlled record boundary does not assert a replay-reachable history.
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 1, 0].set(jax.nn.one_hot(0, 25))
    )
    state = state.replace(variant_guard_masks=state.variant_guard_masks.at[0, 1, 0].set(1))
    sources = jnp.zeros_like(state.hand_card_ids, dtype=jnp.bool_).at[0, 1, 0].set(True)
    state = identity_relationships.insert_coverage(
        state, removed_card_id=jnp.asarray([0]), actor=jnp.asarray([0]),
        identities=jnp.asarray([1], jnp.uint32), sources=sources,
        enabled=jnp.asarray([[False, True]]),
    )
    state = state.replace(relation_words=state.relation_words[:, :1])
    assert not bool(jnp.any(state.capacity_overflow))
    assert bool(jnp.any(state.relation_words))
    assert _bob_supported_identities(machine, authority, state, 0) == 1
    inspected = _profile(
        state, authority, jnp.asarray([[1]], jnp.int32),
        jnp.asarray([[True]]), machine.topology,
    )
    assert inspected.result.follows.tolist() == [[True]]
    assert inspected.result.capacity_overflow.tolist() == [[False]]

    # The public transition is identical even though optional inference is skipped.
    frozen = state.replace(capacity_overflow=jnp.asarray([True]))
    expected_after, expected = cases.selected_turn(frozen, authority, 1, num_players=2)
    after, failed = cases.selected_turn(state, authority, 1, num_players=2)
    assert failed.capacity_overflow.tolist() == [False]
    assert failed.follows.tolist() == [True]
    assert failed.violations.tolist() == [False]
    assert failed.next_state.relation_words.shape[:2] == (1, 1)
    assert jnp.array_equal(failed.next_state.relation_words, state.relation_words)
    assert jnp.array_equal(failed.next_state.relation_words, expected.next_state.relation_words)
    for actual, reference in zip(jax.tree.leaves(after), jax.tree.leaves(expected_after), strict=True):
        assert jnp.array_equal(actual, reference)
    assert int(state.hand_card_ids[0, 0, 1]) not in failed.next_state.hand_card_ids[0, 0].tolist()
    assert int(failed.next_state.hand_card_ids[0, 0, 4]) == int(authority.num_cards_dealt[0])
    assert int(jnp.sum(after.discard_pile[0, :, 0, 1])) == 1
    assert jnp.array_equal(failed.next_state.route_identity_mask, state.route_identity_mask)
    saved_card = state.hand_card_ids[0, 1, 1]
    surviving = failed.next_state.good_touch_card_id == saved_card
    assert int(jnp.sum(surviving)) == 1
    assert int(failed.next_state.good_touch_identity_mask[surviving][0]) == (1 << 1) | (1 << 11)


@pytest.mark.jax
def test_empty_relationship_bank_allows_violating_discard_without_overflow():
    """Avoid allocating evidence for a violation while advancing its real discard."""
    machine, authority, state = _saved_two_boundary()
    state = state.replace(relation_words=state.relation_words[:, :0])
    original_target = int(state.hand_card_ids[0, 0, 0])
    original_known_trash = int(state.hand_card_ids[0, 0, 1])
    inspected = _profile(
        state, authority, jnp.asarray([[0]], jnp.int32),
        jnp.asarray([[True]]), machine.topology,
    )
    # Alice must discard her known duplicated R2 in slot one before Chop.
    assert inspected.result.follows.tolist() == [[False]]
    assert inspected.result.violations.tolist() == [[True]]
    assert inspected.result.capacity_overflow.tolist() == [[False]]
    after, update = cases.selected_turn(state, authority, 0, num_players=2)
    assert update.follows.tolist() == [False]
    assert update.violations.tolist() == [True]
    assert update.capacity_overflow.tolist() == update.next_state.capacity_overflow.tolist() == [False]
    assert update.next_state.relation_words.shape[:2] == (1, 0)
    assert jnp.array_equal(update.next_state.relation_words, state.relation_words)
    assert original_target not in update.next_state.hand_card_ids[0, 0].tolist()
    assert int(update.next_state.hand_card_ids[0, 0, 0]) == original_known_trash
    assert int(update.next_state.hand_card_ids[0, 0, 4]) == int(authority.num_cards_dealt[0])
    assert int(after.num_cards_dealt[0]) == int(authority.num_cards_dealt[0]) + 1
    assert jnp.array_equal(after.player_hands[0, 0, 4], authority.deck[0, authority.num_cards_dealt[0]])
    assert int(jnp.sum(after.discard_pile[0, :, 1, 0])) == 1
    for field in ("good_touch_card_id", "good_touch_identity_mask", "good_touch_variant_bits"):
        assert jnp.array_equal(getattr(update.next_state, field), getattr(state, field))
    assert _bob_supported_identities(machine, after, update.next_state, 1) == (1 << 1) | (1 << 11)


@pytest.mark.jax
def test_trusted_discard_supplier_disjunction_supports_a_later_connection():
    """Use a retained R2 supplier OR without identifying either individual card."""
    machine, authority, state = _two_supplier_boundary()
    after, update = cases.selected_turn(state, authority, 1, num_players=2)
    assert update.follows.tolist() == [True]
    assert update.violations.tolist() == [False]
    assert update.capacity_overflow.tolist() == [False]

    # Neither supplier is individually identified. Their joint guarantee is
    # enough because both R2/G2 possibilities are independently playable.
    evidence = _bob_evidence(machine, after, update.next_state)
    notes = evidence.card_note_masks[0, 1]
    either_two = (1 << 1) | (1 << 11)
    assert int(notes[1, hsm_types.CardNoteKind.GOOD_TOUCH]) == either_two
    assert int(notes[2, hsm_types.CardNoteKind.GOOD_TOUCH]) == either_two

    # Bob's rank-three clue can rely on the collectively guaranteed R2. Plain
    # marginal repair would incorrectly admit both original suppliers as G2.
    clue = _profile(
        update.next_state, after, jnp.asarray([[17]], jnp.int32),
        jnp.asarray([[True]]), machine.topology,
    )
    assert clue.result.capacity_overflow.tolist() == [[False]]
    assert int(clue.evidence.meaning_identities.delayed_play[0, 0]) & (1 << 2)


@pytest.mark.jax
def test_revealing_one_supplier_resolves_the_original_discard_disjunction():
    """A G2 reveal identifies the other original supplier without involving its draw."""
    machine, authority, state = _two_supplier_boundary()
    after_discard, discard = cases.selected_turn(state, authority, 1, num_players=2)
    assert discard.follows.tolist() == [True]
    before = _bob_evidence(machine, after_discard, discard.next_state)
    either_two = (1 << 1) | (1 << 11)
    assert int(before.card_note_masks[0, 1, 1, hsm_types.CardNoteKind.GOOD_TOUCH]) == either_two
    assert int(before.card_note_masks[0, 1, 2, hsm_types.CardNoteKind.GOOD_TOUCH]) == either_two

    # Bob can play either ambiguous source. The second really is G2, so its
    # public reveal removes that disjunct from the original R2 supplier clause.
    original_source = int(discard.next_state.hand_card_ids[0, 1, 2])
    after_play, played = cases.selected_turn(
        discard.next_state, after_discard, 7, num_players=2
    )
    assert played.follows.tolist() == [True]
    assert played.violations.tolist() == [False]
    assert played.capacity_overflow.tolist() == [False]
    evidence = _bob_evidence(machine, after_play, played.next_state)
    notes = evidence.card_note_masks[0, 1]
    assert int(notes[1, hsm_types.CardNoteKind.TWO_SAVE]) == 1 << 1
    assert int(notes[1, hsm_types.CardNoteKind.GOOD_TOUCH]) == 1 << 1
    assert int(evidence.note_identities[0, 1, 1]) == 1 << 1

    # The newly drawn card has a fresh stable identity and receives no positive
    # meaning or response instruction from the card it replaced.
    assert int(played.next_state.hand_card_ids[0, 1, 4]) != original_source
    for kind in (hsm_types.CardNoteKind.TWO_SAVE, hsm_types.CardNoteKind.GOOD_TOUCH,
                 hsm_types.CardNoteKind.PROMPT, hsm_types.CardNoteKind.FINESSE):
        assert int(notes[4, kind]) == 0
    assert not bool(jnp.any(evidence.ready_masks[0, 1, 4]))


@pytest.mark.jax
def test_playing_matching_supplier_satisfies_the_original_discard_disjunction():
    """Release a satisfied R2 supplier OR without constraining the other source."""
    machine, authority, state = _two_supplier_boundary()
    after_discard, discard = cases.selected_turn(state, authority, 1, num_players=2)
    assert discard.follows.tolist() == [True]
    assert discard.capacity_overflow.tolist() == [False]
    before = _bob_evidence(machine, after_discard, discard.next_state)
    either_two = (1 << 1) | (1 << 11)
    for slot in (1, 2):
        assert int(before.card_note_masks[0, 1, slot, hsm_types.CardNoteKind.GOOD_TOUCH]) == either_two

    # The first source really is R2. Its successful public play satisfies the
    # historical OR; it must not leave a new R2 obligation on the other source.
    original_source = int(discard.next_state.hand_card_ids[0, 1, 1])
    remaining_source = int(discard.next_state.hand_card_ids[0, 1, 2])
    after_play, played = cases.selected_turn(
        discard.next_state, after_discard, 6, num_players=2
    )
    assert played.follows.tolist() == [True]
    assert played.violations.tolist() == [False]
    assert played.capacity_overflow.tolist() == [False]
    assert int(after_play.fireworks[0, 0, 1]) == 1
    assert int(played.next_state.hand_card_ids[0, 1, 1]) == remaining_source
    evidence = _bob_evidence(machine, after_play, played.next_state)
    notes = evidence.card_note_masks[0, 1]

    # R2 is now publicly played and its other copy was discarded. The surviving
    # original source can therefore only be G2, which remains useful and playable.
    assert int(notes[1, hsm_types.CardNoteKind.GROUNDED]) == 1 << 11
    assert int(notes[1, hsm_types.CardNoteKind.GOOD_TOUCH]) == 1 << 11
    assert int(notes[1, hsm_types.CardNoteKind.DUPLICATED]) == 0
    assert int(evidence.note_identities[0, 1, 1]) == 1 << 11
    assert int(played.next_state.hand_card_ids[0, 1, 4]) not in (original_source, remaining_source)
    for kind in (hsm_types.CardNoteKind.TWO_SAVE, hsm_types.CardNoteKind.GOOD_TOUCH,
                 hsm_types.CardNoteKind.PROMPT, hsm_types.CardNoteKind.FINESSE):
        assert int(notes[4, kind]) == 0
    assert not bool(jnp.any(evidence.ready_masks[0, 1, 4]))


def _visible_competing_supplier_boundary():
    """Keep a third R1 physically possible behind Alice's two known R1 copies.

    Returns:
        Machine, authority with a controlled non-R1 draw, and shared weak facts.
    """
    hands = {0: (6, 0, 0, 18, 24), 1: (7, 10, 8, 16, 22)}
    authority = complete_deck(cases.authority_boundary(
        2, hands, fireworks=(0, 0, 0, 0, 0)
    ), hands)
    red_one, either_one = jnp.uint32(1), jnp.uint32((1 << 0) | (1 << 10))
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, 1:3].set(
            (red_one & hsm_types.IDENTITY_BITS) != 0
        ).at[0, 1, 1].set((either_one & hsm_types.IDENTITY_BITS) != 0),
        ranks_revealed=authority.ranks_revealed.at[0, 0, 1:3, 0].set(1)
        .at[0, 1, 1, 0].set(1),
        colors_revealed=authority.colors_revealed.at[0, 0, 1:3, 0].set(1),
        info_tokens=jnp.zeros_like(authority.info_tokens).at[0, :5].set(1),
        # The sorted remainder starts with R1 then R2. Drawing R2 leaves the
        # third R1 available to Bob's hypothesis after Alice discards one copy.
        deck=authority.deck.at[0, 10].set(authority.deck[0, 11])
        .at[0, 11].set(authority.deck[0, 10]),
    )
    machine = h_group.HSM(game_topology.Topology.standard(2))
    state = machine.initialize(authority).replace(early_game_active=jnp.asarray([False]))
    for owner, slot, mask in ((0, 1, red_one), (0, 2, red_one), (1, 1, either_one)):
        state = observer_state.insert_good_touch_facts(
            state, valid=jnp.asarray([True]), card_id=state.hand_card_ids[:, owner, slot],
            identity_mask=mask[None], variant_bits=jnp.asarray([3], jnp.uint32),
            requires_useful_copy=False,
        )
    return machine, authority, state


def _bob_supported_identities(machine, authority, state, slot):
    """Read complete semantic support rather than preferred compact-note identities.

    Args:
        machine: Standard two-player production HSM.
        authority: Matching public engine boundary.
        state: Retained observer records at that boundary.
        slot: Bob's current slot whose supported identities are required.

    Returns:
        Packed identities supported by Bob's active original interpretations.
    """
    # Good Touch deliberately removes duplicated identities from compact notes;
    # the semantic projection retains both reasons' original identity support.
    observed = authority.replace(
        cur_player_idx=jnp.zeros_like(authority.cur_player_idx).at[0, 1].set(1)
    )
    views, _ = cases.project_views(
        state, observed, jnp.asarray([[0]], jnp.int32), machine.topology,
        all_outer=True, variant_limit=2,
    )
    assert not bool(jnp.any(views.capacity_overflow))
    active = views.variant_active & (views.outer_observer == 1)
    assert bool(jnp.any(active))
    return int(jnp.bitwise_or.reduce(jnp.where(
        active[0], views.semantic_identity_masks[0, :, 1, slot], jnp.uint32(0)
    )))


@pytest.mark.jax
def test_visible_competing_supplier_preserves_hidden_discard_ambiguity():
    """A visible independent R1 prevents a trusted discard from identifying Bob."""
    machine, authority, state = _visible_competing_supplier_boundary()
    either_one = (1 << 0) | (1 << 10)
    assert _bob_supported_identities(machine, authority, state, 1) == either_one
    visible_source = int(state.hand_card_ids[0, 0, 2])

    # Alice's slot zero is Chop; her two clued R1 cards duplicate each other.
    # Either known duplicate therefore permits a trusted non-Chop discard.
    after, update = cases.selected_turn(state, authority, 1, num_players=2)
    assert update.follows.tolist() == [True]
    assert update.violations.tolist() == [False]
    assert update.capacity_overflow.tolist() == [False]
    assert int(update.next_state.hand_card_ids[0, 0, 1]) == visible_source
    assert int(jnp.argmax(after.player_hands[0, 0, 4].reshape(-1))) == 1
    assert _bob_supported_identities(machine, after, update.next_state, 1) == either_one

    # The visible survivor already supplies R1. Bob may still hold either
    # identity even though the preferred compact note shows useful G1 alone.
    evidence = _bob_evidence(machine, after, update.next_state)
    notes = evidence.card_note_masks[0, 1, 1]
    assert int(notes[hsm_types.CardNoteKind.GROUNDED]) == either_one
    assert int(notes[hsm_types.CardNoteKind.DUPLICATED]) == 1 << 0
    assert int(notes[hsm_types.CardNoteKind.GOOD_TOUCH]) == 1 << 10


def _chop_two_boundary(bob_identity):
    """Place an unpromised, negative-clue-known R2 on Alice's positional Chop.

    Args:
        bob_identity: Actual R2 or G2 beneath Bob's unchanged ambiguous Save.

    Returns:
        Machine, physically complete authority, and matching direct records.
    """
    machine, authority, state = _saved_two_boundary()
    order = jnp.asarray([1, 0, 2, 3, 4])
    original_target = state.hand_card_ids[0, 0, 1]
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 0].set(
            authority.player_hands[0, 0, order]
        ).at[0, 1, 1].set(cases.card(bob_identity)),
        card_knowledge=authority.card_knowledge.at[0, 0].set(
            authority.card_knowledge[0, 0, order]
        ),
        # Negative clues may leave a singleton without a positive literal mark.
        ranks_revealed=authority.ranks_revealed.at[0, 0].set(0),
        colors_revealed=authority.colors_revealed.at[0, 0].set(0),
    )
    authority = complete_deck(authority, {
        0: (1, 5, 12, 18, 24), 1: (0, bob_identity, 7, 16, 22),
    })
    removed = state.good_touch_card_id == original_target
    # Alice has no positive meaning: only Bob's independent positive R2 can
    # make her singleton Known Trash. Retain Bob's original Save and touch.
    state = state.replace(
        variant_guard_masks=state.variant_guard_masks.at[0, 0].set(
            state.variant_guard_masks[0, 0, order]
        ),
        good_touch_card_id=jnp.where(removed, jnp.int8(-1), state.good_touch_card_id),
        good_touch_identity_mask=jnp.where(removed, jnp.uint32(0), state.good_touch_identity_mask),
        good_touch_variant_bits=jnp.where(removed, jnp.uint32(0), state.good_touch_variant_bits),
        good_touch_evidence_kind=jnp.where(
            removed, jnp.int8(hsm_types.EvidenceKind.STRONG_POSITIVE),
            state.good_touch_evidence_kind,
        ),
    )
    return machine, authority, state


@pytest.mark.jax
@pytest.mark.parametrize("bob_identity", [1, 11], ids=["known-trash", "ordinary-chop"])
def test_chop_discard_preserves_hidden_identity_across_distinct_reasons(bob_identity):
    """Keep both Bob identities when either Known Trash or ordinary Chop suffices.

    Args:
        bob_identity: Actual R2 or G2, selecting Alice's different valid reason.
    """
    machine, authority, state = _chop_two_boundary(bob_identity)
    either_two = (1 << 1) | (1 << 11)
    assert _bob_supported_identities(machine, authority, state, 1) == either_two
    classified = _profile(
        state, authority, jnp.asarray([[0]], jnp.int32),
        jnp.asarray([[True]]), machine.topology,
    )
    assert classified.evidence.chop.tolist() == [[True]]
    assert classified.evidence.known_trash.tolist() == [[bob_identity == 1]]
    assert classified.result.follows.tolist() == [[True]]

    # R2 in Bob's hand permits Known Trash; G2 permits ordinary Chop because
    # Alice has no Known Trash. The trusted action cannot distinguish those worlds.
    after, update = cases.selected_turn(state, authority, 0, num_players=2)
    assert update.follows.tolist() == [True]
    assert update.violations.tolist() == [False]
    assert update.capacity_overflow.tolist() == [False]
    assert int(jnp.argmax(after.player_hands[0, 0, 4].reshape(-1))) == 0
    assert _bob_supported_identities(machine, after, update.next_state, 1) == either_two
    evidence = _bob_evidence(machine, after, update.next_state)
    notes = evidence.card_note_masks[0, 1, 1]
    assert int(notes[hsm_types.CardNoteKind.TWO_SAVE]) == either_two
    assert int(notes[hsm_types.CardNoteKind.GOOD_TOUCH]) == either_two
    assert int(notes[hsm_types.CardNoteKind.DUPLICATED]) == 0
    assert int(evidence.note_identities[0, 1, 1]) == either_two


def _discard_order_equality_boundary(unrelated_strong=False):
    """Build a physical boundary with two independent possible duplicate sources.

    Args:
        unrelated_strong: Whether Alice's separate literal R3 has a strong touch.

    Returns:
        Machine, authority with one publicly played B1, and original weak sources.
    """
    # This is a controlled production-seam fixture, not a replay-proven history.
    # Three R1 copies are in hands; played B1 and Alice's B1 use only two copies.
    hands = {0: (0, 20, 2, 7, 17), 1: (0, 0, 6, 16, 21)}
    authority = cases.authority_boundary(2, hands, fireworks=(0, 0, 0, 0, 1))
    either_one = jnp.uint32((1 << 0) | (1 << 10))
    knowledge = jax.nn.one_hot(jnp.asarray(tuple(hands.values())), 25)[None]
    knowledge = knowledge.at[0, 0, 0].set((either_one & hsm_types.IDENTITY_BITS) != 0)
    knowledge = knowledge.at[0, 1, :2].set((either_one & hsm_types.IDENTITY_BITS) != 0)
    authority = authority.replace(
        card_knowledge=knowledge,
        ranks_revealed=authority.ranks_revealed.at[0, 0, :2, 0].set(1)
        .at[0, 1, :2, 0].set(1).at[0, 0, 2, 2].set(unrelated_strong),
        info_tokens=jnp.zeros_like(authority.info_tokens).at[0, :5].set(1),
        num_cards_dealt=authority.num_cards_dealt + 1,
        remaining_deck_size=authority.remaining_deck_size - 1,
    )
    # Charge the played card as well as all ten held cards. The next two draws
    # are the two R2 copies, so neither replacement physically supplies R1/G1.
    authority = complete_deck(authority, {**hands, 2: (20,)})
    machine = h_group.HSM(game_topology.Topology.standard(2))
    state = machine.initialize(authority).replace(early_game_active=jnp.asarray([False]))
    for slot in (0, 1):
        state = observer_state.insert_good_touch_facts(
            state, valid=jnp.asarray([True]), card_id=state.hand_card_ids[:, 1, slot],
            identity_mask=either_one[None], variant_bits=jnp.asarray([3], jnp.uint32),
            requires_useful_copy=False,
        )
    if unrelated_strong:
        state = observer_state.insert_good_touch_facts(
            state, valid=jnp.asarray([True]), card_id=state.hand_card_ids[:, 0, 2],
            identity_mask=jnp.asarray([1 << 2], jnp.uint32),
            variant_bits=jnp.asarray([3], jnp.uint32), requires_useful_copy=True,
        )
    return machine, authority, state


@pytest.mark.jax
@pytest.mark.parametrize("unrelated_strong", [False, True], ids=["weak-only", "unrelated-strong"])
def test_public_trash_discard_does_not_equate_hidden_duplicate_sources(unrelated_strong):
    """Preserve independent hidden sources before and after a real public play.

    Args:
        unrelated_strong: Whether an unrelated strong positive touch is retained.
    """
    machine, authority, state = _discard_order_equality_boundary(unrelated_strong)
    either_one = (1 << 0) | (1 << 10)
    for slot in (0, 1):
        assert _bob_supported_identities(machine, authority, state, slot) == either_one
    original_pair = state.hand_card_ids[0, 1, :2].tolist()
    after_discard, discard = cases.selected_turn(state, authority, 1, num_players=2)
    assert discard.follows.tolist() == [True]
    assert discard.violations.tolist() == [False]
    assert discard.capacity_overflow.tolist() == [False]
    assert int(jnp.argmax(after_discard.player_hands[0, 0, 4].reshape(-1))) == 1

    # Optional duplicates do not block the later public Trash. Choosing that
    # Trash therefore says nothing about whether Bob's sources match each other.
    before_play = _bob_evidence(machine, after_discard, discard.next_state)
    for slot in (0, 1):
        assert _bob_supported_identities(machine, after_discard, discard.next_state, slot) == either_one
        assert int(before_play.card_note_masks[0, 1, slot, hsm_types.CardNoteKind.DUPLICATED]) == 0
    assert _bob_source_assignment_is_feasible(
        machine, after_discard, discard.next_state, (0, 10)
    )
    after_play, played = cases.selected_turn(discard.next_state, after_discard, 5, num_players=2)
    assert played.follows.tolist() == [True]
    assert played.violations.tolist() == [False]
    assert played.capacity_overflow.tolist() == [False]
    assert int(after_play.fireworks[0, 0, 0]) == 1
    assert int(played.next_state.hand_card_ids[0, 1, 0]) == original_pair[1]
    assert _bob_supported_identities(machine, after_play, played.next_state, 0) == either_one

    # Revealing R1 makes that identity Trash but leaves G1 legitimate Good Touch.
    # The replacement receives neither the old identities nor a response role.
    evidence = _bob_evidence(machine, after_play, played.next_state)
    notes = evidence.card_note_masks[0, 1]
    assert int(notes[0, hsm_types.CardNoteKind.TRASH]) == 1 << 0
    assert int(notes[0, hsm_types.CardNoteKind.GOOD_TOUCH]) == 1 << 10
    assert int(evidence.note_identities[0, 1, 0]) == 1 << 10
    assert int(played.next_state.hand_card_ids[0, 1, 4]) not in original_pair
    assert int(jnp.argmax(after_play.player_hands[0, 1, 4].reshape(-1))) == 1
    assert _bob_supported_identities(machine, after_play, played.next_state, 4) != 1 << 0
    for kind in (hsm_types.CardNoteKind.PROMPT, hsm_types.CardNoteKind.FINESSE):
        assert int(notes[0, kind]) == int(notes[4, kind]) == 0
    assert int(notes[4, hsm_types.CardNoteKind.GOOD_TOUCH]) == 0
    assert not bool(jnp.any(evidence.ready_masks[0, 1, jnp.asarray([0, 4])]))


@pytest.mark.jax
def test_public_trash_discard_with_mixed_sources_preserves_their_independence():
    """Accept public Trash without equating its independent hidden suppliers."""
    machine, authority, state = _discard_order_equality_boundary()
    either_one = (1 << 0) | (1 << 10)
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 1, 1].set(cases.card(10))
    )
    authority = complete_deck(authority, {
        0: (0, 20, 2, 7, 17), 1: (0, 10, 6, 16, 21), 2: (20,),
    })
    # The mixed hand frees an R1. Draw R2 instead so Bob's copy capacities for
    # R1/G1 remain unchanged; duplication diagnostics detect an illicit equality.
    authority = authority.replace(
        deck=authority.deck.at[0, 11].set(authority.deck[0, 12])
        .at[0, 12].set(authority.deck[0, 11])
    )
    for slot in (0, 1):
        assert _bob_supported_identities(machine, authority, state, slot) == either_one
    classified = _profile(
        state, authority, jnp.asarray([[0, 1]], jnp.int32),
        jnp.asarray([[True, True]]), machine.topology,
    )
    # Alice sees both positive identities, so her earlier R1/G1 is expendable.
    # Its optional discard cannot prevent the later public-dead B1 discard.
    assert classified.evidence.known_trash.tolist() == [[True, True]]
    assert classified.result.follows.tolist() == [[True, True]]
    assert classified.result.violations.tolist() == [[False, False]]
    original_target = int(state.hand_card_ids[0, 0, 1])
    after, update = cases.selected_turn(state, authority, 1, num_players=2)
    assert update.follows.tolist() == [True]
    assert update.violations.tolist() == [False]
    assert update.capacity_overflow.tolist() == [False]
    assert original_target not in update.next_state.hand_card_ids[0, 0].tolist()
    assert int(jnp.argmax(after.player_hands[0, 0, 4].reshape(-1))) == 1
    assert int(after.num_cards_dealt[0]) == int(authority.num_cards_dealt[0]) + 1
    assert jnp.array_equal(after.fireworks, authority.fireworks)
    assert int(jnp.sum(after.discard_pile[0, :, 4, 0])) == 1
    evidence = _bob_evidence(machine, after, update.next_state)
    for slot in (0, 1):
        assert _bob_supported_identities(machine, after, update.next_state, slot) == either_one
        assert int(evidence.card_note_masks[0, 1, slot, hsm_types.CardNoteKind.DUPLICATED]) == 0


def _discard_order_three_identity_boundary():
    """Widen the two original weak sources while retaining Alice's earlier pair.

    Returns:
        Machine, physical authority, and records admitting R1/G1/Y1 for Bob.
    """
    machine, authority, state = _discard_order_equality_boundary()
    three_ones = jnp.uint32((1 << 0) | (1 << 5) | (1 << 10))
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 1, :2].set(
            (three_ones & hsm_types.IDENTITY_BITS) != 0
        )
    )
    original_sources = state.hand_card_ids[0, 1, :2]
    source_facts = jnp.any(
        state.good_touch_card_id[..., None] == original_sources, axis=-1
    )
    state = state.replace(
        variant_guard_masks=state.variant_guard_masks.at[0, 1, :2].set(three_ones),
        good_touch_identity_mask=jnp.where(
            source_facts, three_ones, state.good_touch_identity_mask
        ),
    )
    return machine, authority, state


def _bob_source_assignment_is_feasible(machine, authority, state, identities, slots=(0, 1)):
    """Query one counterfactual source assignment through Bob's original guards.

    Args:
        machine: Production HSM supplying the game's topology.
        authority: Unchanged physical boundary observed by Bob.
        state: Retained relationships before either original source is revealed.
        identities: Identity indices fixing Bob's selected original slots.
        slots: Current Bob slots whose joint possibility is queried.

    Returns:
        Whether Bob has a complete semantic assignment under those guards.
    """
    # Restrict only the receiving observer's hypothesis, never physical truth.
    masks = jnp.uint32(1) << jnp.asarray(identities, jnp.uint32)
    restricted = state.replace(
        variant_guard_masks=state.variant_guard_masks.at[0, 1, jnp.asarray(slots)].set(masks)
    )
    views, _ = cases.project_views(
        restricted, authority, jnp.asarray([[0]], jnp.int32), machine.topology,
        all_outer=True, variant_limit=2,
    )
    assert not bool(jnp.any(views.capacity_overflow))
    return bool(jnp.any(
        (views.outer_observer == 1) & views.grounding.observer_feasible
    ))


@pytest.mark.jax
def test_public_trash_discard_preserves_joint_mixed_source_possibilities():
    """Keep the R1/G1 source combination possible before and after a real play."""
    machine, authority, state = _discard_order_three_identity_boundary()
    three_ones = (1 << 0) | (1 << 5) | (1 << 10)
    original_pair = state.hand_card_ids[0, 1, :2].tolist()
    for slot in (0, 1):
        assert _bob_supported_identities(machine, authority, state, slot) == three_ones
    after_discard, discard = cases.selected_turn(state, authority, 1, num_players=2)
    assert discard.follows.tolist() == [True]
    assert discard.violations.tolist() == [False]
    assert discard.capacity_overflow.tolist() == [False]
    before_play = _bob_evidence(machine, after_discard, discard.next_state)
    # Choosing public Trash supplies no negative evidence about duplication.
    # Both mixed sources and sources with the third identity remain possible.
    for slot in (0, 1):
        assert _bob_supported_identities(machine, after_discard, discard.next_state, slot) == three_ones
        assert int(before_play.card_note_masks[0, 1, slot, hsm_types.CardNoteKind.DUPLICATED]) == 0
    assert _bob_source_assignment_is_feasible(machine, after_discard, discard.next_state, (0, 10))
    assert _bob_source_assignment_is_feasible(machine, after_discard, discard.next_state, (0, 5))
    after_play, played = cases.selected_turn(discard.next_state, after_discard, 5, num_players=2)
    assert played.follows.tolist() == [True]
    assert played.violations.tolist() == [False]
    assert played.capacity_overflow.tolist() == [False]
    assert int(after_play.fireworks[0, 0, 0]) == 1
    assert int(played.next_state.hand_card_ids[0, 1, 0]) == original_pair[1]
    assert _bob_supported_identities(machine, after_play, played.next_state, 0) == three_ones

    # R1 has become public Trash; Y1 and G1 still have useful possibilities.
    # Neither the surviving original card nor its replacement gets false roles.
    evidence = _bob_evidence(machine, after_play, played.next_state)
    notes = evidence.card_note_masks[0, 1]
    assert int(notes[0, hsm_types.CardNoteKind.TRASH]) == 1 << 0
    assert int(notes[0, hsm_types.CardNoteKind.GOOD_TOUCH]) == (1 << 5) | (1 << 10)
    assert int(notes[0, hsm_types.CardNoteKind.DUPLICATED]) == 0
    assert int(played.next_state.hand_card_ids[0, 1, 4]) not in original_pair
    assert int(jnp.argmax(after_play.player_hands[0, 1, 4].reshape(-1))) == 1
    assert _bob_supported_identities(machine, after_play, played.next_state, 4) & (1 << 10)
    for kind in (hsm_types.CardNoteKind.PROMPT, hsm_types.CardNoteKind.FINESSE):
        assert int(notes[0, kind]) == int(notes[4, kind]) == 0
    assert int(notes[4, hsm_types.CardNoteKind.GOOD_TOUCH]) == 0
    assert not bool(jnp.any(evidence.ready_masks[0, 1, jnp.asarray([0, 4])]))


def _unclued_copy_priority_boundary():
    """Arrange a trusted discard whose earlier live alternative needs a free copy.

    Returns:
        Machine, physical authority, and state with Bob's whole hand unclued.
    """
    # This controlled boundary charges both played red cards to the deck. Alice
    # sees one B2, leaving a B2 possibility for her earlier R2/B2 card.
    hands = {0: (1, 0, 7, 12, 17), 1: (21, 5, 10, 15, 20)}
    authority = cases.authority_boundary(2, hands, fireworks=(2, 0, 0, 0, 0))
    alice = jax.nn.one_hot(jnp.asarray(hands[0]), 25)
    either_two = jnp.uint32((1 << 1) | (1 << 21))
    alice = alice.at[0].set((either_two & hsm_types.IDENTITY_BITS) != 0)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0].set(alice),
        ranks_revealed=authority.ranks_revealed.at[0, 0, 0, 1].set(1)
        .at[0, 0, 1, 0].set(1),
        info_tokens=jnp.zeros_like(authority.info_tokens).at[0, :5].set(1),
        num_cards_dealt=authority.num_cards_dealt + 2,
        remaining_deck_size=authority.remaining_deck_size - 2,
    )
    authority = complete_deck(authority, {**hands, 2: (0, 1)})
    # Alice draws the spare R1 first; Bob's next draw is the unused B2. Moving
    # that copy within the undrawn deck preserves all physical multiplicities.
    next_draw = authority.num_cards_dealt[0] + 1
    blue_two = jnp.all(authority.deck[0] == cases.card(21), axis=(-2, -1))
    blue_two &= jnp.arange(authority.deck.shape[1]) >= authority.num_cards_dealt[0]
    blue_index = jnp.argmax(blue_two)
    authority = authority.replace(
        deck=authority.deck.at[0, next_draw].set(authority.deck[0, blue_index])
        .at[0, blue_index].set(authority.deck[0, next_draw])
    )
    machine = h_group.HSM(game_topology.Topology.standard(2))
    state = machine.initialize(authority).replace(early_game_active=jnp.asarray([False]))
    return machine, authority, state


@pytest.mark.jax
def test_trusted_discard_limits_unclued_copy_count_without_narrowing_each_card():
    """Learn that Bob cannot exhaust the live alternative to Alice's earlier card."""
    machine, authority, state = _unclued_copy_priority_boundary()
    assert bool(jnp.all(authority.card_knowledge[0, 1]))
    assert not bool(jnp.any(authority.ranks_revealed[0, 1]))
    assert not bool(jnp.any(authority.colors_revealed[0, 1]))
    assert _bob_source_assignment_is_feasible(machine, authority, state, (21, 21))

    # R1 in slot one is the first Known Trash only while the earlier R2/B2 card
    # has a live B2 witness. Two hidden B2s would remove that witness entirely.
    after, discard = cases.selected_turn(state, authority, 1, num_players=2)
    assert discard.follows.tolist() == [True]
    assert discard.violations.tolist() == [False]
    assert discard.capacity_overflow.tolist() == [False]
    assert not _bob_source_assignment_is_feasible(machine, after, discard.next_state, (21, 21))
    assert not _bob_source_assignment_is_feasible(
        machine, after, discard.next_state, (21, 21), slots=(3, 4)
    )
    assert _bob_source_assignment_is_feasible(machine, after, discard.next_state, (21, 5))
    assert _bob_source_assignment_is_feasible(machine, after, discard.next_state, (5, 10))

    # The relation covers all original cards, while each card can still be B2
    # or Y1. It neither creates a positive meaning nor identifies a supplier.
    for slot in range(5):
        supported = _bob_supported_identities(machine, after, discard.next_state, slot)
        assert supported & (1 << 21)
        assert supported & (1 << 5)


def _separate_earlier_live_witness_boundary(broader=0):
    """Give two earlier cards separate live witnesses using one spare blue one.

    Args:
        broader: Number of last earlier cards also permitting a green one.

    Returns:
        Production machine, complete authority, and initialized convention state.
    """
    # The domains have native rank-one shape, but this controlled boundary does
    # not claim a reconstructed clue history. Charge both public red plays.
    hands = {0: (0, 0, 1, 7, 12), 1: (20, 20, 5, 10, 15)}
    authority = cases.authority_boundary(2, hands, fireworks=(2, 0, 0, 0, 0))
    alice = jax.nn.one_hot(jnp.asarray(hands[0]), 25)
    either_one = jnp.uint32((1 << 0) | (1 << 20))
    earlier = either_one | jnp.where(jnp.arange(2) >= 2 - broader, jnp.uint32(1 << 10), 0)
    alice = alice.at[:2].set((earlier[:, None] & hsm_types.IDENTITY_BITS) != 0)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0].set(alice),
        ranks_revealed=authority.ranks_revealed.at[0, 0, :2, 0].set(1)
        .at[0, 0, 2, 1].set(1),
        info_tokens=jnp.zeros_like(authority.info_tokens).at[0, :5].set(1),
        num_cards_dealt=authority.num_cards_dealt + 2,
        remaining_deck_size=authority.remaining_deck_size - 2,
    )
    authority = complete_deck(authority, {**hands, 2: (0, 1)})
    machine = h_group.HSM(game_topology.Topology.standard(2))
    state = machine.initialize(authority).replace(early_game_active=jnp.asarray([False]))
    return machine, authority, state


@pytest.mark.jax
@pytest.mark.parametrize("broader", [0, 1, 2], ids=["equal", "anchor", "no-anchor"])
def test_multiple_earlier_cards_use_separate_live_witnesses_for_discard_priority(broader):
    """Reserve one spare B1 only when an earlier card has no other live witness.

    Args:
        broader: Number of earlier cards also permitting a green one.
    """
    machine, authority, state = _separate_earlier_live_witness_boundary(broader)
    assert _bob_source_assignment_is_feasible(
        machine, authority, state, (20, 20, 20), slots=(0, 1, 2)
    )

    # Alice can regard either earlier card as B1, although both cannot be B1
    # together. When either has no other live identity, her trusted R2 discard
    # excludes Bob exhausting B1. Broader domains on both retain a G1 witness.
    after, discard = cases.selected_turn(state, authority, 2, num_players=2)
    assert discard.follows.tolist() == [True]
    assert discard.violations.tolist() == [False]
    assert discard.capacity_overflow.tolist() == [False]
    assert _bob_source_assignment_is_feasible(
        machine, after, discard.next_state, (20, 20, 20), slots=(0, 1, 2)
    ) == (broader == 2)
    assert _bob_source_assignment_is_feasible(
        machine, after, discard.next_state, (20, 20, 5), slots=(0, 1, 2)
    )


@pytest.mark.jax
@pytest.mark.parametrize("slot", [0, 1], ids=["matching-reveal", "unrelated-reveal"])
def test_copy_limit_conditions_reveals_without_constraining_the_replacement(slot):
    """Keep the original cohort's allowance through public removal and a draw.

    Args:
        slot: Bob's B2 on Chop or his unrelated Y1 outside Chop.
    """
    machine, authority, state = _unclued_copy_priority_boundary()
    after_discard, discard = cases.selected_turn(state, authority, 1, num_players=2)
    assert discard.follows.tolist() == [True]
    original_cards = set(discard.next_state.hand_card_ids[0, 1].tolist())
    after_reveal, revealed = cases.selected_turn(
        discard.next_state, after_discard, slot, num_players=2
    )
    assert revealed.capacity_overflow.tolist() == [False]
    assert revealed.follows.tolist() == [slot == 0]
    assert revealed.violations.tolist() == [slot == 1]
    assert int(revealed.next_state.hand_card_ids[0, 1, 4]) not in original_cards
    assert int(jnp.argmax(after_reveal.player_hands[0, 1, 4].reshape(-1))) == 21

    # Revealing a counted B2 consumes the allowance; revealing Y1 leaves it.
    # Even a violating discard must condition prior evidence on public facts.
    for surviving_slot in range(4):
        supported = _bob_supported_identities(
            machine, after_reveal, revealed.next_state, surviving_slot
        )
        assert bool(supported & (1 << 21)) == (slot == 1)
    replacement = _bob_supported_identities(machine, after_reveal, revealed.next_state, 4)
    assert replacement & (1 << 21)
    if slot == 1:
        # The old hand can contain one B2 plus a second B2 in the fresh draw,
        # but two original members still cannot exhaust both physical copies.
        assert _bob_source_assignment_is_feasible(
            machine, after_reveal, revealed.next_state, (21, 21), slots=(0, 4)
        )
        assert not _bob_source_assignment_is_feasible(
            machine, after_reveal, revealed.next_state, (21, 21), slots=(0, 1)
        )


def _positive_earlier_witness_boundary(strong, broader=0):
    """Add an independently positive possible B1 to the earlier-card example.

    Args:
        strong: Whether Bob's positive source reserves a useful copy.
        broader: Number of earlier actor cards also permitting a green one.

    Returns:
        Production machine, complete authority, and matching retained meanings.
    """
    # Reinitialize after changing public knowledge so authority and the stored
    # guards agree. This remains a controlled boundary, not a replay history.
    machine, authority, _ = _separate_earlier_live_witness_boundary(broader)
    either_one = jnp.uint32((1 << 5) | (1 << 20))
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 1, 2].set(
            (either_one & hsm_types.IDENTITY_BITS) != 0
        ),
        ranks_revealed=authority.ranks_revealed.at[0, 1, 2, 0].set(1),
    )
    state = machine.initialize(authority).replace(early_game_active=jnp.asarray([False]))
    state = observer_state.insert_good_touch_facts(
        state, valid=jnp.asarray([True]), card_id=state.hand_card_ids[:, 1, 2],
        identity_mask=jnp.asarray([either_one], jnp.uint32),
        variant_bits=jnp.asarray([3], jnp.uint32), requires_useful_copy=strong,
    )
    return machine, authority, state


@pytest.mark.jax
@pytest.mark.parametrize("strong", [False, True], ids=["weak", "strong"])
@pytest.mark.parametrize("broader", [0, 1], ids=["equal", "anchor"])
def test_discard_priority_keeps_physical_bounds_without_excluding_positive_suppliers(strong, broader):
    """Reserve physical live witnesses without excluding optional duplicates.

    Args:
        strong: Whether the possible supplier has weak or strong positive evidence.
        broader: Number of earlier actor cards also permitting a green one.
    """
    machine, authority, state = _positive_earlier_witness_boundary(strong, broader)
    assert _bob_source_assignment_is_feasible(
        machine, authority, state, (20, 5, 20), slots=(0, 1, 2)
    )
    assert _bob_source_assignment_is_feasible(
        machine, authority, state, (20, 20, 20), slots=(0, 1, 3)
    )

    # Alice sees two unmarked B1s and positive Y1. One spare B1 independently
    # witnesses each earlier card being live, so the later R2 discard follows.
    after, discard = cases.selected_turn(state, authority, 2, num_players=2)
    assert discard.follows.tolist() == [True]
    assert discard.violations.tolist() == [False]
    assert discard.capacity_overflow.tolist() == [False]
    assert _bob_source_assignment_is_feasible(
        machine, after, discard.next_state, (20, 20, 5), slots=(0, 1, 2)
    )
    # A positive B1 still leaves one physical witness for each earlier card.
    # Only exhausting every B1 eliminates those separate live possibilities.
    assert _bob_source_assignment_is_feasible(
        machine, after, discard.next_state, (20, 5, 20), slots=(0, 1, 2)
    )
    assert not _bob_source_assignment_is_feasible(
        machine, after, discard.next_state, (20, 20, 20), slots=(0, 1, 3)
    )
    # Target omission keeps the physical count bound, while its own positive
    # role supplies no extra exclusion. The card can still be Y1 or B1.
    views, _ = cases.project_views(
        discard.next_state, after, jnp.asarray([[0]], jnp.int32), machine.topology,
        all_outer=True, variant_limit=2,
    )
    possible = views.card_notes.redundancy_possible_masks[0, 1, 1, 2]
    assert int(possible) & (1 << 5)
    assert int(possible) & (1 << 20)


@pytest.mark.jax
def test_positive_supplier_removal_keeps_old_copy_limit_without_restricting_draw():
    """Preserve the physical allowance when an original positive source leaves."""
    machine, authority, state = _positive_earlier_witness_boundary(False)
    # Put the spare B1 in Bob's next draw without changing physical counts.
    next_draw = authority.num_cards_dealt[0] + 1
    blue_one = jnp.all(authority.deck[0] == cases.card(20), axis=(-2, -1))
    blue_one &= jnp.arange(authority.deck.shape[1]) >= authority.num_cards_dealt[0]
    blue_index = jnp.argmax(blue_one)
    authority = authority.replace(
        deck=authority.deck.at[0, next_draw].set(authority.deck[0, blue_index])
        .at[0, blue_index].set(authority.deck[0, next_draw])
    )
    after_discard, discard = cases.selected_turn(state, authority, 2, num_players=2)
    assert discard.follows.tolist() == [True]
    original_cards = set(discard.next_state.hand_card_ids[0, 1].tolist())

    # Revealing Y1 leaves the two-copy allowance unchanged. It still binds
    # surviving original cards, even after this violating discard.
    after_reveal, revealed = cases.selected_turn(
        discard.next_state, after_discard, 2, num_players=2
    )
    assert revealed.capacity_overflow.tolist() == [False]
    assert revealed.violations.tolist() == [True]
    assert int(revealed.next_state.hand_card_ids[0, 1, 4]) not in original_cards
    assert int(jnp.argmax(after_reveal.player_hands[0, 1, 4].reshape(-1))) == 20
    assert _bob_source_assignment_is_feasible(
        machine, after_reveal, revealed.next_state, (20, 20, 20), slots=(0, 1, 4)
    )
    assert not _bob_source_assignment_is_feasible(
        machine, after_reveal, revealed.next_state, (20, 20, 20), slots=(0, 1, 2)
    )


@pytest.mark.jax
def test_violating_discard_does_not_impose_an_unclued_copy_limit():
    """Preserve a physically feasible two-copy hand after an invalid later discard."""
    machine, authority, state = _unclued_copy_priority_boundary()
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 1, 1].set(cases.card(21))
    )
    authority = complete_deck(authority, {
        0: (1, 0, 7, 12, 17), 1: (21, 21, 10, 15, 20), 2: (0, 1),
    })

    # Both B2s are now visible to Alice. Her earlier card must be Trash R2,
    # so choosing the later R1 violates priority and supplies no count evidence.
    after, discard = cases.selected_turn(state, authority, 1, num_players=2)
    assert discard.follows.tolist() == [False]
    assert discard.violations.tolist() == [True]
    assert discard.capacity_overflow.tolist() == [False]
    assert _bob_source_assignment_is_feasible(machine, after, discard.next_state, (21, 21))


@pytest.mark.jax
def test_copy_limit_allocation_failure_applies_only_public_lifecycle():
    """Keep an unrepresentable count inference atomic while advancing the real turn."""
    _, authority, state = _unclued_copy_priority_boundary()
    state = state.replace(relation_words=state.relation_words[:, :0])

    # Public facts still advance when the optional count deduction cannot fit.
    frozen = state.replace(capacity_overflow=jnp.asarray([True]))
    expected_after, expected = cases.selected_turn(frozen, authority, 1, num_players=2)
    after, failed = cases.selected_turn(state, authority, 1, num_players=2)
    assert failed.capacity_overflow.tolist() == [False]
    assert failed.follows.tolist() == [True]
    assert failed.violations.tolist() == [False]
    for actual, reference in zip(jax.tree.leaves(after), jax.tree.leaves(expected_after), strict=True):
        assert jnp.array_equal(actual, reference)
    assert jnp.array_equal(failed.next_state.relation_words, expected.next_state.relation_words)
    assert jnp.array_equal(failed.next_state.hand_card_ids, expected.next_state.hand_card_ids)

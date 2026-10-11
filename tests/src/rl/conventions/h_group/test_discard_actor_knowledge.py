# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Retain complete actor knowledge across different legitimate discard reasons."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_masks
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import promise_frames
from rl.conventions.h_group import route_store
from rl.conventions.h_group import trash_semantics
from tests.src.rl.conventions.h_group.discard_test_support import saved_two_boundary
from tests.src.rl.conventions.h_group import semantic_test_fixtures as cases
from tests.src.rl.conventions.h_group import test_discard_inference as discard_cases
from tests.src.rl.conventions.h_group.finesse_connection_test_support import complete_deck


_repair_actor_query = jax.jit(grouped_grounding.repair_query_frame)


def _mixed_discard_reason_boundary():
    """Give Alice a target supported by Trash and two independent duplicates.

    Returns:
        Production machine, complete physical authority, and original meanings.
    """
    # This is controlled production grammar, not a reconstructed clue history.
    # Public R1/R2/G1/B1 and every held card consume their physical deck copies.
    hands = {0: (5, 1, 7, 18, 24), 1: (0, 11, 21, 16, 22)}
    authority = cases.authority_boundary(2, hands, fireworks=(2, 0, 1, 0, 1))
    target = jnp.uint32((1 << 1) | (1 << 11) | (1 << 21))
    sources = jnp.uint32((1 << 11) | (1 << 21))
    knowledge = jax.nn.one_hot(jnp.asarray(tuple(hands.values())), 25)[None]
    knowledge = knowledge.at[0, 0, 1].set((target & hsm_types.IDENTITY_BITS) != 0)
    knowledge = knowledge.at[0, 1, 1:3].set((sources & hsm_types.IDENTITY_BITS) != 0)
    authority = authority.replace(
        card_knowledge=knowledge,
        ranks_revealed=authority.ranks_revealed.at[0, 0, 1, 1].set(1)
        .at[0, 1, 1:3, 1].set(1),
        info_tokens=jnp.zeros_like(authority.info_tokens).at[0, :5].set(1),
        num_cards_dealt=authority.num_cards_dealt + 4,
        remaining_deck_size=authority.remaining_deck_size - 4,
    )
    authority = complete_deck(authority, {**hands, 2: (0, 1, 10, 20)})
    machine = h_group.HSM(game_topology.Topology.standard(2))
    state = machine.initialize(authority).replace(early_game_active=jnp.asarray([False]))
    # Weak positives preserve GG and BB as genuine initial receiver hypotheses;
    # no strong useful-copy requirement already rules out matching suppliers.
    for slot in (1, 2):
        state = observer_state.insert_good_touch_facts(
            state, valid=jnp.asarray([True]), card_id=state.hand_card_ids[:, 1, slot],
            identity_mask=sources[None], variant_bits=jnp.asarray([3], jnp.uint32),
            requires_useful_copy=False,
        )
    return machine, authority, state


def _assert_mixed_actor_support(machine, authority, state):
    """Check that all three target identities participate in Alice's knowledge.

    Args:
        machine: Production machine supplying the two-player topology.
        authority: Original physical boundary before the selected discard.
        state: Original direct meanings and literal owner knowledge.
    """
    # Alice cannot use the future R2 reveal to discard the other possibilities.
    views, _ = cases.project_views(
        state, authority, jnp.asarray([[1]], jnp.int32), machine.topology,
        all_outer=True, variant_limit=2,
    )
    active = views.variant_active[0] & (views.outer_observer[0] == 0)
    assert bool(jnp.any(active))
    assert not bool(jnp.any(views.capacity_overflow))
    support = views.semantic_identity_masks[0, :, 0, 1]
    assert bool(jnp.all(~active | (support == ((1 << 1) | (1 << 11) | (1 << 21)))))
    assert int(views.chop_slots[0, 0, 0]) == 0


@pytest.mark.jax
def test_discard_retains_every_live_identity_in_mixed_actor_knowledge():
    """Require both suppliers when the discarded card may be Trash or Duplicated."""
    machine, authority, state = _mixed_discard_reason_boundary()
    _assert_mixed_actor_support(machine, authority, state)
    assignments = ((11, 11), (11, 21), (21, 11), (21, 21))
    for assignment in assignments:
        assert discard_cases._bob_source_assignment_is_feasible(
            machine, authority, state, assignment, slots=(1, 2)
        )

    # The non-Chop target is discardable for every actor-supported identity:
    # R2 is publicly Trash, while Bob supplies both possible live identities.
    after, discard = cases.selected_turn(state, authority, 1, num_players=2)
    assert discard.follows.tolist() == [True]
    assert discard.violations.tolist() == [False]
    assert discard.capacity_overflow.tolist() == [False]
    feasible = tuple(
        discard_cases._bob_source_assignment_is_feasible(
            machine, after, discard.next_state, assignment, slots=(1, 2)
        )
        for assignment in assignments
    )
    # GG leaves an actor B2 absence witness, and BB leaves a G2 witness. The
    # actual R2 reveal removes no G2/B2 copy and cannot explain this distinction.
    assert feasible == (False, True, True, False)
    evidence = discard_cases._bob_evidence(machine, after, discard.next_state)
    notes = evidence.card_note_masks[0, 1, jnp.asarray([1, 2])]
    assert not bool(jnp.any(notes[:, hsm_types.CardNoteKind.PROMPT]))
    for slot in (1, 2):
        assert discard_cases._bob_supported_identities(
            machine, after, discard.next_state, slot
        ) == (1 << 11) | (1 << 21)


def _insert_two_prompt_stages(state):
    """Give the modeled actor two original Prompt windows before a visible R3.

    Args:
        state: Three-player memory with its original stable hand references.

    Returns:
        Memory retaining R1 then R2 Prompt stages for the outer observer.
    """
    # Both original positions can supply each stage. Useful-copy constraints,
    # rather than eligibility shortcuts, must select the later connectors.
    record = {key: value[:, 0] for key, value in route_store.empty_routes(1, 1, 5).items()}
    cards = record["route_candidate_card_ids"]
    cards = cards.at[0, 0, :2].set(state.hand_card_ids[0, 1, :2])
    cards = cards.at[0, 1, :2].set(state.hand_card_ids[0, 1, 2:4])
    record.update(
        route_variant_bits=jnp.asarray([1], jnp.uint32),
        route_group_id=jnp.asarray([0], jnp.int8),
        route_focus_card_id=state.hand_card_ids[:, 2, 0],
        route_identity_mask=jnp.asarray([1 << 2], jnp.uint32),
        route_final_kind=jnp.asarray([int(hsm_types.RouteKind.PLAY)], jnp.int8),
        route_prerequisite_count=jnp.asarray([2], jnp.int8),
        route_prerequisite_identity_masks=record["route_prerequisite_identity_masks"]
        .at[0, :2].set(jnp.asarray([1 << 0, 1 << 1], jnp.uint32)),
        route_prerequisite_kinds=record["route_prerequisite_kinds"]
        .at[0, :2].set(int(hsm_types.RouteKind.PROMPT)),
        route_prerequisite_owners=record["route_prerequisite_owners"].at[0, :2].set(1),
        route_candidate_card_ids=cards,
        route_candidate_counts=record["route_candidate_counts"].at[0, :2].set(2),
        route_candidate_eligibility=jnp.asarray([3 | (3 << 5)], jnp.uint32),
    )
    return route_store.insert_route(state, valid=jnp.asarray([True]), record=record)


def _actor_prompt_omission_query():
    """Prepare ordinary and omitted queries from the same broad literal frame.

    Returns:
        Arguments for the existing scalar grouped-grounding production seam.
    """
    # This controlled record grammar has a complete physical deck; it does not
    # claim that this exact set of roles was obtained from a played clue history.
    hands = {0: (10, 11, 12, 15, 16), 1: (5, 0, 6, 1, 18), 2: (2, 3, 7, 8, 20)}
    authority = complete_deck(cases.authority_boundary(
        3, hands, fireworks=(0, 0, 0, 0, 0)
    ), hands)
    actor_masks = [(1 << 0) | (1 << 5), 1 << 0, (1 << 1) | (1 << 6), 1 << 1, 1 << 18]
    all_masks = [1 << identity for identity in hands[0]] + actor_masks
    knowledge = jax.nn.one_hot(jnp.asarray(tuple(hands.values())), 25)[None]
    knowledge = knowledge.at[0, 1].set(
        (jnp.asarray(actor_masks, jnp.uint32)[:, None] & hsm_types.IDENTITY_BITS) != 0
    )
    authority = authority.replace(card_knowledge=knowledge)
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = _insert_two_prompt_stages(machine.initialize(authority))
    state = grouped_grounding.select_query_bank(state, jnp.int32(0), jnp.int32(0))
    domains = jnp.asarray(all_masks, jnp.uint32)[None, None, None]
    physical = jnp.uint32(1) << jnp.asarray(tuple(hands.values()), jnp.uint32)[None]

    # Only the third, visible hand consumes copies outside this two-hand frame.
    capacities = hsm_types.IDENTITY_COPY_COUNTS.at[jnp.asarray(hands[2])].add(-1)
    frame = promise_frames.AssignmentFrames(
        domains, jnp.ones_like(domains, jnp.bool_), capacities[None, None, None],
        state.hand_card_ids[:, 0, None, None], state.hand_card_ids[:, 1, None, None],
        jnp.ones((1, 1, 1), jnp.bool_),
    )
    literal = copy_grounding.ground_domains(domains, frame.valid, frame.capacities)
    return state, frame, literal, physical, jnp.zeros((1,), jnp.uint32), jnp.int32(1)


@pytest.mark.jax
def test_actor_ordinary_support_does_not_imply_omitted_prompt_support():
    """Keep omitted support distinct when a later Prompt needs an earlier prefix."""
    inputs = _actor_prompt_omission_query()
    state, frame, literal, *_ = inputs
    assert not bool(state.capacity_overflow[0])
    assert bool(literal.feasible[0, 0, 0])
    assert literal.identity_masks.tolist() == frame.domains.tolist()
    target = state.hand_card_ids[0, 1, 1].astype(jnp.int32)

    # The normal sequence plays Y1 then R1, making Y2 safe before the R2
    # connector. Strong duplicate R1/R2 assignments cannot skip either prefix.
    ordinary = _repair_actor_query(*inputs, omitted_card_id=jnp.int32(-2))
    assert not bool(ordinary.overflow)
    assert bool(ordinary.grounding.feasible)
    assert ordinary.grounding.identity_masks[5:9].tolist() == [1 << 5, 1, 1 << 6, 2]

    # Omission removes the first stage's incidental Y1 progress. The later
    # Y2 prefix is now unsafe, so P is empty although ordinary S contains R1.
    # Empty absence alone therefore cannot establish that R1 is duplicated.
    omitted = _repair_actor_query(*inputs, omitted_card_id=target)
    assert not bool(omitted.overflow)
    assert not bool(omitted.grounding.feasible)
    assert omitted.grounding.identity_masks.tolist() == [0] * 10


def _add_timed_positive(state, owner, slot):
    """Give one unchanged original card shared weak R1/Y1 evidence.

    Args:
        state: Three-player memory with one interpretation per seat.
        owner: Seat holding the original card.
        slot: That card's unchanged hand position.

    Returns:
        State after the ordinary positive-fact insertion operation.
    """
    # Both evidence orders end with identical direct facts and literal masks.
    assert state.variant_outer[0, :3].tolist() == [0, 1, 2]
    return observer_state.insert_good_touch_facts(
        state, valid=jnp.asarray([True]), card_id=state.hand_card_ids[:, owner, slot],
        identity_mask=jnp.asarray([(1 << 0) | (1 << 5)], jnp.uint32),
        variant_bits=jnp.asarray([7], jnp.uint32), requires_useful_copy=False,
    )


def _timed_positive_boundary():
    """Prepare Cathy to discard R1 before or after Bob's positive evidence.

    Returns:
        Complete physical authority and memory before the selected discard.
    """
    # Alice's actual R1 justifies both histories. Bob's actual Y1 does not yet
    # reveal whether his positive evidence could have justified another history.
    hands = {0: (0, 5, 12, 17, 22), 1: (5, 2, 13, 18, 23), 2: (15, 0, 7, 11, 21)}
    authority = complete_deck(cases.authority_boundary(
        3, hands, fireworks=(0, 0, 0, 0, 0)
    ), hands)
    knowledge = jax.nn.one_hot(jnp.asarray(tuple(hands.values())), 25)[None]
    pair = (jnp.uint32((1 << 0) | (1 << 5)) & hsm_types.IDENTITY_BITS) != 0
    knowledge = knowledge.at[0, 0, :2].set(pair).at[0, 1, 0].set(pair)
    ranks = authority.ranks_revealed.at[0, 0, :2, 0].set(1)
    ranks = ranks.at[0, 1, 0, 0].set(1).at[0, 2, 1, 0].set(1)
    authority = authority.replace(
        card_knowledge=knowledge, ranks_revealed=ranks,
        colors_revealed=authority.colors_revealed.at[0, 2, 1, 0].set(1),
        cur_player_idx=jnp.zeros_like(authority.cur_player_idx).at[0, 2].set(1),
        info_tokens=jnp.zeros_like(authority.info_tokens).at[0, :5].set(1),
    )

    # Draw G1, keeping the third R1 undrawn. Bob must still be able to imagine
    # R1 while seeing Alice's actual R1 and the public discarded R1.
    dealt = int(authority.num_cards_dealt[0])
    green = int(jnp.argmax((jnp.arange(50) >= dealt) & (authority.deck[0, :, 2, 0] != 0)))
    deck = authority.deck.at[0, dealt].set(authority.deck[0, green])
    authority = authority.replace(deck=deck.at[0, green].set(authority.deck[0, dealt]))
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority).replace(early_game_active=jnp.asarray([False]))
    for slot in (0, 1):
        state = _add_timed_positive(state, 0, slot)
    return authority, state


def _timed_actor_query(state, authority, owner):
    """Ask whether Bob's R1 hypothesis permits the specified modeled hand.

    Args:
        state: Memory after Cathy's real discard and both positive insertions.
        authority: Matching physical boundary including the real draw.
        owner: Bob for his SELF check, or Alice for her two-Y1 counterexample.

    Returns:
        Complete production query support for Bob's original observer bank.
    """
    # Physical truth is charged only outside the two valid hidden halves. SELF
    # therefore keeps Alice's actual cards visible, unlike the actor query.
    physical = identity_masks.pack_membership(authority.player_hands.reshape(1, 3, 5, 25) != 0)
    masks = identity_masks.pack_membership(authority.card_knowledge != 0)[0]
    masks = masks.at[1, 0].set(1 << 0).at[0, :2].set(1 << 5)
    domains = jnp.concatenate((masks[1], masks[owner]))[None, None, None]
    cards = state.hand_card_ids
    valid = jnp.concatenate((cards[0, 1] >= 0, (cards[0, owner] >= 0) & (owner != 1)))
    outside = (jnp.arange(3) != 1) & (jnp.arange(3) != owner)
    visible = jnp.sum(outside[:, None, None] & (physical[0, ..., None] == hsm_types.IDENTITY_BITS), (0, 1))
    fireworks = jnp.sum(authority.fireworks, axis=-1).astype(jnp.int8)
    discards = jnp.sum(authority.discard_pile, axis=1).reshape(1, 25).astype(jnp.int8)
    capacities = copy_grounding.public_copy_capacities(fireworks, discards)[0] - visible
    frame = promise_frames.AssignmentFrames(
        domains, valid[None, None, None], capacities[None, None, None],
        cards[:, 1, None, None], cards[:, owner, None, None],
        jnp.asarray([[[owner != 1]]]),
    )
    literal = copy_grounding.ground_domains(domains, frame.valid, frame.capacities)
    assert bool(literal.feasible[0, 0, 0])
    bank = grouped_grounding.select_query_bank(state, jnp.int32(0), jnp.int32(1))
    return _repair_actor_query(
        bank, frame, literal, physical,
        trash_semantics.unreachable_identity_mask(fireworks, discards), jnp.int32(owner),
    )


@pytest.mark.jax
@pytest.mark.parametrize("positive_before", [True, False])
def test_actor_query_preserves_positive_evidence_timing(positive_before):
    """Use suppliers known at the trusted event when modeling another actor.

    Args:
        positive_before: Whether Bob's positive existed before Cathy's discard.
    """
    # Control evidence timing through ordinary records, then advance the real
    # discard. This is production grammar, not a reconstructed native clue game.
    authority, state = _timed_positive_boundary()
    if positive_before:
        state = _add_timed_positive(state, 1, 0)
    after, update = cases.selected_turn(state, authority, 1, num_players=3)
    assert update.follows.tolist() == [True]
    assert update.violations.tolist() == [False]
    assert update.capacity_overflow.tolist() == [False]
    state = update.next_state
    if not positive_before:
        state = _add_timed_positive(state, 1, 0)

    # Bob's hypothesis must survive his own visible-copy check. Holding that
    # hypothesis fixed, Alice could have two Y1 only when Bob was an original
    # supplier; a later positive cannot justify Cathy's earlier discard.
    own = _timed_actor_query(state, after, 1)
    modeled = _timed_actor_query(state, after, 0)
    assert not bool(own.overflow | modeled.overflow)
    assert bool(own.grounding.feasible)
    assert bool(modeled.grounding.feasible) is positive_before


def _saved_card_actor_query(state, authority):
    """Model Bob's uncertain hand from original discarder Alice's query bank.

    Args:
        state: Two-player memory before or after Alice's trusted discard.
        authority: Matching physical boundary with raw public literal domains.

    Returns:
        Complete actor-query support through the shared production interface.
    """
    # Both hands are hidden in this joint query. Neither Bob's actual R2 nor
    # Alice's new draw can substitute for the evidence Bob learned publicly.
    domains = identity_masks.pack_membership(authority.card_knowledge != 0)
    domains = domains.reshape(1, 1, 1, -1)
    physical = identity_masks.pack_membership(
        authority.player_hands.reshape(1, 2, 5, 25) != 0
    )
    fireworks = jnp.sum(authority.fireworks, axis=-1).astype(jnp.int8)
    discards = jnp.sum(authority.discard_pile, axis=1).reshape(1, 25).astype(jnp.int8)
    capacities = copy_grounding.public_copy_capacities(fireworks, discards)
    cards = state.hand_card_ids
    frame = promise_frames.AssignmentFrames(
        domains, (cards >= 0).reshape(domains.shape), capacities[:, None, None],
        cards[:, 0, None, None], cards[:, 1, None, None],
        jnp.ones((1, 1, 1), jnp.bool_),
    )
    literal = copy_grounding.ground_domains(domains, frame.valid, frame.capacities)
    assert bool(literal.feasible[0, 0, 0])
    bank = grouped_grounding.select_query_bank(state, jnp.int32(0), jnp.int32(0))
    return _repair_actor_query(
        bank, frame, literal, physical,
        trash_semantics.unreachable_identity_mask(fireworks, discards), jnp.int32(1),
    )


@pytest.mark.jax
def test_original_discarder_models_the_receivers_learned_identity():
    """Retain Bob's public deduction when Alice subsequently models his hand."""
    machine, authority, state = saved_two_boundary()
    before = _saved_card_actor_query(state, authority)
    assert not bool(before.overflow)
    assert bool(before.grounding.feasible)
    assert int(before.grounding.identity_masks[6]) == (1 << 1) | (1 << 11)

    # Alice's public singleton non-Chop discard teaches Bob that his original
    # saved card is R2. The same deduction belongs in Alice's model of Bob,
    # even though Alice gained no new information about her own cards.
    after, update = cases.selected_turn(state, authority, 1, num_players=2)
    assert update.follows.tolist() == [True]
    assert update.violations.tolist() == [False]
    assert update.capacity_overflow.tolist() == [False]
    own = discard_cases._bob_evidence(machine, after, update.next_state)
    assert int(own.note_identities[0, 1, 1]) == 1 << 1
    modeled = _saved_card_actor_query(update.next_state, after)
    assert not bool(modeled.overflow)
    assert bool(modeled.grounding.feasible)
    assert int(modeled.grounding.identity_masks[6]) == 1 << 1

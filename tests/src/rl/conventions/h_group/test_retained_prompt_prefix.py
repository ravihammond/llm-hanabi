# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Retain learned prefix restrictions when a Prompt's useful role expires."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group.grouped_query_cache import QueryDemand
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_relationships
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import promise_frames
from rl.conventions.h_group import route_constraints
from tests.src.rl.conventions.h_group import finesse_connection_test_support
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.conventions.h_group import test_retained_route_identity
from tests.src.rl.conventions.h_group import test_prompt_identity


@pytest.mark.jax
@pytest.mark.parametrize("original_supplier", [False, True])
def test_expired_prompt_keeps_previously_established_safe_prefix_identity(original_supplier):
    """Keep B2 excluded after either original or independent R2 is revealed.

    Args:
        original_supplier: Whether Alice reveals her original later candidate.
    """
    # On R1/G1/B0, the first rank-two candidate could literally be R2, G2,
    # or B2. A later candidate could be R2 or G2. The original R3 clue permits
    # either R2 first or safe G2 followed by R2; it cannot permit B2 first.
    machine, authority, state = (
        test_retained_route_identity._conditional_supplier_boundary()
    )
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, 0, 21].set(1)
    )
    state = state.replace(
        variant_guard_masks=state.variant_guard_masks.at[0, 0, 0].set(
            (1 << 1) | (1 << 11) | (1 << 21)
        )
    )
    if original_supplier:
        authority = authority.replace(cur_player_idx=jnp.asarray([[True, False]]))
    before, _ = semantic_test_fixtures.project_views(
        state, authority, jnp.asarray([[5]]), machine.topology,
        all_outer=True, variant_limit=2,
    )
    assert bool(before.variant_active[0, 0])
    assert int(before.semantic_identity_masks[0, 0, 0, 0]) == (1 << 1) | (1 << 11)

    # Bob plays a different R2. Retiring the Prompt must preserve the identity
    # restriction it already established on Alice's untouched first candidate.
    after, update = semantic_test_fixtures.selected_turn(
        state, authority, 6 if original_supplier else 5, num_players=2
    )
    assert update.capacity_overflow.tolist() == [False]
    views, _ = semantic_test_fixtures.project_views(
        update.next_state, after, jnp.asarray([[0]]), machine.topology,
        all_outer=True, variant_limit=2,
    )
    assert not bool(jnp.any(views.capacity_overflow))
    assert bool(views.variant_active[0, 0])
    # Revealing the original R2 alongside Bob's visible R2 exhausts both copies.
    expected = (1 << 11) if original_supplier else (1 << 1) | (1 << 11)
    assert int(views.semantic_identity_masks[0, 0, 0, 0]) == expected


def _two_stage_boundary():
    """Accept an existing two-stage Prompt scenario with an independent R2.

    Returns:
        Machine, post-clue authority, and the accepted convention state.
    """
    # The existing scenario obtains both Prompt stages from a real R4 clue.
    machine, authority, state = test_prompt_identity._multistage_prompt_boundary(1, False)
    hands = {0: (5, 10, 15, 20, 1), 1: (2, 22, 1, 21, 8),
             2: (6, 12, 16, 23, 3)}
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 0, 4].set(semantic_test_fixtures.card(1))
    )
    authority = finesse_connection_test_support.complete_deck(authority, hands)
    after, update = semantic_test_fixtures.selected_turn(state, authority, 15, num_players=3)
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]
    return machine, after, update.next_state


def _bob_support(machine, state, authority):
    """Read exact supplier support across Bob's active original interpretations.

    Args:
        machine: Standard three-player HSM.
        state: Current observer and Route records.
        authority: Matching public authority boundary.

    Returns:
        Union of supported identities at Bob's original rank-three prefix card.
    """
    # Select Bob by observer identity rather than assuming a compacted row index.
    views, _ = semantic_test_fixtures.project_views(
        state, authority, jnp.asarray([[8]]), machine.topology,
        all_outer=True, variant_limit=8,
    )
    assert not bool(jnp.any(views.capacity_overflow))
    bob = (state.variant_outer[0, :8] == 1) & views.variant_active[0]
    assert bool(jnp.any(bob))
    return int(jnp.bitwise_or.reduce(jnp.where(
        bob, views.semantic_identity_masks[0, :, 1, 1], jnp.uint32(0)
    )))


@pytest.mark.jax
def test_retained_prefix_keeps_cross_stage_and_independent_group_conditions():
    """Keep an accepted first prefix paired with the later stage after expiry."""
    machine, authority, state = _two_stage_boundary()
    assert _bob_support(machine, state, authority) & (1 << 22)
    # Alice plays her separate R2 before Bob responds to the accepted R4 clue.
    authority = authority.replace(cur_player_idx=jnp.asarray([[True, False, False]]))
    after, update = semantic_test_fixtures.selected_turn(state, authority, 9, num_players=3)
    assert update.capacity_overflow.tolist() == [False]
    state = update.next_state
    # An independent accepted group identifies Bob's original earlier prefix
    # as B2. A later non-red prefix can now be B3, never the unrelated G3.
    row = int(jnp.argmax(state.route_variant_bits[0] == 0))
    memberships = jnp.bitwise_or.reduce(jnp.where(
        state.variant_outer[0] >= 0,
        jnp.uint32(1) << jnp.arange(state.variant_outer.shape[-1], dtype=jnp.uint32), 0,
    ))
    state = state.replace(
        route_variant_bits=state.route_variant_bits.at[0, row].set(memberships),
        route_group_id=state.route_group_id.at[0, row].set(63),
        route_focus_card_id=state.route_focus_card_id.at[0, row].set(state.hand_card_ids[0, 1, 3]),
        route_identity_mask=state.route_identity_mask.at[0, row].set(1 << 21),
        route_final_kind=state.route_final_kind.at[0, row].set(int(hsm_types.RouteKind.PLAY)),
    )
    assert _bob_support(machine, state, after) == (1 << 2) | (1 << 22)


def _terminal_prefix_records(state, unavailable):
    """Retain two independent historical terminal windows on distinct hands.

    Args:
        state: Three-player memory with five stable cards in each hand.
        unavailable: Historical mask containing the five completed rank ones.

    Returns:
        One observer's bank with two original identity-only Prompt relations.
    """
    # Each connector is fixed at the last position. The original four preceding
    # cards may bijectively supply the other four colours in any order.
    identities = jnp.asarray([1 << 2, 1 << 7], jnp.uint32)
    required = jnp.asarray([1 << 1, 1 << 6], jnp.uint32)
    retired = hsm_types.ROUTE_IDENTITY_ONLY_FLAG
    state = candidate_storage.update(state,
        route_variant_bits=state.route_variant_bits.at[0, :2].set(1),
        route_group_id=state.route_group_id.at[0, :2].set(jnp.asarray([0, 1], jnp.int8)),
        route_focus_card_id=state.route_focus_card_id.at[0, :2].set(
            state.hand_card_ids[0, 2, :2]
        ),
        route_identity_mask=state.route_identity_mask.at[0, :2].set(identities),
        route_final_kind=state.route_final_kind.at[0, :2].set(
            int(hsm_types.RouteKind.PLAY) | retired
        ),
        route_prerequisite_count=state.route_prerequisite_count.at[0, :2].set(1),
        route_cursor=state.route_cursor.at[0, :2].set(1),
        route_prerequisite_identity_masks=(
            state.route_prerequisite_identity_masks.at[0, :2, 0].set(required)
        ),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, :2, 0].set(
            int(hsm_types.RouteKind.PROMPT) | retired
        ),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, :2, 0].set(
            jnp.asarray([0, 1], jnp.int8)
        ),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, :2, 0].set(
            state.hand_card_ids[0, :2]
        ),
        route_candidate_counts=state.route_candidate_counts.at[0, :2, 0].set(5),
        route_candidate_eligibility=state.route_candidate_eligibility.at[0, :2].set(16),
        route_constraint_unavailable=state.route_constraint_unavailable.at[0, :2].set(
            unavailable | route_constraints.FROZEN | jnp.uint32(1 << 25)
        ),
        route_constraint_starts=state.route_constraint_starts.at[0, :2].set(1 << 12),
    )
    return grouped_grounding.select_query_bank(state, jnp.int32(0), jnp.int32(0))


def _two_terminal_prefix_query():
    """Build a physical joint frame with 576 compatible historical bijections.

    Returns:
        Arguments for the existing complete retained-relationship query.
    """
    # This synthetic retained-state relation is supported by the record grammar;
    # no claim is made that a played game reaches this exact combination of roles.
    hands = {0: (6, 11, 16, 21, 1), 1: (1, 11, 16, 21, 6),
             2: (2, 7, 12, 17, 22)}
    authority = semantic_test_fixtures.authority_boundary(
        3, hands, fireworks=(1, 1, 1, 1, 1)
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    unavailable = jnp.uint32(sum(1 << identity for identity in (0, 5, 10, 15, 20)))
    state = _terminal_prefix_records(machine.initialize(authority), unavailable)
    rank_twos = sum(1 << identity for identity in (1, 6, 11, 16, 21))
    domains = jnp.asarray(
        [rank_twos ^ (1 << 1)] * 4 + [1 << 1]
        + [rank_twos ^ (1 << 6)] * 4 + [1 << 6], jnp.uint32,
    )[None, None, None]

    # Two copies of each rank two fill these hands. Visible rank threes and
    # publicly played rank ones are charged independently in physical capacity.
    physical = jnp.uint32(1) << jnp.asarray(tuple(hands.values()), jnp.uint32)[None]
    capacities = hsm_types.IDENTITY_COPY_COUNTS.at[jnp.asarray([0, 5, 10, 15, 20])].add(-1)
    capacities = capacities.at[jnp.asarray(hands[2])].add(-1)[None, None, None]
    frame = promise_frames.AssignmentFrames(
        domains, jnp.ones_like(domains, jnp.bool_), capacities,
        state.hand_card_ids[:, 0, None, None], state.hand_card_ids[:, 1, None, None],
        jnp.ones((1, 1, 1), jnp.bool_),
    )
    literal = copy_grounding.ground_domains(frame.domains, frame.valid, frame.capacities)
    return state, frame, literal, physical, unavailable[None], jnp.int32(1)


@pytest.mark.jax
def test_terminal_historical_prefixes_preserve_joint_support_without_overflow():
    """Retain two complete prefix bijections without counting their permutations."""
    inputs = _two_terminal_prefix_query()
    result = grouped_grounding.repair_query_frame(*inputs)

    # Each hand admits 24 bijections and their joint relation admits all 576.
    # Its exact compact support must not fail the old 256-combination budget.
    assert not bool(result.overflow)
    assert bool(result.grounding.feasible)
    assert result.grounding.identity_masks.tolist() == inputs[1].domains[0, 0, 0].tolist()


def _earlier_prefix_with_finesse_query():
    """Extend both historical prefixes with one fixed visible Finesse supplier.

    Returns:
        Complete query arguments retaining 576 compatible prefix assignments.
    """
    # R2 then R3 supports R4; Y2 then Y3 supports Y4. The later designated
    # suppliers have no incidental prefix whose playability depends on stage zero.
    state, frame, _, physical, unavailable, owner = _two_terminal_prefix_query()
    retired = hsm_types.ROUTE_IDENTITY_ONLY_FLAG
    visible_ids = jnp.asarray([3, 8, 2, 7, 12], jnp.int32)
    physical = physical.at[0, 2].set(jnp.uint32(1) << visible_ids.astype(jnp.uint32))
    candidates = jnp.full_like(state.route_candidate_card_ids[0, :2, 1], -1)
    candidates = candidates.at[:, 0].set(state.hand_card_ids[0, 2, 2:4])
    state = candidate_storage.update(state,
        route_identity_mask=state.route_identity_mask.at[0, :2].set(
            jnp.asarray([1 << 3, 1 << 8], jnp.uint32)
        ),
        route_prerequisite_count=state.route_prerequisite_count.at[0, :2].set(2),
        route_cursor=state.route_cursor.at[0, :2].set(2),
        route_prerequisite_identity_masks=(
            state.route_prerequisite_identity_masks.at[0, :2, 1].set(
                jnp.asarray([1 << 2, 1 << 7], jnp.uint32)
            )
        ),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, :2, 1].set(
            int(hsm_types.RouteKind.FINESSE) | retired
        ),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, :2, 1].set(2),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, :2, 1].set(candidates),
        route_candidate_counts=state.route_candidate_counts.at[0, :2, 1].set(1),
        route_candidate_eligibility=state.route_candidate_eligibility.at[0, :2].set(16 | 32),
        route_constraint_starts=state.route_constraint_starts.at[0, :2].set(
            (1 << 12) | (1 << 13)
        ),
    )
    # Keep the same hidden two-copy rank-two frame while charging the changed
    # visible hand. Only stage zero retains the original Prompt-role bit.
    previous_visible = jnp.asarray([2, 7, 12, 17, 22], jnp.int32)
    capacities = frame.capacities.at[..., previous_visible].add(1)
    frame = frame._replace(capacities=capacities.at[..., visible_ids].add(-1))
    literal = copy_grounding.ground_domains(frame.domains, frame.valid, frame.capacities)
    return state, frame, literal, physical, unavailable, owner


@pytest.mark.jax
def test_earlier_historical_prefixes_before_finesses_preserve_support_without_overflow():
    """Retain earlier bijections when later connectors consume no prefix outcomes."""
    inputs = _earlier_prefix_with_finesse_query()
    assert bool(inputs[2].feasible[0, 0, 0])
    result = grouped_grounding.repair_query_frame(*inputs)

    # Two independent 24-way prefixes remain exact joint constraints. Fixed
    # later Finesse cards cannot justify applying a 256-assignment traversal cap.
    assert not bool(result.overflow)
    assert bool(result.grounding.feasible)
    assert result.grounding.identity_masks.tolist() == inputs[1].domains[0, 0, 0].tolist()


def _live_pair_windows(state):
    """Describe four independent live pairs and their fixed later suppliers.

    Args:
        state: Three-player bank whose first two hands form the hidden frame.

    Returns:
        Candidate IDs, counts, required masks, kinds, and owners for four Routes.
    """
    # Each hand contributes disjoint pairs sharing its final connector. Later
    # visible Finesses do not inspect which incidental colours were played.
    seats = jnp.asarray([0, 0, 1, 1])
    slots = jnp.asarray([[0, 1, 4], [2, 3, 4], [0, 1, 4], [2, 3, 4]])
    cards = jnp.full_like(state.route_candidate_card_ids[0, :4], -1)
    cards = cards.at[:, 0, :3].set(state.hand_card_ids[0, seats[:, None], slots])
    cards = cards.at[:, 1, 0].set(state.hand_card_ids[0, 2, jnp.asarray([2, 2, 3, 3])])
    counts = jnp.zeros_like(state.route_candidate_counts[0, :4]).at[:, 0].set(3).at[:, 1].set(1)
    required = jnp.zeros_like(state.route_prerequisite_identity_masks[0, :4])
    required = required.at[:, 0].set(jnp.asarray([1 << 1, 1 << 1, 1 << 6, 1 << 6], required.dtype))
    required = required.at[:, 1].set(jnp.asarray([1 << 2, 1 << 2, 1 << 7, 1 << 7], required.dtype))
    kinds = jnp.zeros_like(state.route_prerequisite_kinds[0, :4])
    kinds = kinds.at[:, 0].set(int(hsm_types.RouteKind.PROMPT))
    kinds = kinds.at[:, 1].set(int(hsm_types.RouteKind.FINESSE))
    owners = jnp.full_like(state.route_prerequisite_owners[0, :4], -1)
    owners = owners.at[:, 0].set(seats.astype(owners.dtype)).at[:, 1].set(2)
    return cards, counts, required, kinds, owners


def _four_live_pair_query():
    """Build four live prefixes with 1,296 old outcome combinations.

    Returns:
        Production query arguments with physically feasible two-copy rank twos.
    """
    # This is a controlled record-grammar boundary, not a claimed replay history.
    # Clear every historical field when replacing the helper's original Routes.
    state, frame, literal, physical, unavailable, owner = _earlier_prefix_with_finesse_query()
    cards, counts, required, kinds, owners = _live_pair_windows(state)
    focuses = state.hand_card_ids[0, 2, jnp.asarray([0, 0, 1, 1])]
    meanings = jnp.asarray([1 << 3, 1 << 3, 1 << 8, 1 << 8], jnp.uint32)
    state = candidate_storage.update(state,
        route_variant_bits=state.route_variant_bits.at[0, :4].set(1),
        route_group_id=state.route_group_id.at[0, :4].set(jnp.arange(4, dtype=state.route_group_id.dtype)),
        route_focus_card_id=state.route_focus_card_id.at[0, :4].set(focuses),
        route_identity_mask=state.route_identity_mask.at[0, :4].set(meanings),
        route_final_kind=state.route_final_kind.at[0, :4].set(int(hsm_types.RouteKind.PLAY)),
        route_prerequisite_count=state.route_prerequisite_count.at[0, :4].set(2),
        route_cursor=state.route_cursor.at[0, :4].set(0),
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks.at[0, :4].set(required),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, :4].set(kinds),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, :4].set(owners),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, :4].set(cards),
        route_candidate_counts=state.route_candidate_counts.at[0, :4].set(counts),
        route_candidate_indices=state.route_candidate_indices.at[0, :4].set(0),
        route_candidate_eligibility=state.route_candidate_eligibility.at[0, :4].set(4 | 32),
        route_constraint_unavailable=state.route_constraint_unavailable.at[0, :4].set(0),
        route_constraint_starts=state.route_constraint_starts.at[0, :4].set(0),
    )
    rank_twos = sum(1 << identity for identity in (1, 6, 11, 16, 21))
    domains = [rank_twos] * 4 + [1 << 1] + [rank_twos] * 4 + [1 << 6]
    return _query_with_domains((state, frame, literal, physical, unavailable, owner), domains)


@pytest.mark.jax
@pytest.mark.parametrize("project_observer_finesses", [False, True])
def test_independent_live_prefixes_before_finesses_preserve_support_without_overflow(
    project_observer_finesses,
):
    """Keep independent live-prefix unions without traversing their colour sets.

    Args:
        project_observer_finesses: Request observations for a non-self owner.
    """
    inputs = _four_live_pair_query()
    assert bool(inputs[2].feasible[0, 0, 0])
    assert int(inputs[-1]) != int(inputs[0].variant_outer[0, 0])
    result = grouped_grounding.repair_query_frame(
        *inputs, demand=(QueryDemand.REPORT if project_observer_finesses else QueryDemand.OWNER_NOTES),
    )

    # Each disjoint pair has six two-colour outcomes. Their 1,296 combinations
    # exceed the old budget even though every marginal has a complete witness.
    rank_twos = sum(1 << identity for identity in (1, 6, 11, 16, 21))
    expected = [rank_twos ^ (1 << 1)] * 4 + [1 << 1]
    expected += [rank_twos ^ (1 << 6)] * 4 + [1 << 6]
    assert not bool(result.overflow)
    assert bool(result.grounding.feasible)
    assert result.grounding.identity_masks.tolist() == expected
    assert result.focus_masks[:4].tolist() == [1 << 3, 1 << 3, 1 << 8, 1 << 8]
    assert result.candidate_bits[:4, :2].tolist() == [[4, 1]] * 4
    if project_observer_finesses:
        # A non-self query contributes no observer certificate in any outcome.
        assert not bool(jnp.any(result.observation_masks))


@pytest.mark.jax
def test_nonfocus_omission_preserves_live_prefix_support_without_overflow():
    """Omit a visible positive card without enumerating unrelated prefix outcomes."""
    # The omitted G3 is outside every conditional focus and supplier window.
    # Give it a real positive record so omission also removes a useful charge.
    state, *inputs = _four_live_pair_query()
    target = state.hand_card_ids[0, 2, 4]
    state = observer_state.insert_good_touch_facts(
        state, valid=jnp.asarray([True]), card_id=target[None],
        identity_mask=jnp.asarray([1 << 12], jnp.uint32),
        variant_bits=jnp.asarray([1], jnp.uint32),
    )
    assert not bool(state.capacity_overflow[0])
    result = grouped_grounding.repair_query_frame(
        state, *inputs, omitted_card_id=target, target_positions=jnp.arange(2 * state.hand_card_ids.shape[-1]),
    )

    # Four disjoint pairs still have 1,296 colour combinations. Every listed
    # identity has a complete two-copy assignment; fixed R2/Y2 suppliers alone
    # prevent other hidden cards from supplying useful copies of those ranks.
    rank_twos = sum(1 << identity for identity in (1, 6, 11, 16, 21))
    expected = [rank_twos ^ (1 << 1)] * 4 + [1 << 1]
    expected += [rank_twos ^ (1 << 6)] * 4 + [1 << 6]
    useful = rank_twos ^ (1 << 1) ^ (1 << 6)
    assert not bool(result.overflow)
    assert bool(result.grounding.feasible)
    assert result.grounding.identity_masks.tolist() == expected
    assert result.useful_masks.tolist() == [useful] * 4 + [1 << 1] + [useful] * 4 + [1 << 6]
    assert result.focus_masks[:4].tolist() == [1 << 3, 1 << 3, 1 << 8, 1 << 8]
    assert result.candidate_bits[:4, :2].tolist() == [[4, 1]] * 4


@pytest.mark.jax
def test_omitted_prompt_supplier_releases_only_its_useful_copy_obligation():
    """Preserve complete support when omitting one of two Prompt suppliers."""
    # Keep one pair per hidden hand. Removing R2's obligation leaves six old
    # Y2 prefix outcomes, so the existing complete traversal is a valid control.
    state, *inputs = _four_live_pair_query()
    memberships = jnp.zeros_like(state.route_variant_bits).at[0, jnp.asarray([0, 2])].set(1)
    state = state.replace(route_variant_bits=memberships)
    result = grouped_grounding.repair_query_frame(
        state, *inputs, omitted_card_id=state.hand_card_ids[0, 0, 4],
        target_positions=jnp.arange(2 * state.hand_card_ids.shape[-1]),
    )

    # The R2 card stays literally known but no longer excludes useful R2
    # elsewhere. The surviving Y2 supplier still reserves its own useful copy.
    rank_twos = sum(1 << identity for identity in (1, 6, 11, 16, 21))
    no_yellow = rank_twos ^ (1 << 6)
    expected = [rank_twos] * 4 + [1 << 1]
    expected += [no_yellow] * 2 + [rank_twos] * 2 + [1 << 6]
    assert not bool(result.overflow)
    assert bool(result.grounding.feasible)
    assert result.grounding.identity_masks.tolist() == expected
    assert result.useful_masks.tolist() == [no_yellow] * 4 + [1 << 1] + [no_yellow] * 4 + [1 << 6]
    assert result.focus_masks[:4].tolist() == [1 << 3, 0, 1 << 8, 0]
    assert result.candidate_bits[:4, :2].tolist() == [[4, 1], [0, 0], [4, 1], [0, 0]]


@pytest.mark.jax
@pytest.mark.parametrize("projection", ["omitted-focus", "hidden-deferred", "observer"])
def test_live_prefix_existence_ignores_unused_support_projections(projection):
    """Find an exact witness without enumerating unused projection outcomes.

    Args:
        projection: Support projection arguments unused by Boolean-only queries.
    """
    # Only the first pair gains alternative connectors, preserving a physical
    # witness while making the old traversal count all 2,376 prefix outcomes.
    state, *inputs = _four_live_pair_query()
    state = state.replace(
        route_candidate_eligibility=state.route_candidate_eligibility.at[0, 0].set(7 | 32)
    )
    options = {"demand": QueryDemand.EXISTS}
    if projection == "omitted-focus":
        options["omitted_card_id"] = state.hand_card_ids[0, 2, 0]
    elif projection == "hidden-deferred":
        options["deferred_play"] = (jnp.int32(0), state.hand_card_ids[0, 0, 4])
    # Existence has no report projection option: its finite demand cannot request
    # unused observer certificates, even when the same frame is used for reports.
    feasible, overflow = grouped_grounding.repair_query_frame(state, *inputs, **options)

    # One valid pair of hidden hands is (G2,W2,Y2,B2,R2)/(R2,G2,W2,B2,Y2).
    # Boolean existence needs neither focus-gated marginals nor any certificate.
    assert not bool(overflow)
    assert bool(feasible)


@pytest.mark.jax
@pytest.mark.parametrize("later_finesse", [True, False])
def test_live_prefix_before_finesse_keeps_its_original_colour_count_guard(later_finesse):
    """Keep the colour-count guard only for the original paired live branch.

    Args:
        later_finesse: Whether a fixed later stage makes the prefix paired.
    """
    inputs = _four_live_pair_query()
    state = inputs[0].replace(route_variant_bits=inputs[0].route_variant_bits.at[0, 1:].set(0))
    if not later_finesse:
        state = state.replace(route_prerequisite_count=state.route_prerequisite_count.at[0, 0].set(1))
    domains = inputs[1].domains[0, 0, 0].at[:2].set(jnp.uint32((1 << 1) | (1 << 11)))
    inputs = _query_with_domains((state, *inputs[1:]), domains)
    result = grouped_grounding.repair_query_frame(*inputs)

    # Two physical G2 copies fit, but the original intermediate live prefix
    # requires a two-colour outcome. Dropping that scalar guard changes its meaning.
    assert not bool(result.overflow)
    assert bool(result.grounding.feasible) == (not later_finesse)


@pytest.mark.jax
def test_live_prefix_union_preserves_weak_duplicate_assignments():
    """Keep existing weak live-prefix equality when enough colours are available."""
    inputs = _four_live_pair_query()
    state = inputs[0].replace(route_variant_bits=inputs[0].route_variant_bits.at[0, 1:].set(0))
    sources = jnp.zeros_like(state.hand_card_ids, jnp.bool_).at[0, 0, :2].set(True)
    state = identity_relationships.insert_equality(
        state, jnp.asarray([49]), jnp.asarray([2]), sources,
        jnp.asarray([[True, False, False]]),
    )
    result = grouped_grounding.repair_query_frame(state, *inputs[1:])

    # The old live union permits two G2s within a two-colour outcome even when
    # its second colour is unused. Historical all-different would erase it.
    assert not bool(state.capacity_overflow[0])
    assert not bool(result.overflow)
    assert bool(result.grounding.feasible)
    assert int(result.grounding.identity_masks[0]) & (1 << 11)
    assert int(result.grounding.identity_masks[1]) & (1 << 11)


def _overlapping_live_prefix_query():
    """Give two live prefixes an equality-constrained three-copy intersection.

    Returns:
        Production query arguments for separately feasible, jointly unsafe Routes.
    """
    # Rank-one copies allow three equal attempted cards. The first pair selects
    # two colours, leaving too few colours for the later group's three attempts.
    state, frame, literal, physical, _, owner = _four_live_pair_query()
    cards = state.hand_card_ids[0, 0]
    windows = jnp.full_like(state.route_candidate_card_ids[0, :2], -1)
    windows = windows.at[0, 0, :3].set(cards[jnp.asarray([0, 1, 4])])
    windows = windows.at[1, 0, :4].set(cards[jnp.asarray([0, 1, 2, 4])])
    windows = windows.at[:, 1, 0].set(state.hand_card_ids[0, 2, 2])
    required = jnp.zeros_like(state.route_prerequisite_identity_masks[0, :2])
    required = required.at[:, 0].set(1).at[:, 1].set(1 << 1)
    state = candidate_storage.update(state,
        route_variant_bits=state.route_variant_bits.at[0, 2:].set(0),
        route_identity_mask=state.route_identity_mask.at[0, :2].set(1 << 2),
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks.at[0, :2].set(required),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, :2].set(windows),
        route_candidate_counts=state.route_candidate_counts.at[0, 1, 0].set(4),
        route_candidate_eligibility=state.route_candidate_eligibility.at[0, 1].set(8 | 32),
    )
    # Separate original removal coordinates retain the two pair equalities.
    for removed, start in ((48, 0), (49, 1)):
        sources = jnp.zeros_like(state.hand_card_ids, jnp.bool_)
        sources = sources.at[0, 0, start:start + 2].set(True)
        state = identity_relationships.insert_equality(
            state, jnp.asarray([removed]), jnp.asarray([2]), sources,
            jnp.asarray([[True, False, False]]),
        )
    visible = jnp.asarray([2, 7, 1, 6, 12], jnp.uint32)
    physical = physical.at[0, 2].set(jnp.uint32(1) << visible)
    capacities = hsm_types.IDENTITY_COPY_COUNTS.at[visible].add(-1)
    frame = frame._replace(capacities=capacities[None, None, None])
    ones = sum(1 << identity for identity in (0, 5, 10, 15, 20))
    domains = [ones, ones, 1 | (1 << 10), ones, 1] + [ones] * 5
    return _query_with_domains(
        (state, frame, literal, physical, jnp.zeros((1,), jnp.uint32), owner), domains,
    )


@pytest.mark.jax
def test_overlapping_live_prefixes_keep_outcome_dependent_colour_rejection():
    """Keep cross-group local restrictions when their original prefix cards overlap."""
    inputs = _overlapping_live_prefix_query()
    state = inputs[0]
    for omitted_route in (0, 1):
        isolated = state.replace(route_variant_bits=state.route_variant_bits.at[0, omitted_route].set(0))
        result = grouped_grounding.repair_query_frame(isolated, *inputs[1:])
        assert not bool(result.overflow)
        assert bool(result.grounding.feasible)

    # Each Route permits the weak G1/G1/G1 assignment alone. Together, the
    # first pair's two-colour outcome makes the second three-colour guard fail.
    result = grouped_grounding.repair_query_frame(*inputs)
    assert not bool(result.overflow)
    assert not bool(result.grounding.feasible)


def _omitted_focus_live_prefix_query():
    """Separate focus and candidate support across two incidental-play outcomes.

    Returns:
        Production query arguments with a hidden G2 focus and B2 suppliers.
    """
    # The focus's G2 and the candidate's B2 compete with the source prefix card.
    # Its G2 outcome supports the candidate; its B2 outcome supports the focus.
    state, frame, literal, physical, unavailable, owner = _four_live_pair_query()
    own, visible = state.hand_card_ids[0, 0], state.hand_card_ids[0, 2]
    cards = jnp.full_like(state.route_candidate_card_ids[0, :2], -1)
    cards = cards.at[0, 0, :2].set(own[jnp.asarray([0, 4])])
    cards = cards.at[0, 1, 0].set(visible[1])
    cards = cards.at[1, 0, :2].set(own[jnp.asarray([2, 3])])
    counts = jnp.zeros_like(state.route_candidate_counts[0, :2]).at[:, 0].set(2)
    required = jnp.zeros_like(state.route_prerequisite_identity_masks[0, :2])
    required = required.at[0, 0].set(1 << 1).at[0, 1].set(1 << 2).at[1, 0].set(1 << 21)
    kinds = jnp.zeros_like(state.route_prerequisite_kinds[0, :2])
    kinds = kinds.at[0, 0].set(int(hsm_types.RouteKind.PROMPT))
    kinds = kinds.at[0, 1].set(int(hsm_types.RouteKind.FINESSE))
    kinds = kinds.at[1, 0].set(int(hsm_types.RouteKind.PLAY))
    owners = jnp.full_like(state.route_prerequisite_owners[0, :2], -1)
    owners = owners.at[:, 0].set(0).at[0, 1].set(2)
    state = candidate_storage.update(state,
        route_variant_bits=state.route_variant_bits.at[0, 2:].set(0),
        route_focus_card_id=state.route_focus_card_id.at[0, 1].set(own[1]),
        route_identity_mask=state.route_identity_mask.at[0, 1].set(1 << 11),
        route_prerequisite_count=state.route_prerequisite_count.at[0, 1].set(1),
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks.at[0, :2].set(required),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, :2].set(kinds),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, :2].set(owners),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, :2].set(cards),
        route_candidate_counts=state.route_candidate_counts.at[0, :2].set(counts.at[0, 1].set(1)),
        route_candidate_eligibility=state.route_candidate_eligibility.at[0, 0].set(2 | 32).at[0, 1].set(3),
    )
    hands = jnp.asarray([[11, 6, 21, 21, 1], [7, 12, 16, 22, 8], [3, 2, 11, 7, 12]], jnp.uint32)
    physical = jnp.uint32(1) << hands[None]
    capacities = hsm_types.IDENTITY_COPY_COUNTS.at[jnp.asarray([0, 5, 10, 15, 20])].add(-1)
    frame = frame._replace(capacities=capacities.at[hands[2]].add(-1)[None, None, None])
    domains = [(1 << 1) | (1 << 11) | (1 << 21), (1 << 11) | (1 << 6),
               (1 << 21) | (1 << 16), 1 << 21, 1 << 1]
    return _query_with_domains(
        (state, frame, literal, physical, unavailable, owner), domains + [1 << card for card in (7, 12, 16, 22, 8)],
    )


@pytest.mark.jax
def test_omitted_focus_does_not_combine_candidate_support_from_other_prefix_outcomes():
    """Keep focus-gated candidate support within each original live outcome."""
    inputs = _omitted_focus_live_prefix_query()
    focus = inputs[0].hand_card_ids[0, 0, 1]
    result = grouped_grounding.repair_query_frame(*inputs, omitted_card_id=focus)

    # A G2 prefix forces the focus to Y2 but permits the uncertain B2 candidate.
    # A B2 prefix permits the G2 focus only when that candidate is W2. Only the
    # fixed second B2 supplier belongs to a focus-supporting complete outcome.
    assert not bool(result.overflow)
    assert bool(result.grounding.feasible)
    assert int(result.focus_masks[1]) == 1 << 11
    assert result.grounding.identity_masks[:3].tolist() == [
        (1 << 11) | (1 << 21), (1 << 11) | (1 << 6), (1 << 21) | (1 << 16),
    ]
    assert int(result.candidate_bits[1, 0]) == 2


def _visible_deferred_live_prefix_query():
    """Add one visible actor's deferred supplier to four independent live pairs.

    Returns:
        Production query arguments and the actor's original prerequisite card.
    """
    # This exercises the retained-query contract, not an accepted R3 play on the
    # all-ones board. The fifth Route's visible facts are fixed across outcomes.
    state, frame, _, physical, unavailable, owner = _four_live_pair_query()
    visible = state.hand_card_ids[0, 2]
    cards = jnp.full_like(state.route_candidate_card_ids[0, 4], -1)
    cards = cards.at[0, 0].set(visible[2]).at[1, 0].set(visible[0])
    counts = jnp.zeros_like(state.route_candidate_counts[0, 4]).at[:2].set(1)
    required = jnp.zeros_like(state.route_prerequisite_identity_masks[0, 4])
    required = required.at[0].set(1 << 2).at[1].set(1 << 3)
    kinds = jnp.zeros_like(state.route_prerequisite_kinds[0, 4])
    kinds = kinds.at[0].set(int(hsm_types.RouteKind.PLAY))
    kinds = kinds.at[1].set(int(hsm_types.RouteKind.CONDITIONAL_FINESSE))
    owners = jnp.full_like(state.route_prerequisite_owners[0, 4], -1).at[:2].set(2)
    state = candidate_storage.update(state,
        route_variant_bits=state.route_variant_bits.at[0, 4].set(1),
        route_group_id=state.route_group_id.at[0, 4].set(4),
        route_focus_card_id=state.route_focus_card_id.at[0, 4].set(visible[4]),
        route_identity_mask=state.route_identity_mask.at[0, 4].set(1 << 4),
        route_final_kind=state.route_final_kind.at[0, 4].set(int(hsm_types.RouteKind.PLAY)),
        route_prerequisite_count=state.route_prerequisite_count.at[0, 4].set(2),
        route_cursor=state.route_cursor.at[0, 4].set(0),
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks.at[0, 4].set(required),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 4].set(kinds),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, 4].set(owners),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, 4].set(cards),
        route_candidate_counts=state.route_candidate_counts.at[0, 4].set(counts),
        route_candidate_indices=state.route_candidate_indices.at[0, 4].set(0),
        route_candidate_eligibility=state.route_candidate_eligibility.at[0, 4].set(1 | 32),
        route_constraint_unavailable=state.route_constraint_unavailable.at[0, 4].set(0),
        route_constraint_starts=state.route_constraint_starts.at[0, 4].set(0),
    )
    # Changing the visible fifth card charges R5 instead of G3; hidden copies
    # still permit every original rank-two assignment used by the four prefixes.
    physical = physical.at[0, 2, 4].set(jnp.uint32(1 << 4))
    frame = frame._replace(capacities=frame.capacities.at[..., 12].add(1).at[..., 4].add(-1))
    literal = copy_grounding.ground_domains(frame.domains, frame.valid, frame.capacities)
    return (state, frame, literal, physical, unavailable, owner), visible[2]


@pytest.mark.jax
def test_visible_actor_deferred_supplier_survives_independent_live_prefix_union():
    """Certify a visible deferred supplier without revisiting independent colours."""
    inputs, played = _visible_deferred_live_prefix_query()
    assert bool(inputs[2].feasible[0, 0, 0])
    result = grouped_grounding.repair_query_frame(
        *inputs, deferred_play=(jnp.int32(2), played),
    )

    # All old outcomes have the same visible actor, answered R3, and sole R4
    # supplier. The four unrelated prefixes must not exhaust the query budget.
    assert not bool(result.overflow)
    assert bool(result.grounding.feasible)
    assert int(result.deferred_candidates[4]) == 1
    assert int(jnp.count_nonzero(result.deferred_candidates)) == 1


def _hidden_actor_deferred_query():
    """Correlate a hidden actor's supplier with an independent live prefix.

    Returns:
        Query arguments and the actor's original, publicly playable R3 card.
    """
    # The prefix's G2 forces the actor's R4; its B2 leaves R4 only on the later
    # outer-observer candidate. Both complete explanations must remain distinct.
    state, frame, literal, _, unavailable, owner = _omitted_focus_live_prefix_query()
    outer, actor, visible = state.hand_card_ids[0]
    cards = jnp.full_like(state.route_candidate_card_ids[0, 1], -1)
    cards = cards.at[0, 0].set(actor[4]).at[1, :2].set(jnp.stack((actor[0], outer[1])))
    counts = jnp.zeros_like(state.route_candidate_counts[0, 1]).at[0].set(1).at[1].set(2)
    required = jnp.zeros_like(state.route_prerequisite_identity_masks[0, :2])
    required = required.at[0, 0].set(1 << 6).at[0, 1].set(1 << 7)
    required = required.at[1, 0].set(1 << 2).at[1, 1].set(1 << 3)
    state = candidate_storage.update(state,
        route_focus_card_id=state.route_focus_card_id.at[0, 1].set(visible[4]),
        route_identity_mask=state.route_identity_mask.at[0, :2].set(jnp.asarray([1 << 8, 1 << 4], jnp.uint32)),
        route_prerequisite_count=state.route_prerequisite_count.at[0, 1].set(2),
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks.at[0, :2].set(required),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 1, 1].set(int(hsm_types.RouteKind.CONDITIONAL_FINESSE)),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, 1, :2].set(1),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, 1].set(cards),
        route_candidate_counts=state.route_candidate_counts.at[0, 1].set(counts),
        route_candidate_eligibility=state.route_candidate_eligibility.at[0, 1].set(1 | (3 << 5)),
    )
    # One visible G2/B2 and one unpromised hidden R4 leave one copy of each for
    # x/h/q. Red has already reached R2, so the supplied R3 is also playable.
    hands = jnp.asarray([[11, 21, 0, 10, 6], [3, 3, 15, 20, 2], [8, 7, 11, 21, 4]], jnp.uint32)
    physical = jnp.uint32(1) << hands[None]
    capacities = hsm_types.IDENTITY_COPY_COUNTS.at[jnp.asarray([0, 1, 5, 10, 15, 20])].add(-1)
    frame = frame._replace(capacities=capacities.at[hands[2]].add(-1)[None, None, None])
    domains = [(1 << 6) | (1 << 11) | (1 << 21), (1 << 21) | (1 << 3),
               1, 1 << 10, 1 << 6, (1 << 11) | (1 << 3), 1 << 3, 1 << 15, 1 << 20, 1 << 2]
    inputs = _query_with_domains(
        (state, frame, literal, physical, unavailable | jnp.uint32(1 << 1), owner), domains,
    )
    return inputs, actor[4]


@pytest.mark.jax
def test_hidden_actor_deferred_evidence_keeps_live_prefix_outcomes_separate():
    """Reject certainty when one live outcome has no compatible actor supplier."""
    inputs, played = _hidden_actor_deferred_query()
    result = grouped_grounding.repair_query_frame(
        *inputs, deferred_play=(jnp.int32(1), played),
    )

    # Supplier marginals contain both future candidates, but only one outcome
    # supports the actor's card. A later hidden alternative cannot fill that gap.
    assert not bool(result.overflow)
    assert bool(result.grounding.feasible)
    assert int(result.candidate_bits[1, 1]) == 3
    assert int(result.grounding.identity_masks[0]) == (1 << 11) | (1 << 21)
    assert int(result.grounding.identity_masks[1]) == (1 << 21) | (1 << 3)
    assert int(result.grounding.identity_masks[5]) == (1 << 11) | (1 << 3)
    assert not bool(jnp.any(result.deferred_candidates))


def _dependent_historical_prefix_query():
    """Make later Prompts consume the earlier prefixes' incidental green plays.

    Returns:
        Complete query arguments with two dependent historical Prompt chains.
    """
    # Each earlier four-card prefix supplies G2 in one of its 24 bijections.
    # The later visible G3 attempt therefore succeeds before its R3/Y3 connector.
    state, frame, literal, physical, unavailable, owner = _earlier_prefix_with_finesse_query()
    visible_ids = jnp.asarray([3, 8, 12, 2, 7], jnp.uint32)
    physical = physical.at[0, 2].set(jnp.uint32(1) << visible_ids)
    cards = state.hand_card_ids[0, 2]
    candidates = jnp.full_like(state.route_candidate_card_ids[0, :2, 1], -1)
    candidates = candidates.at[:, 0].set(cards[2])
    candidates = candidates.at[:, 1].set(cards[3:5])
    state = candidate_storage.update(state,
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, :2, 1].set(
            int(hsm_types.RouteKind.PROMPT) | hsm_types.ROUTE_IDENTITY_ONLY_FLAG
        ),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, :2, 1].set(candidates),
        route_candidate_counts=state.route_candidate_counts.at[0, :2, 1].set(2),
        route_candidate_eligibility=state.route_candidate_eligibility.at[0, :2].set(16 | 64),
        route_constraint_unavailable=state.route_constraint_unavailable.at[0, :2].set(
            state.route_constraint_unavailable[0, :2] | jnp.uint32(1 << 26)
        ),
    )
    # Only the visible hand's order changed, so its physical copy charges agree.
    return state, frame, literal, physical, unavailable, owner


@pytest.mark.jax
def test_dependent_historical_prefixes_preserve_joint_support_without_overflow():
    """Keep successful incidental plays paired with later ordered Prompt attempts."""
    inputs = _dependent_historical_prefix_query()
    assert bool(inputs[2].feasible[0, 0, 0])
    result = grouped_grounding.repair_query_frame(*inputs)

    # All 24 bijections in each hand advance green before G3 is attempted.
    # Their 576 combinations are one completed-colour outcome per earlier stage.
    assert not bool(result.overflow)
    assert bool(result.grounding.feasible)
    assert result.grounding.identity_masks.tolist() == inputs[1].domains[0, 0, 0].tolist()


def _query_with_domains(inputs, domains):
    """Replace hidden domains and independently establish physical feasibility.

    Args:
        inputs: Existing retained-query arguments with exact public capacities.
        domains: Ten packed hidden-card identity domains in frame order.

    Returns:
        Updated arguments with their complete literal grounding.
    """
    # Every rejection below must come from the retained relation, not bad copies.
    state, frame, _, physical, unavailable, owner = inputs
    frame = frame._replace(domains=jnp.asarray(domains, jnp.uint32).reshape(frame.domains.shape))
    literal = copy_grounding.ground_domains(frame.domains, frame.valid, frame.capacities)
    assert bool(literal.feasible[0, 0, 0])
    return state, frame, literal, physical, unavailable, owner


def _short_terminal_windows(state, windows):
    """Give each retained group two original prefix cards and a fixed connector.

    Args:
        state: Synthetic original Route bank.
        windows: Original Stable Card IDs shaped [2, 3].

    Returns:
        The same groups with three-position candidate windows.
    """
    # These fixtures exercise the retained record grammar, without claiming a
    # replay reaches the jointly inconsistent historical prescriptions.
    cards = jnp.full_like(state.route_candidate_card_ids[0, :2, 0], -1)
    cards = cards.at[:, :3].set(jnp.asarray(windows, cards.dtype))
    return candidate_storage.update(state,
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, :2, 0].set(cards),
        route_candidate_counts=state.route_candidate_counts.at[0, :2, 0].set(3),
        route_candidate_eligibility=state.route_candidate_eligibility.at[0, :2].set(4),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, :2, 0].set(0),
    )


@pytest.mark.jax
def test_terminal_prefix_rejects_physically_available_repeated_identity():
    """Exclude repeated successful prefix identities despite two physical copies."""
    inputs = _two_terminal_prefix_query()
    domains = inputs[1].domains[0, 0, 0].at[:2].set(jnp.uint32(1 << 11))
    inputs = _query_with_domains(inputs, domains)
    result = grouped_grounding.repair_query_frame(*inputs)

    # Literal assignments can use G2 twice here and B2 twice in the other hand.
    # Both copies exist, but the first historical response cannot play both.
    assert not bool(result.overflow)
    assert not bool(result.grounding.feasible)
    assert result.grounding.identity_masks.tolist() == [0] * 10


@pytest.mark.jax
def test_overlapping_terminal_prefixes_conjoin_their_shared_card_conditions():
    """Reject two individually possible prefixes requiring opposite shared values."""
    inputs = _two_terminal_prefix_query()
    state = inputs[0]
    cards = state.hand_card_ids[0, 0]
    windows = jnp.stack((cards[jnp.asarray([0, 1, 3])], cards[jnp.asarray([1, 2, 4])]))
    state = _short_terminal_windows(state, windows)
    rank_twos = sum(1 << identity for identity in (1, 6, 11, 16, 21))
    domains = [1 << 11, (1 << 11) | (1 << 16), 1 << 16, 1 << 1, 1 << 6]
    inputs = _query_with_domains((state, *inputs[1:]), domains + [rank_twos] * 5)
    first = state.replace(route_variant_bits=state.route_variant_bits.at[0, 1].set(0))
    second = state.replace(route_variant_bits=state.route_variant_bits.at[0, 0].set(0))
    first_result = grouped_grounding.repair_query_frame(first, *inputs[1:])
    second_result = grouped_grounding.repair_query_frame(second, *inputs[1:])

    # {G2, shared} needs W2, while {shared, W2} needs G2. The hidden shared
    # original is one card in the joint query, even across independent groups.
    assert not bool(first_result.overflow | second_result.overflow)
    assert bool(first_result.grounding.feasible & second_result.grounding.feasible)
    assert int(first_result.grounding.identity_masks[1]) == 1 << 16
    assert int(second_result.grounding.identity_masks[1]) == 1 << 11
    result = grouped_grounding.repair_query_frame(*inputs)
    assert not bool(result.overflow)
    assert not bool(result.grounding.feasible)
    assert result.grounding.identity_masks.tolist() == [0] * 10


def _known_original_prefix_query(removed):
    """Pair an exact visible or removed G3 with a physically available hidden G3.

    Args:
        removed: Whether the known original has left its owner's current hand.

    Returns:
        A physically feasible query whose historical prefix repeats G3.
    """
    inputs = _two_terminal_prefix_query()
    state = inputs[0]
    known = state.hand_card_ids[0, 2, 2]
    hidden, connector = state.hand_card_ids[0, 0, 0], state.hand_card_ids[0, 0, 4]
    window = jnp.stack((known, hidden, connector))
    state = _short_terminal_windows(state, jnp.stack((window, window)))
    state = state.replace(
        route_variant_bits=state.route_variant_bits.at[0, 1].set(0),
        route_constraint_unavailable=state.route_constraint_unavailable.at[0, 0].set(
            state.route_constraint_unavailable[0, 0] | jnp.uint32(1 << 11)
        ),
    )
    if removed:
        # Public constants preserve the original Stable Card ID. Its G3 copy
        # remains charged in the original physical capacity after removal.
        state = state.replace(hand_card_ids=state.hand_card_ids.at[0, 2, 2].set(-1))
        state = observer_state.insert_good_touch_facts(
            state, valid=jnp.asarray([True]), card_id=known[None],
            identity_mask=jnp.asarray([1 << 12], jnp.uint32),
            variant_bits=jnp.asarray([1], jnp.uint32),
            evidence_kind=jnp.asarray(int(hsm_types.EvidenceKind.IDENTITY_ONLY)),
        )
    # G2 was already publicly played at the historical boundary; subtract it
    # from current copies too, leaving one G2 and two Y2 in the hidden frame.
    frame = inputs[1]._replace(capacities=inputs[1].capacities.at[..., 11].add(-1))
    unavailable = inputs[4] | jnp.uint32(1 << 11)
    identities = (12, 6, 16, 21, 1, 1, 11, 16, 21, 6)
    updated = (state, frame, inputs[2], inputs[3], unavailable, inputs[5])
    return _query_with_domains(updated, [1 << identity for identity in identities])


@pytest.mark.jax
@pytest.mark.parametrize("removed", [False, True])
def test_terminal_prefix_charges_exact_visible_and_removed_originals(removed):
    """Count a known original and a hidden copy in the same prefix constraint.

    Args:
        removed: Whether the known original is retained as a public constant.
    """
    inputs = _known_original_prefix_query(removed)
    result = grouped_grounding.repair_query_frame(*inputs)

    # The visible/public G3 and hidden G3 account for exactly two physical copies;
    # G3 was playable at the frozen boundary, but cannot be played twice there.
    assert not bool(result.overflow)
    assert not bool(result.grounding.feasible)
    assert result.grounding.identity_masks.tolist() == [0] * 10

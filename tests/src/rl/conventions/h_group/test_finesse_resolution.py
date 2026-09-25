# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Distinguish a clue's response from independently supported ordinary plays."""

import dataclasses

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import clue_partitions
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import selected_actions
from rl.conventions.h_group import semantic_model
from rl.hsm_profiler import boundary_inspection
from rl.hsm_profiler.runtime import BoundaryRuntime
from tests.src.rl.conventions.h_group import finesse_connection_test_support
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.hsm_profiler import profiler_test_support


def _response_boundary() -> BoundaryRuntime:
    """Reach Alice's ambiguous response with all meanings produced by real clues.

    Returns:
        The reported five-player game immediately before Alice responds.
    """
    # Keep the original white chain and red alternative on their real card IDs.
    config = dataclasses.replace(profiler_test_support.boundary_config(), seed=1)
    runtime = BoundaryRuntime(config, measure=False)
    for action in (28, 4, 21, 45, 7):
        runtime.advance(action)
    return runtime


def _cathy_notes(runtime: BoundaryRuntime):
    """Read Cathy's own card meanings without changing the acting player.

    Args:
        runtime: Matching production authority and convention state.

    Returns:
        Cathy's note masks in current player and hand-slot order.
    """
    # The public projection preserves Cathy's hidden hand while Bob acts.
    views, _ = semantic_test_fixtures.project_views(
        runtime.state, boundary_inspection.batch(runtime.authority),
        jnp.asarray([[0]], dtype=jnp.int32), runtime.topology, all_outer=True,
        variant_limit=runtime.state.variant_outer.shape[1],
    )
    return semantic_test_fixtures.observer_card_notes(views, 2)[0]


@pytest.mark.jax
def test_independent_good_touch_play_does_not_confirm_the_finesse():
    """Preserve both focus identities when a separate useful-card fact explains R2."""
    # Replay the original ambiguity before adding the independent retained fact.
    runtime = _response_boundary()
    state = runtime.state
    original = state.hand_card_ids[0, 0, 3]

    # Model an independent retained clue fact, without giving R2 a Play route.
    slot = int(jnp.argmax(state.good_touch_variant_bits[0] == 0))
    assert int(state.good_touch_variant_bits[0, slot]) == 0
    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(32, dtype=jnp.uint32))
    membership = jnp.bitwise_or.reduce(
        jnp.where(state.variant_outer[0] >= 0, bits, jnp.uint32(0))
    )
    runtime.state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, slot].set(original),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, slot].set(2),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, slot].set(
            membership
        ),
    )
    authority = runtime.authority
    runtime.authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 3].set(
            (jnp.arange(25) % 5 == 1).astype(jnp.float32)
        ),
        ranks_revealed=authority.ranks_revealed.at[0, 3, 1].set(1),
    )

    # Playing a separately known useful R2 supplies no evidence selecting R3.
    expected = (1 << 2) | (1 << 17)
    assert int(_cathy_notes(runtime)[2, 2, hsm_types.CardNoteKind.PLAY]) == expected
    assert runtime.advance(7) == {"follows": True, "violations": False}
    assert int(_cathy_notes(runtime)[2, 2, hsm_types.CardNoteKind.PLAY]) == expected


@pytest.mark.jax
def test_new_save_clue_cannot_restore_the_passed_red_explanation():
    """Keep Cathy's white meaning when Alice's nonresponse creates a new save."""
    # Reach the unresolved clue before inspecting Alice's next decision.
    runtime = _response_boundary()

    # Alice can save Donald's five while passing her tentative red response.
    report = runtime.inspect()
    save = next(row for row in report.actions if row["action_id"] == 42)
    assert save["follows"] is True
    assert runtime.advance(42) == {
        "follows": save["follows"], "violations": save["violations"],
    }

    # New clue allocation must preserve the earlier response's consequences.
    notes = _cathy_notes(runtime)
    assert int(notes[2, 2, hsm_types.CardNoteKind.PLAY]) == 1 << 17
    assert int(notes[2, 2, hsm_types.CardNoteKind.GOOD_TOUCH]) == 1 << 17


@pytest.mark.jax
def test_clue_preview_uses_the_same_passed_response_as_its_commit():
    """Interpret Alice's three re-clue using Cathy's remaining white explanation."""
    # Save the untouched state so the preview cannot silently commit its result.
    runtime = _response_boundary()
    before = runtime.state
    actions = jnp.asarray([[35]], dtype=jnp.int32)

    # Giving this clue passes Alice's red opportunity before its meaning is read.
    work = semantic_model._classify_action_matrix(
        before, boundary_inspection.batch(runtime.authority), actions,
        jnp.asarray([[True]]), runtime.topology, all_outer=True,
    )
    cathy = (work.variants.pre.view.outer_observer == 2) & work.variants.pre.active
    lanes = jnp.any(
        work.variants.analysis.supported_focus_lanes & cathy[:, None], axis=0
    )
    assert jnp.flatnonzero(lanes).tolist() == [17]

    # Inspection preserves the original ambiguity, while the commit resolves it.
    assert runtime.state is before
    notes, _ = semantic_test_fixtures.observer_card_notes(work.views, 2)
    assert int(notes[2, 2, hsm_types.CardNoteKind.PLAY]) == 4 | (1 << 17)
    assert runtime.advance(35) == {
        "follows": bool(work.result.follows[0, 0]),
        "violations": bool(work.result.violations[0, 0]),
    }
    assert int(_cathy_notes(runtime)[2, 2, hsm_types.CardNoteKind.PLAY]) == 1 << 17


@pytest.mark.jax
def test_forced_red_response_preserves_emilys_unresolved_interpretation():
    """Retain uncertainty when Emily sees no valid finesse explaining the play."""
    runtime = _response_boundary()

    # Emily knows Cathy still considers both explanations before Alice responds.
    views, _ = semantic_test_fixtures.project_views(
        runtime.state, boundary_inspection.batch(runtime.authority),
        jnp.asarray([[7]]), runtime.topology, all_outer=True, variant_limit=32,
    )
    emily, _ = semantic_test_fixtures.observer_card_notes(views, 4)
    assert int(emily[2, 2, hsm_types.CardNoteKind.PLAY]) == 4 | (1 << 17)

    # Emily sees W3, so the forced R2 play proves neither explanation to her.
    # Cathy cannot see that contradiction and can infer R3 from the response.
    runtime.advance(7)
    views, _ = semantic_test_fixtures.project_views(
        runtime.state, boundary_inspection.batch(runtime.authority),
        jnp.asarray([[0]]), runtime.topology, all_outer=True, variant_limit=32,
    )
    emily, _ = semantic_test_fixtures.observer_card_notes(views, 4)
    cathy, _ = semantic_test_fixtures.observer_card_notes(views, 2)
    for meaning in (hsm_types.CardNoteKind.PLAY, hsm_types.CardNoteKind.GOOD_TOUCH):
        assert int(emily[2, 2, meaning]) == 4 | (1 << 17)
        assert int(cathy[2, 2, meaning]) == 1 << 2


def _independent_connection_boundary(
    response_kind, *, depends_on_three=False, older_green=False
):
    """Give Cathy two clues that can independently request Alice's R2.

    Args:
        response_kind: Play, Prompt, or Finesse supplied by the older four clue.
        depends_on_three: Whether the older red chain needs the questioned three.
        older_green: Whether the older four and its connector are both green.

    Returns:
        The machine, batched authority, and original correlated clue state.
    """
    # Cathy's hidden R3/G3 can support her older R4/G4, while her other three
    # can be R3 or W3. Useful-copy constraints preserve those correlations.
    hands = {
        0: (4, 6, 21, 1), 1: (7, 13, 23, 18), 2: (3, 2, 17, 16),
        3: (8, 14, 24, 19), 4: (9, 12, 22, 5),
    }
    if depends_on_three:
        hands[2] = (3, 12, 2, 16)
    if older_green:
        hands[2] = (13, 12, 2, 16)
    authority = semantic_test_fixtures.authority_boundary(
        5, hands, fireworks=(1, 0, 2, 2, 0)
    )
    authority = finesse_connection_test_support.complete_deck(authority, hands)
    for rank in (2, 3):
        authority = semantic_test_fixtures.after_clue(
            authority, next_player=0, target=2, rank=rank
        )
    if response_kind == hsm_types.RouteKind.PROMPT:
        authority = semantic_test_fixtures.after_clue(
            authority, next_player=0, target=0, rank=1
        )
    machine = semantic_model.HSM(game_topology.Topology.standard(5))
    state = _with_correlated_connections(
        machine.initialize(authority), response_kind
    )
    if depends_on_three:
        state = state.replace(
            route_candidate_card_ids=state.route_candidate_card_ids.at[
                0, 2, 1, 0
            ].set(jnp.int8(10))
        )
    return machine, authority, state


def _with_correlated_connections(state, response_kind):
    """Install two complete clue groups sharing an original response card.

    Args:
        state: Fresh fixed-seat state with stable starting card IDs.
        response_kind: The older group's independent response role.

    Returns:
        State where R3/W3 and R4/G4 retain their original supplier relationships.
    """
    # The first two rows explain the three; the last two explain the older four.
    values = {
        "route_variant_bits": [31, 31, 31, 31],
        "route_group_id": [1, 1, 0, 0],
        "route_focus_card_id": [10, 10, 8, 8],
        "route_identity_mask": [4, 1 << 17, 8, 1 << 13],
        "route_final_kind": [int(hsm_types.RouteKind.PLAY)] * 4,
        "route_prerequisite_count": [1, 0, 2, 1],
    }
    fields = {}
    for name, entries in values.items():
        stored = getattr(state, name)
        fields[name] = stored.at[0, :4].set(
            jnp.asarray(entries, dtype=stored.dtype)
        )
    state = _with_connection_suppliers(state.replace(**fields), response_kind)

    # Cathy's separate clued three can support either color of her older four.
    return state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, 0].set(jnp.int8(9)),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 0].set(
            jnp.uint32(4 | (1 << 12))
        ),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(
            jnp.uint32(31)
        ),
    )


def _with_connection_suppliers(state, response_kind):
    """Attach each original supplier to its corresponding clue explanation.

    Args:
        state: State containing the two clue groups and their four alternatives.
        response_kind: The older red group's independently supported R2 role.

    Returns:
        State with the original candidate cards, response roles, and chain order.
    """
    # Both red alternatives request Alice's R2; each older four also needs a three.
    finesse = int(hsm_types.RouteKind.FINESSE)
    prompt = int(hsm_types.RouteKind.PROMPT)
    stages = {
        "route_candidate_counts": ([1, 0, 1, 1], 1),
        "route_prerequisite_identity_masks": ([2, 0, 2, 1 << 12], 4),
        "route_prerequisite_kinds": (
            [finesse, 0, int(response_kind), prompt], prompt
        ),
        "route_prerequisite_owners": ([0, -1, 0, 2], 2),
    }
    fields = {}
    for name, (first, second) in stages.items():
        stored = getattr(state, name)
        fields[name] = stored.at[0, :4, 0].set(
            jnp.asarray(first, dtype=stored.dtype)
        ).at[0, 2, 1].set(jnp.asarray(second, dtype=stored.dtype))

    # Stable IDs preserve the common R2 and Cathy's separate connector card.
    candidates = state.route_candidate_card_ids
    fields["route_candidate_card_ids"] = candidates.at[0, :4, 0, 0].set(
        jnp.asarray([3, -1, 3, 9], dtype=jnp.int8)
    ).at[0, 2, 1, 0].set(jnp.int8(9))
    return state.replace(**fields)


@pytest.mark.jax
@pytest.mark.parametrize("completed_connection", [False, True],
                         ids=["direct_play", "completed_connection"])
@pytest.mark.parametrize("observer", [0, 3], ids=["supplier", "outside_observer"])
def test_ready_play_alternative_does_not_impose_its_siblings_finesse(
    completed_connection, observer
):
    """Keep a recipient's possible finesse from becoming another owner's duty.

    Args:
        completed_connection: Whether W3 retains a finished W2 prerequisite.
        observer: The supplier or another player modeling the supplier's hand.
    """
    # Keep one unresolved clue: Cathy may have R3 through Alice's R2 or W3.
    machine, authority, state = _independent_connection_boundary(
        hsm_types.RouteKind.PLAY
    )
    state = state.replace(
        route_variant_bits=state.route_variant_bits.at[0, 2:].set(0),
        good_touch_variant_bits=jnp.zeros_like(state.good_touch_variant_bits),
    )
    if completed_connection:
        # White has already reached two, so its old supplier is no longer needed.
        state = state.replace(
            route_prerequisite_count=state.route_prerequisite_count.at[0, 1].set(1),
            route_cursor=state.route_cursor.at[0, 1].set(1),
            route_prerequisite_identity_masks=(
                state.route_prerequisite_identity_masks.at[0, 1, 0].set(1 << 16)
            ),
            route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 1, 0].set(
                int(hsm_types.RouteKind.PLAY)
            ),
        )

    # Alice has not acted yet. Her own frame sees the W3 and excludes the R2 duty.
    views, _ = semantic_test_fixtures.project_views(
        state, authority, jnp.asarray([[0]], dtype=jnp.int32), machine.topology,
        all_outer=True, variant_limit=state.variant_outer.shape[1],
    )
    assert bool(jnp.any((views.outer_observer == observer) & views.variant_active))
    notes, ready = semantic_test_fixtures.observer_card_notes(views, observer)
    assert int(notes[0, 3, hsm_types.CardNoteKind.FINESSE]) == 0
    assert int(ready[0, 3, 2]) == 0

    # Cathy still cannot see her three, so both explanations remain possible.
    recipient, _ = semantic_test_fixtures.observer_card_notes(views, 2)
    assert int(recipient[2, 2, hsm_types.CardNoteKind.PLAY]) == 4 | (1 << 17)
    assert not bool(jnp.any(views.capacity_overflow))


@pytest.mark.jax
@pytest.mark.parametrize("response_kind", [
    hsm_types.RouteKind.PLAY, hsm_types.RouteKind.PROMPT, hsm_types.RouteKind.FINESSE,
])
def test_an_older_response_can_explain_playing_the_same_candidate(response_kind):
    """Keep both threes when Alice can be answering Cathy's older four clue.

    Args:
        response_kind: The older clue's independently supported response role.
    """
    # Keep both complete clues present before observing their shared supplier.
    machine, authority, state = _independent_connection_boundary(response_kind)
    views, _ = semantic_test_fixtures.project_views(
        state, authority, jnp.asarray([[7]]), machine.topology, all_outer=True,
        variant_limit=state.variant_outer.shape[1],
    )
    notes, _ = semantic_test_fixtures.observer_card_notes(views, 2)
    assert int(notes[2, 2, hsm_types.CardNoteKind.PLAY]) == 4 | (1 << 17)

    # The original R2 response fits either clue, so it cannot identify this three.
    after, update = semantic_test_fixtures.selected_turn(
        state, authority, 7, num_players=5
    )
    views, _ = semantic_test_fixtures.project_views(
        update.next_state, after, jnp.asarray([[0]]), machine.topology, all_outer=True,
        variant_limit=state.variant_outer.shape[1],
    )
    notes, _ = semantic_test_fixtures.observer_card_notes(views, 2)
    assert int(notes[2, 2, hsm_types.CardNoteKind.PLAY]) == 4 | (1 << 17)
    assert not bool(jnp.any(views.capacity_overflow))


@pytest.mark.jax
def test_compact_physical_plan_preserves_allocation_and_inactive_games():
    """Keep exact child memberships while omitting guards no allocation consumes."""
    # Compare actual allocation with duplicate children, an unused large plan,
    # and a failed game whose partial children must never enter stored state.
    _, _, original = _independent_connection_boundary(hsm_types.RouteKind.PLAY)
    state = jax.tree.map(lambda value: jnp.repeat(value, 3, axis=0), original)
    guards = jnp.broadcast_to(state.variant_guard_masks[:, :, None], (3, 32, 32, 4))
    valid = jnp.zeros((3, 32, 32), dtype=jnp.bool_)
    valid = valid.at[:, 0, 0].set(True).at[:, 0, 2].set(True)
    valid = valid.at[1:, :5, :].set(True)
    failed = jnp.asarray([False, False, True])
    plan = clue_partitions._ChildPlan(guards, valid, failed)
    selected = jnp.zeros((3, 32), dtype=jnp.bool_).at[0, 0].set(True)
    selected = selected.at[2, 0].set(True)
    compact = selected_actions._compact_physical(plan, selected)

    # The allocator sees the same selected children, including their original
    # sparse child positions, and leaves unused or failed games unchanged.
    enabled = selected & ~failed[:, None]
    expected = clue_partitions._allocate_children(state, plan, enabled)
    actual = clue_partitions._allocate_children(
        state, selected_actions._expand_physical(compact), enabled
    )
    for observed, wanted in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        assert jnp.array_equal(observed, wanted)
    assert int(actual[1][0, 0, 0]) != 0
    assert int(actual[1][0, 0, 2]) != 0
    assert int(actual[1][0, 0, 0]) != int(actual[1][0, 0, 2])
    assert jnp.array_equal(compact.failed, failed)


@pytest.mark.jax
def test_another_group_cannot_justify_the_response_circularly():
    """Resolve R3 when the other requesting clue itself requires that R3."""
    # Tie the older red chain to the questioned focus instead of a separate card.
    machine, authority, state = _independent_connection_boundary(
        hsm_types.RouteKind.FINESSE, depends_on_three=True
    )
    views, _ = semantic_test_fixtures.project_views(
        state, authority, jnp.asarray([[7]]), machine.topology, all_outer=True,
        variant_limit=state.variant_outer.shape[1],
    )
    notes, _ = semantic_test_fixtures.observer_card_notes(views, 2)
    assert int(notes[2, 2, hsm_types.CardNoteKind.PLAY]) == 4 | (1 << 17)

    # The older R4 needs this R3, so it cannot explain R2 when this card is W3.
    after, update = semantic_test_fixtures.selected_turn(
        state, authority, 7, num_players=5
    )
    assert update.follows.tolist() == [True]
    views, _ = semantic_test_fixtures.project_views(
        update.next_state, after, jnp.asarray([[0]]), machine.topology, all_outer=True,
        variant_limit=state.variant_outer.shape[1],
    )
    notes, _ = semantic_test_fixtures.observer_card_notes(views, 2)
    assert int(notes[2, 2, hsm_types.CardNoteKind.PLAY]) == 4


@pytest.mark.jax
def test_two_tentative_groups_do_not_make_each_other_required():
    """Pass both red explanations when neither clue establishes the R2 duty."""
    # Each group has a separate explanation that needs no blind response.
    machine, authority, state = _independent_connection_boundary(
        hsm_types.RouteKind.FINESSE, older_green=True
    )

    # Alice gives a real five clue instead of answering either tentative R2 route.
    after, update = semantic_test_fixtures.selected_turn(
        state, authority, 47, num_players=5
    )
    views, _ = semantic_test_fixtures.project_views(
        update.next_state, after, jnp.asarray([[0]]), machine.topology,
        all_outer=True, variant_limit=state.variant_outer.shape[1],
    )

    # A different group is not an independent obligation when it too has a pass.
    notes, _ = semantic_test_fixtures.observer_card_notes(views, 2)
    assert int(notes[2, 2, hsm_types.CardNoteKind.PLAY]) == 1 << 17
    assert int(notes[2, 0, hsm_types.CardNoteKind.PLAY]) == 1 << 13


@pytest.mark.jax
def test_response_partition_overflow_preserves_the_original_alternatives():
    """Keep both meanings when a complete response correlation cannot fit."""
    machine, authority, state = _independent_connection_boundary(
        hsm_types.RouteKind.FINESSE, older_green=True
    )

    # Occupy every observer slot with feasible original interpretations.
    outer = jnp.full_like(state.variant_outer, 2).at[0, :5].set(
        jnp.arange(5, dtype=jnp.int8)
    )
    guards = jnp.broadcast_to(state.variant_guard_masks[:, 2:3],
                              state.variant_guard_masks.shape)
    state = state.replace(
        variant_outer=outer, variant_guard_masks=guards,
        route_variant_bits=state.route_variant_bits.at[0, :4].set(jnp.uint32(0xFFFFFFFF)),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(
            jnp.uint32(0xFFFFFFFF)
        ),
    )

    # The successful play is public, but its extra observer children cannot fit.
    after, response = semantic_test_fixtures.selected_turn(
        state, authority, 7, num_players=5
    )
    assert response.capacity_overflow.tolist() == [True]
    assert response.next_state.capacity_overflow.tolist() == [True]
    views, _ = semantic_test_fixtures.project_views(
        response.next_state, after, jnp.asarray([[0]]), machine.topology,
        all_outer=True, variant_limit=32,
    )
    notes, _ = semantic_test_fixtures.observer_card_notes(views, 2)
    assert int(notes[2, 2, hsm_types.CardNoteKind.PLAY]) == 4 | (1 << 17)


@pytest.mark.jax
def test_later_clue_preserves_the_responses_cross_group_correlation():
    """Infer the red three when a later clue rules out the older red connection."""
    # Both clues can explain R2, but their white-three/green-four pairing cannot.
    machine, authority, state = _independent_connection_boundary(
        hsm_types.RouteKind.FINESSE, older_green=True
    )
    after, response = semantic_test_fixtures.selected_turn(
        state, authority, 7, num_players=5
    )
    views, _ = semantic_test_fixtures.project_views(
        response.next_state, after, jnp.asarray([[10]]), machine.topology,
        all_outer=True, variant_limit=state.variant_outer.shape[1],
    )
    notes, _ = semantic_test_fixtures.observer_card_notes(views, 2)
    assert int(notes[2, 2, hsm_types.CardNoteKind.PLAY]) == 4 | (1 << 17)
    assert int(notes[2, 0, hsm_types.CardNoteKind.PLAY]) == 8 | (1 << 13)

    # Bob's real green clue identifies the older four and its green connector.
    revealed, clue = semantic_test_fixtures.selected_turn(
        response.next_state, after, 10, num_players=5
    )
    views, _ = semantic_test_fixtures.project_views(
        clue.next_state, revealed, jnp.asarray([[0]]), machine.topology,
        all_outer=True, variant_limit=state.variant_outer.shape[1],
    )

    # The preserved response evidence now proves the other clue requested R2.
    notes, _ = semantic_test_fixtures.observer_card_notes(views, 2)
    assert int(notes[2, 0, hsm_types.CardNoteKind.PLAY]) == 1 << 13
    assert int(notes[2, 2, hsm_types.CardNoteKind.PLAY]) == 4
    assert not bool(jnp.any(views.capacity_overflow))


def _prioritized_response_boundary(older_slot):
    """Arrange an established green response beside a tentative red response.

    Args:
        older_slot: Alice's hand slot holding the established original G3.

    Returns:
        The machine, authority, and convention state before Alice responds.
    """
    # Both end slots can play now, and only their relative response priority varies.
    alice = (12, 6, 21, 1) if older_slot == 0 else (1, 6, 21, 12)
    hands = {
        0: alice, 1: (7, 13, 23, 18), 2: (13, 2, 17, 16),
        3: (8, 14, 24, 19), 4: (9, 12, 22, 5),
    }
    authority = semantic_test_fixtures.authority_boundary(
        5, hands, fireworks=(1, 0, 2, 2, 0)
    )
    authority = finesse_connection_test_support.complete_deck(authority, hands)
    for rank in (2, 3):
        authority = semantic_test_fixtures.after_clue(
            authority, next_player=0, target=2, rank=rank
        )
    machine = semantic_model.HSM(game_topology.Topology.standard(5))
    state = _with_correlated_connections(
        machine.initialize(authority), hsm_types.RouteKind.FINESSE
    )

    # The older four is unconditionally green and uses Alice's separate G3.
    candidates = state.route_candidate_card_ids
    state = state.replace(
        route_variant_bits=state.route_variant_bits.at[0, 2].set(jnp.uint32(0)),
        route_candidate_card_ids=candidates.at[0, 0, 0, 0].set(
            jnp.int8(3 - older_slot)
        ).at[0, 3, 0, 0].set(jnp.int8(older_slot)),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 3, 0].set(
            jnp.int8(hsm_types.RouteKind.FINESSE)
        ),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, 3, 0].set(
            jnp.int8(0)
        ),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(
            jnp.uint32(0)
        ),
    )
    return machine, authority, state


@pytest.mark.jax
@pytest.mark.parametrize(
    ("older_slot", "expected_three"),
    [(0, 1 << 17), (3, 4 | (1 << 17))],
    ids=["lower_priority_cannot_defer", "higher_priority_can_defer"],
)
def test_only_a_higher_priority_duty_defers_the_tentative_response(
    older_slot, expected_three
):
    """Use current hand order to distinguish a missed response from deferral.

    Args:
        older_slot: Alice's slot containing the established original G3.
        expected_three: Cathy's supported focus identities after Alice plays G3.
    """
    # Cathy initially retains both threes beside her established green four.
    machine, authority, state = _prioritized_response_boundary(older_slot)
    action = 4 + older_slot
    views, _ = semantic_test_fixtures.project_views(
        state, authority, jnp.asarray([[action]], dtype=jnp.int32),
        machine.topology, all_outer=True, variant_limit=32,
    )
    notes, _ = semantic_test_fixtures.observer_card_notes(views, 2)
    assert int(notes[2, 2, hsm_types.CardNoteKind.PLAY]) == 4 | (1 << 17)

    # The real green response excuses the tentative red card only if it comes first.
    after, response = semantic_test_fixtures.selected_turn(
        state, authority, action, num_players=5
    )
    views, _ = semantic_test_fixtures.project_views(
        response.next_state, after, jnp.asarray([[0]], dtype=jnp.int32),
        machine.topology, all_outer=True, variant_limit=32,
    )
    notes, _ = semantic_test_fixtures.observer_card_notes(views, 2)
    assert int(notes[2, 2, hsm_types.CardNoteKind.PLAY]) == expected_three
    assert not bool(jnp.any(views.capacity_overflow))


@pytest.mark.jax
def test_an_independent_prompt_uses_its_first_supported_original_candidate():
    """Keep both threes when the older prompt skips its incompatible first card."""
    # Alice's two clued twos originally share the older red prompt's window.
    machine, authority, state = _independent_connection_boundary(
        hsm_types.RouteKind.PROMPT
    )
    state = state.replace(
        route_candidate_card_ids=state.route_candidate_card_ids.at[
            0, 2, 0, :2
        ].set(jnp.asarray([1, 3], dtype=jnp.int8)),
        route_candidate_counts=state.route_candidate_counts.at[0, 2, 0].set(
            jnp.int8(2)
        ),
    )
    authority = semantic_test_fixtures.after_clue(
        authority, target=0, color=1, next_player=0
    )

    # Yellow identifies the first candidate as Y2, leaving the original R2 ready.
    views, _ = semantic_test_fixtures.project_views(
        state, authority, jnp.asarray([[7]], dtype=jnp.int32),
        machine.topology, all_outer=True, variant_limit=32,
    )
    notes, ready = semantic_test_fixtures.observer_card_notes(views, 2)
    assert int(notes[2, 2, hsm_types.CardNoteKind.PLAY]) == 4 | (1 << 17)
    assert int(ready[0, 3, 1]) == 2
    assert int(ready[0, 1, 1]) == 0

    # Playing that surviving prompt candidate does not select the newer red three.
    after, response = semantic_test_fixtures.selected_turn(
        state, authority, 7, num_players=5
    )
    views, _ = semantic_test_fixtures.project_views(
        response.next_state, after, jnp.asarray([[0]], dtype=jnp.int32),
        machine.topology, all_outer=True, variant_limit=32,
    )
    notes, _ = semantic_test_fixtures.observer_card_notes(views, 2)
    assert int(notes[2, 2, hsm_types.CardNoteKind.PLAY]) == 4 | (1 << 17)
    assert not bool(jnp.any(views.capacity_overflow))


@pytest.mark.jax
def test_mixed_games_keep_their_original_response_and_prepared_clue():
    """Resolve a blind play and a new clue independently in the same batch."""
    # Both games begin at Alice's real choice between the red and white chains.
    runtime = _response_boundary()
    state = jax.tree.map(lambda value: jnp.repeat(value, 2, axis=0), runtime.state)
    authority = jax.tree.map(
        lambda value: jnp.repeat(value, 2, axis=0),
        boundary_inspection.batch(runtime.authority),
    )
    after, result = semantic_test_fixtures.selected_turn(
        state, authority, jnp.asarray([7, 42], dtype=jnp.int32), num_players=5
    )
    assert not bool(jnp.any(result.capacity_overflow))
    assert bool(result.follows[1])

    # One original R2 demonstrates red; the other game's new save passes red.
    for lane, identity in enumerate((2, 17)):
        views, _ = semantic_test_fixtures.project_views(
            jax.tree.map(lambda value: value[lane:lane + 1], result.next_state),
            jax.tree.map(lambda value: value[lane:lane + 1], after),
            jnp.asarray([[0]], dtype=jnp.int32), runtime.topology,
            all_outer=True, variant_limit=32,
        )
        notes, _ = semantic_test_fixtures.observer_card_notes(views, 2)
        for meaning in (hsm_types.CardNoteKind.GOOD_TOUCH, hsm_types.CardNoteKind.PLAY):
            assert int(notes[2, 2, meaning]) == 1 << identity
        assert not bool(jnp.any(views.capacity_overflow))


@pytest.mark.jax
def test_impossible_focus_alternatives_do_not_excuse_an_established_response():
    """Keep Donald's required G4 when the visible focus rules out its sibling."""
    # This real opening leaves Donald obligated to supply Alice's visible G5.
    config = dataclasses.replace(profiler_test_support.boundary_config(), seed=0)
    runtime = BoundaryRuntime(config, measure=False)
    actions = (
        28, 7, 9, 4, 14, 46, 4, 12, 5, 26, 16, 5, 0, 7, 4, 23, 31, 6, 2,
        7, 29, 7, 5, 2, 13, 0, 20, 7, 2, 32, 1, 47, 4, 4, 5, 1, 4, 0,
    )
    for action in actions:
        runtime.advance(action)

    # An unrelated clue must still be represented and rejected for refusing G4.
    report = runtime.inspect()
    clue = next(row for row in report.actions if row["action_id"] == 8)
    assert clue["violations"] is True
    assert clue["follows"] is False

    # Even an actual refusal leaves Donald's established response in his view.
    runtime.advance(8)
    views, _ = semantic_test_fixtures.project_views(
        runtime.state, boundary_inspection.batch(runtime.authority),
        jnp.asarray([[0]], dtype=jnp.int32), runtime.topology,
        all_outer=True, variant_limit=32,
    )
    _, ready = semantic_test_fixtures.observer_card_notes(views, 3)
    assert bool(jnp.any(ready[3, :, 2] != 0))
    assert not bool(jnp.any(views.capacity_overflow))

# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Retain identity conclusions established by an actual conditional response."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import observer_state
from rl.hsm_profiler import boundary_inspection
from rl.hsm_profiler import configuration
from rl.hsm_profiler import runtime as runtime_lib
from tests.src.rl.conventions.h_group import semantic_test_fixtures as cases
from tests.src.rl.conventions.h_group import test_finesse_resolution
from tests.src.rl.conventions.h_group import test_deferred_finesse_capacity


def _response_boundary(seed, independent):
    """Replay a real conditional response with an optional independent reason.

    Args:
        seed: Approved game whose conditional response is being inspected.
        independent: Whether a separate weak positive fact identifies the supplier.

    Returns:
        Runtime, focus owner and slot, and required lower identity index.
    """
    prefixes = {
        3: (43, 29, 12, 5, 4, 47, 0, 2, 29, 4, 0, 0, 2, 17, 21, 13),
        0: (28, 7, 9, 4, 14, 46, 4, 12, 5, 26, 16, 5, 0, 7, 4, 23,
            31, 6, 2, 7, 29, 7, 5, 2, 13, 0, 20),
    }
    runtime = runtime_lib.BoundaryRuntime(configuration.parse_args(
        ["--inspect-boundary", "--num-players", "5", "--seed", str(seed)]
    ), measure=False)
    for action in prefixes[seed]:
        runtime.advance(action)
    state = runtime.state
    owner, slot, lower = (2, 2, 1) if seed == 3 else (4, 1, 11)
    actor = int(jnp.argmax(runtime.authority.cur_player_idx))
    supplier = state.hand_card_ids[0, actor, 3]
    assert not bool(jnp.any(
        (state.good_touch_card_id[0] == supplier) & (state.good_touch_variant_bits[0] != 0)
    ))
    if independent:
        # Weak positive identity knowledge licenses the play without imposing a
        # second useful-copy promise that would itself exclude the fallback.
        bits = jnp.bitwise_or.reduce(jnp.where(
            state.variant_outer >= 0,
            jnp.uint32(1) << jnp.arange(state.variant_outer.shape[-1], dtype=jnp.uint32), 0,
        ), axis=-1)
        runtime.state = observer_state.insert_good_touch_facts(
            state, valid=jnp.asarray([True]), card_id=jnp.asarray([supplier]),
            identity_mask=jnp.asarray([1 << lower], jnp.uint32),
            variant_bits=bits,
            evidence_kind=jnp.asarray(int(hsm_types.EvidenceKind.WEAK_POSITIVE)),
        )
    return runtime, owner, slot, lower


@pytest.mark.jax
@pytest.mark.parametrize("seed,independent", [(3, False), (0, False), (3, True)])
def test_answered_conditional_finesse_establishes_the_higher_focus_identity(seed, independent):
    """Learn the higher focus only when the observed response needs that meaning.

    Args:
        seed: Approved red or green conditional-response scenario.
        independent: Whether the same play has a separate positive explanation.
    """
    runtime, owner, slot, lower = _response_boundary(seed, independent)
    state = runtime.state
    focus = state.hand_card_ids[0, owner, slot]
    before = {row["action_id"]: row for row in runtime.snapshot()["actions"]}
    assert before[7]["rules"]["finesse_response"]["follows"]
    assert before[7]["follows"] and not before[7]["violations"]
    current = (state.route_variant_bits[0] != 0) & (state.route_focus_card_id[0] == focus)
    pair = (1 << lower) | (1 << (lower + 1))
    assert bool(jnp.any(current & (state.route_identity_mask[0] == pair)))

    # A demonstrated response resolves the original fallback before public role
    # expiry; retaining a dead R2 alternative would erase that identity learning.
    runtime.advance(7)
    views, _ = cases.project_views(
        runtime.state, boundary_inspection.batch(runtime.authority),
        jnp.asarray([[8]]), runtime.topology, all_outer=True,
        variant_limit=hsm_types.MAX_OBSERVER_VARIANTS,
    )
    assert not bool(jnp.any(views.capacity_overflow))
    recipient = views.variant_active[0] & (views.outer_observer[0] == owner)
    assert bool(jnp.any(recipient))
    supported = jnp.bitwise_or.reduce(jnp.where(
        recipient, views.semantic_identity_masks[0, :, owner, slot], jnp.uint32(0)
    ))
    assert int(supported) == (pair if independent else 1 << (lower + 1))
    if independent:
        return
    if seed == 0:
        runtime.advance(2)
    after = {row["action_id"]: row for row in runtime.snapshot()["actions"]}
    clue = after[8 if seed == 3 else 25]
    assert clue["follows"] and not clue["violations"]
    assert clue["meaning_identities"]["delayed_play"] == ["R4" if seed == 3 else "G4"]


def _correlated_focus_support(machine, state, authority):
    """Read both hidden focus identities across Cathy's complete alternatives.

    Args:
        machine: Machine owning the original topology.
        state: Convention state after the actual public transition.
        authority: Matching public and literal boundary.

    Returns:
        Semantic identity masks of the newer three and older four.
    """
    views, _ = cases.project_views(
        state, authority, jnp.asarray([[0]]), machine.topology,
        all_outer=True, variant_limit=hsm_types.MAX_OBSERVER_VARIANTS,
    )
    assert not bool(jnp.any(views.capacity_overflow))
    recipient = views.variant_active[0] & (views.outer_observer[0] == 2)
    assert bool(jnp.any(recipient))
    # Union only this physical observer's surviving correlated interpretations.
    support = jnp.bitwise_or.reduce(jnp.where(
        recipient[:, None], views.semantic_identity_masks[0, :, 2], jnp.uint32(0)
    ), axis=0)
    return int(support[2]), int(support[0])


def _competing_response_boundary():
    """Reuse two original groups which can explain the same blind R2 response.

    Returns:
        Machine, authority, and compact state with one compressed response.
    """
    machine, authority, state = test_finesse_resolution._independent_connection_boundary(
        hsm_types.RouteKind.FINESSE, older_green=True
    )
    # The newer clue's blind response is compressed; the older clue can request
    # the same R2 independently. Neither group alone is established by its play.
    state = state.replace(
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 0, 0].set(
            hsm_types.RouteKind.CONDITIONAL_FINESSE
        ),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, 0, 0].set(-1),
    )
    return machine, authority, state


@pytest.mark.jax
def test_conditional_response_retains_competing_group_explanations():
    """Keep the response's disjunction until a later clue identifies its group."""
    machine, authority, state = _competing_response_boundary()
    expected = (4 | (1 << 17), 8 | (1 << 13))
    assert _correlated_focus_support(machine, state, authority) == expected
    after, response = cases.selected_turn(state, authority, 7, num_players=5)
    assert response.follows.tolist() == [True]
    assert response.capacity_overflow.tolist() == [False]
    assert _correlated_focus_support(machine, response.next_state, after) == expected

    # Identifying the older focus as G4 removes that group's R2 explanation.
    # The earlier observed play must then establish the newer clue's R3 branch.
    revealed, clue = cases.selected_turn(response.next_state, after, 10, num_players=5)
    assert _correlated_focus_support(machine, clue.next_state, revealed) == (4, 1 << 13)


@pytest.mark.jax
def test_conditional_response_expansion_overflow_preserves_original_relations():
    """Reject an incomplete response expansion without changing its old evidence."""
    machine, authority, state = _competing_response_boundary()
    state, _ = test_deferred_finesse_capacity._fill_unused_routes_with_saves(
        state, free_rows=0
    )
    # Independent singleton Save groups occupy storage without adding any new
    # explanation for R2 or changing the original response's classification.
    inspected = test_deferred_finesse_capacity.evaluate_actions(
        machine, state, authority, jnp.asarray([[7]]), jnp.asarray([[True]])
    )
    assert inspected.follows.tolist() == [[True]]
    assert inspected.capacity_overflow.tolist() == [[False]]
    after, response = cases.selected_turn(state, authority, 7, num_players=5)
    assert int(after.fireworks[0, 0].sum()) == 2
    assert response.capacity_overflow.tolist() == [True]
    assert response.next_state.capacity_overflow.tolist() == [True]
    assert response.follows.tolist() == [False]
    assert response.violations.tolist() == [False]
    # Public lifecycle may retire fulfilled planning stages. Failed expansion
    # preserves original focus alternatives and the established Finesse geometry.
    test_deferred_finesse_capacity._assert_protections_preserved(
        state, response.next_state, jnp.arange(state.route_variant_bits.shape[1])
    )
    assert jnp.array_equal(
        response.next_state.route_candidate_card_ids[0, 2], state.route_candidate_card_ids[0, 2]
    )


@pytest.mark.jax
def test_conditional_response_preserves_other_recipients_identity_alternatives():
    """Learn the answered focus without identifying unrelated visible recipients."""
    runtime, _, _, _ = _response_boundary(3, False)
    runtime.advance(7)
    runtime.advance(7)
    views, _ = cases.project_views(
        runtime.state, boundary_inspection.batch(runtime.authority),
        jnp.asarray([[40]]), runtime.topology, all_outer=True,
        variant_limit=hsm_types.MAX_OBSERVER_VARIANTS,
    )
    assert not bool(jnp.any(views.capacity_overflow))
    notes, _ = cases.observer_card_notes(views, 3)
    # Donald sees actual faces, but the projected knowledge of each recipient
    # must still respect that recipient's own hidden hand and clue alternatives.
    good_touch = int(hsm_types.CardNoteKind.GOOD_TOUCH)
    assert int(notes[4, 1, good_touch]) == (1 << 16) | (1 << 21)
    twos = (1 << 6) | (1 << 11) | (1 << 21)
    assert int(notes[2, 0, good_touch]) == twos
    assert int(notes[2, 1, good_touch]) == twos
    after = {row["action_id"]: row for row in runtime.snapshot()["actions"]}
    assert after[40]["meaning_identities"]["delayed_play"] == ["W3"]

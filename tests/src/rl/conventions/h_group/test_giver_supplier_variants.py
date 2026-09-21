# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Require supplier guarantees across the giver's surviving interpretations."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import action_projection
from rl.conventions.h_group import good_touch_semantics
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import semantic_model
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.conventions.h_group.established_play_test_support import (
    _rank_three_supplier_boundary,
)

_profile_actions = jax.jit(
    semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
)
_proof_context = jax.jit(
    good_touch_semantics.good_touch_context, static_argnames=("variant_count",)
)


def _profile_rank_three(machine, authority, state):
    """Inspect the real rank-three clue through the public profiled evaluator.

    Args:
        machine: Three-player HSM for the supplied boundary.
        authority: Physical boundary with Alice acting and Bob receiving.
        state: Retained interpretations for this boundary.

    Returns:
        Completed classification and evidence for the rank-three clue.
    """
    # Keep the proposed clue identical while varying what its giver can prove.
    return _profile_actions(
        state, authority, jnp.asarray([[22]]), jnp.asarray([[True]]),
        machine.topology,
    )


def _second_giver_interpretation(state, first, second):
    """Give Alice two different restrictions on her existing supplier slots.

    Args:
        state: Initialized boundary with three ordinary observer rows.
        first: Identity masks for supplier slots starting at slot one.
        second: Matching slot masks for the additional giver interpretation.

    Returns:
        State with two active Alice interpretations and unchanged other views.
    """
    # Guards describe hand slots, so they can swap the identity's supplier.
    guards = state.variant_guard_masks.at[0, 3].set(
        state.variant_guard_masks[0, 0]
    )
    guards = guards.at[0, 0, 1:1 + len(first)].set(
        jnp.asarray(first, dtype=jnp.uint32)
    ).at[0, 3, 1:1 + len(second)].set(jnp.asarray(second, dtype=jnp.uint32))
    return state.replace(
        variant_outer=state.variant_outer.at[0, 3].set(0),
        variant_guard_masks=guards,
    )


@pytest.mark.jax
def test_disagreeing_giver_interpretations_cannot_supply_delayed_colors():
    """Keep an immediate clue without borrowing either disputed connector."""
    # One interpretation supplies red two, the other blue two; neither color
    # is established across Alice's complete knowledge of her own hand.
    machine, authority = _rank_three_supplier_boundary(0)
    state = _second_giver_interpretation(
        machine.initialize(authority), [1 << 1], [1 << 21]
    )
    result = _profile_rank_three(machine, authority, state)

    assert result.result.capacity_overflow.tolist() == [[False]]
    assert result.result.follows.tolist() == [[True]]
    assert int(result.evidence.meaning_identities.immediate_play[0, 0]) == (
        (1 << 7) | (1 << 12)
    )
    assert int(result.evidence.meaning_identities.delayed_play[0, 0]) == 0


@pytest.mark.jax
def test_giver_agreement_can_use_different_cards_for_the_same_identity():
    """Preserve collectively established colors when their card positions swap."""
    # Both clued twos are ready; Alice knows their identities collectively even
    # though her two surviving interpretations disagree about their positions.
    machine, authority = _rank_three_supplier_boundary(0)
    twos = jax.nn.one_hot(1, 25) + jax.nn.one_hot(16, 25)
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 0, 1:3].set(
            jax.nn.one_hot(jnp.asarray([1, 16]), 25).reshape(2, 5, 5)
        ),
        card_knowledge=authority.card_knowledge.at[0, 0, 1:3].set(twos),
        ranks_revealed=authority.ranks_revealed.at[0, 0, 1:3, 1].set(1),
    )
    state = _second_giver_interpretation(
        machine.initialize(authority), [1 << 1, 1 << 16], [1 << 16, 1 << 1]
    )
    result = _profile_rank_three(machine, authority, state)

    assert result.result.capacity_overflow.tolist() == [[False]]
    assert result.result.follows.tolist() == [[True]]
    assert int(result.evidence.meaning_identities.delayed_play[0, 0]) == (
        (1 << 2) | (1 << 17)
    )
    assert result.evidence.direct_route.tolist() == [[True]]
    assert result.evidence.prompt_route.tolist() == [[False]]


@pytest.mark.jax
def test_speculative_giver_does_not_hide_a_valid_conditional_owner():
    """Remove an unsupported giver before counting eligible supplier owners."""
    # Bob's own ambiguous two can conditionally support his new three. Alice's
    # equally uncertain two must not make that legitimate owner look ambiguous.
    machine, authority = _rank_three_supplier_boundary(1)
    twos = jnp.isin(jnp.arange(25), jnp.asarray([1, 16, 21]))
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 0, 1].set(
            jax.nn.one_hot(1, 25).reshape(5, 5)
        ),
        card_knowledge=authority.card_knowledge.at[0, 0, 1].set(twos),
        ranks_revealed=authority.ranks_revealed.at[0, 0, 1, 1].set(1),
    )
    result = _profile_rank_three(machine, authority, machine.initialize(authority))

    assert result.result.capacity_overflow.tolist() == [[False]]
    assert result.result.follows.tolist() == [[True]]
    assert int(result.evidence.meaning_identities.delayed_play[0, 0]) == (
        (1 << 2) | (1 << 17) | (1 << 22)
    )
    assert result.evidence.direct_route.tolist() == [[True]]
    assert result.evidence.prompt_route.tolist() == [[False]]


@pytest.fixture(scope="module")
def giver_proof_rows():
    """Prepare real projected rows for agreement and incomplete-proof checks.

    Returns:
        Flattened safe views, boundary action facts, and their prepared context.
    """
    # Retain two Alice rows, two foreign observers, and one unused capacity row.
    machine, authority = _rank_three_supplier_boundary(0)
    state = machine.initialize(authority)
    state = state.replace(
        variant_outer=state.variant_outer.at[0, 3].set(0),
        variant_guard_masks=state.variant_guard_masks.at[0, 3].set(
            state.variant_guard_masks[0, 0]
        ),
    )
    views, _ = semantic_test_fixtures.project_views(
        state, authority, jnp.asarray([[22]]), machine.topology,
        all_outer=True, variant_limit=5,
    )
    view = action_projection.flatten_boundary_views(views)
    pre = action_projection._boundary_pre(view, jnp.zeros(5, dtype=jnp.int8))
    context = _proof_context(view, pre, variant_count=5)
    return view, pre, context


@pytest.mark.jax
@pytest.mark.parametrize(
    "incomplete", ["feasible", "context_overflow", "view_overflow"]
)
def test_incomplete_active_interpretation_removes_supplier_guarantees(
    giver_proof_rows, incomplete
):
    """Treat incomplete active knowledge as missing proof rather than agreement.

    Args:
        giver_proof_rows: Real projected rows with two active Alice variants.
        incomplete: Proof limitation imposed on Alice's second interpretation.
    """
    # Only the second Alice row fails; its first row must not stand in for it.
    view, pre, context = giver_proof_rows
    if incomplete == "feasible":
        context = context.replace(
            base_feasible=context.base_feasible.at[3].set(False)
        )
    elif incomplete == "context_overflow":
        context = context.replace(
            capacity_overflow=context.capacity_overflow.at[3].set(True)
        )
    else:
        view = view.replace(
            capacity_overflow=view.capacity_overflow.at[3].set(True)
        )
    masks = jnp.full((5, 2), (1 << 1) | (1 << 16), dtype=jnp.uint32)
    agreed = good_touch_semantics.agreed_actor_proof_masks(view, pre, context, masks)

    assert agreed[0].tolist() == [0, 0]
    assert agreed[3].tolist() == [0, 0]
    assert agreed[4].tolist() == [0, 0]


@pytest.mark.jax
def test_foreign_and_inactive_rows_cannot_contaminate_supplier_agreement(
    giver_proof_rows,
):
    """Ignore unrelated rows and leave inactive queries without any guarantee.

    Args:
        giver_proof_rows: Real projected rows with two active Alice variants.
    """
    # Foreign rows contradict Alice; inactive rows advertise every identity.
    # Neither can change the agreement between her two actual interpretations.
    view, pre, context = giver_proof_rows
    masks = jnp.zeros((5, 2), dtype=jnp.uint32).at[jnp.asarray([0, 3])].set(2)
    masks = masks.at[4].set(hsm_types.FULL_IDENTITY_MASK)
    agreed = good_touch_semantics.agreed_actor_proof_masks(view, pre, context, masks)

    assert agreed.tolist() == [[2, 2], [0, 0], [0, 0], [2, 2], [0, 0]]


@pytest.mark.jax
@pytest.mark.parametrize("observer", [0, 2], ids=["giver", "third-observer"])
def test_supplier_agreement_respects_observer_visibility(giver_proof_rows, observer):
    """Intersect unseen alternatives while keeping distinguishable views apart.

    Args:
        giver_proof_rows: Real projected rows with two active Alice variants.
        observer: Giver itself or a third observer whose own hand is visible.
    """
    # Disjoint own-hand alternatives are indistinguishable to their owner, but
    # describe distinct giver-visible hands when the observer is someone else.
    view, pre, context = giver_proof_rows
    domains = view.semantic_identity_masks.at[0, observer, 0].set(1)
    domains = domains.at[3, observer, 0].set(32)
    view = view.replace(
        outer_observer=view.outer_observer.at[jnp.asarray([0, 3])].set(observer),
        variant_active=view.variant_active.at[2].set(False),
        semantic_identity_masks=domains,
    )
    masks = jnp.zeros((5, 2), dtype=jnp.uint32).at[0].set(2).at[3].set(65536)
    agreed = good_touch_semantics.agreed_actor_proof_masks(view, pre, context, masks)

    expected = [[0, 0], [0, 0]] if observer == 0 else [[2, 2], [65536, 65536]]
    assert agreed[jnp.asarray([0, 3])].tolist() == expected

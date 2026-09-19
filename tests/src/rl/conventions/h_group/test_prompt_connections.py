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

from rl.conventions.h_group import authority as authority_lib
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import semantic_model
from tests.src.rl.conventions.h_group import (
    semantic_test_fixtures as semantic_cases,
)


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
    """Check that a new clue can reuse an already-promised Prompt.

    Read the waiting R2 supplier and its consumed useful-copy capacity in
    Cathy's view. Classify the proposed R3 connection and check that it follows
    with valid support and no overflow.
    """

    # Inspect a prospective clue reusing the promised Prompt and require no duplicate
    # cost.
    state, authority, topology = semantic_cases.future_prompt_reuse_case()
    action = jnp.asarray([[15]], dtype=jnp.int32)
    legal = jnp.asarray([[True]])
    views, _ = authority_lib.project_safe_actions(
        state,
        authority,
        action,
        topology,
        all_outer=True,
        variant_limit=3,
    )
    bob_r2 = int(state.hand_card_ids[0, 1, 1])

    assert (
        int(views.card_notes.masks[0, 2, 1, 1, hsm_types.CardNoteKind.PROMPT])
        == 2
    )
    assert bool(views.grounding.stable_promised[0, 2, bob_r2])
    assert int(views.grounding.recipient_promise_capacities[0, 2, 1]) == 0

    work = semantic_model._classify_action_matrix(
        state,
        authority,
        action,
        legal,
        topology,
        all_outer=True,
        variant_limit=3,
    )
    plan = work.variants.analysis.connection_plan
    cathy_supports_r3 = plan.valid[2] & (plan.identity_mask[2] == 1 << 2)

    assert work.result.follows.tolist() == [[True]]
    assert work.result.violations.tolist() == [[False]]
    assert work.result.capacity_overflow.tolist() == [[False]]
    assert bool(jnp.any(cathy_supports_r3))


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

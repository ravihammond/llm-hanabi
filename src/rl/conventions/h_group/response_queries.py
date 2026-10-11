# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check response evidence against complete existing clue explanations."""

import jax
import jax.numpy as jnp

from rl.conventions.h_group import group_choices
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group.grouped_query_cache import QueryDemand
from rl.conventions.h_group import grounding_batches
from rl.conventions.h_group import query_frames
from rl.conventions.h_group import route_state
from rl.conventions.h_group import observer_state


def _request_frame(original, live, views, game, variant, response):
    """Select the unchanged bank and hidden frame belonging to one request.

    Args:
        original: Original bank used for deferred supplier evidence.
        live: Live-retained bank used for response evidence.
        views: Original saved observer and actor matching witnesses.
        game: Original game coordinate.
        variant: Original observer coordinate.
        response: Whether this request explains the actor's response.

    Returns:
        Scalar selected bank, exact frame, literal witness, and modeled owner.
    """
    # A response hides the actor as well; deferred evidence hides only its observer.
    source = jax.tree.map(
        lambda before, retained: jnp.where(response, retained[game], before[game])[None],
        original, live,
    )
    bank = grouped_grounding.select_query_bank(source, jnp.int32(0), variant)
    grounding = views.grounding
    # Choose the original coordinates and witness together before adding axes.
    query = jax.tree.map(
        lambda observer, subject: jnp.where(
            response, subject[game, variant], observer[game, variant]
        ),
        query_frames.saved_query(grounding, "observer", views.outer_observer),
        query_frames.saved_query(grounding, "subject", views.subject_player),
    )
    prepared = query_frames.prepare_query(bank, query)
    return bank, prepared.frame, prepared.witness, query.owner


def _prove_request(
    original, live, views, supporting, eligible, played, index, *, self_hand_size, self_question,
):
    """Prove one response or deferred supplier through the same matcher callsite.

    Args:
        original: Original bank for deferred supplier requests.
        live: Live-retained bank for response requests.
        views: Original complete observer cohort and matching witnesses.
        supporting: Response prescriptions [B, V, R].
        eligible: Successful prerequisite routes [B, R].
        played: Original acting seats and played cards, each [B].
        index: Deferred requests followed by response requests on original axes.
        self_hand_size: Static real-hand width shared by both query phases.
        self_question: Shared phase choosing compact SELF or full foreign geometry.

    Returns:
        Supported routes, response witnesses, supplier candidates, and overflow.
    """
    # Keep original coordinates even when the response will later allocate children.
    variants = supporting.shape[1]
    size = supporting.shape[0] * variants
    response = index >= size
    game, variant = (index % size) // variants, index % variants
    bank, frame, literal, owner = _request_frame(original, live, views, game, variant, response)
    supports = supporting[game, variant]
    keys = route_state.group_keys(bank)[0]
    separate = route_state.group_masks(keys, supports)
    forced = jnp.where(response, separate, eligible[game])
    grounding = views.grounding
    result, witnesses = grouped_grounding.repair_query_frame(
        bank, frame, literal, grounding.program.physical[game][None],
        grounding.program.unreachable[game][None], owner,
        demand=QueryDemand.RESPONSE, forced_routes=forced,
        supporting_routes=supports, require_response=response,
        deferred_play=tuple(jnp.where(response, -1, value[game]) for value in played),
        self_hand_size=self_hand_size, self_question=self_question,
    )
    representatives, _, _, _, _ = group_choices._group_counts(
        keys, supports, jnp.zeros_like(supports), jnp.ones_like(keys), supports
    )
    # Any supported sibling can witness its group; normalize before choosing the
    # compact representative, whose own alternative need not have been selected.
    witnesses = route_state.group_masks(keys, witnesses)
    complete = result.feasible & ~result.overflow
    candidates = jnp.where(eligible[game] & complete, result.deferred_candidates, 0)
    return result.focus_masks != 0, witnesses & representatives, candidates, result.overflow


def _deferred_enabled(state, views, eligible, played):
    """Enable original observers whose successful prerequisite needs supplier proof.

    Args:
        state: Original bank before response filtering.
        views: Original active observer cohort.
        eligible: Original successful prerequisite route flags [B, R].
        played: Original acting seats and played cards, each [B].

    Returns:
        Enabled original observer coordinates [B, V].
    """
    # An observer cannot learn a hidden supplier merely from their own play.
    variants = views.variant_active.shape[1]
    enabled = views.variant_active & ~views.capacity_overflow
    enabled &= views.outer_observer != played[0][:, None]
    membership = observer_state.variant_membership(state.route_variant_bits, variants)
    return enabled & ~state.capacity_overflow[:, None] & jnp.any(
        membership & eligible[:, None], axis=-1
    )


def prove_responses(original, live, views, supporting, response_enabled, eligible, played):
    """Share complete traversal while retaining separate response and supplier proof.

    Args:
        original: Original bank for deferred supplier evidence.
        live: Live-retained bank for response evidence.
        views: Original matching witnesses on game and observer coordinates.
        supporting: Response prescriptions [B, V, R].
        response_enabled: Original observer response requests [B, V].
        eligible: Original prerequisite requests [B, R].
        played: Original acting seats and played cards, each [B].

    Returns:
        Response support/witness/overflow tuple and deferred candidates/overflow tuple.
    """
    # Both evidence kinds share preparation across the two numerical hand phases.
    # Absent supplier proofs remain vetoes rather than invented positive evidence.
    deferred_enabled = _deferred_enabled(original, views, eligible, played)
    enabled = jnp.concatenate((deferred_enabled.ravel(), response_enabled.ravel()))
    empty = jnp.zeros(original.route_identity_mask.shape[1:], jnp.uint8)
    neutral = (jnp.ones_like(empty, jnp.bool_), jnp.zeros_like(empty, jnp.bool_),
               empty, jnp.asarray(False))
    baseline = jax.tree.map(lambda value: jnp.broadcast_to(value, (enabled.size,) + value.shape), neutral)
    self_frames = jnp.concatenate((
        jnp.ones_like(deferred_enabled).ravel(),
        (views.subject_player == views.outer_observer).ravel(),
    ))

    def visit(index, *, self_hand_size, self_question):
        """Finish one enabled request before advancing to the next original frame.

        Args:
            index: Original flattened request coordinate.
            self_hand_size: Static real-hand width shared by both query phases.
            self_question: Numerical hand phase shared across the parallel games.

        Returns:
            Complete proof for this enabled original request.
        """
        # Every enabled request retains its original observer and evidence origin.
        return _prove_request(
            original, live, views, supporting, eligible, played, index,
            self_hand_size=self_hand_size, self_question=self_question,
        )

    supported, witnesses, candidates, overflow = grounding_batches.map_query_families(
        visit, enabled, self_frames, baseline, hand_size=original.hand_card_ids.shape[-1],
    )
    shape = response_enabled.shape
    size = response_enabled.size
    response = (supported[size:].reshape(shape + empty.shape),
                witnesses[size:].reshape(shape + empty.shape), overflow[size:].reshape(shape))
    candidates = candidates[:size].reshape(shape + empty.shape)
    deferred = (_agreed_deferred_candidates(candidates, views), overflow[:size].reshape(shape))
    return response, deferred


def supported_explanations(state, views, supporting, enabled):
    """Prove original response explanations through the shared evidence traversal.

    Args:
        state: Original live-retained bank.
        views: Original matching witnesses and observer cohort.
        supporting: Response prescriptions [B, V, R].
        enabled: Original observers requiring response proof [B, V].

    Returns:
        Compatible routes, explaining groups, and response overflow.
    """
    # Standalone callers request no supplier evidence, using the same core.
    absent = jnp.full(state.hand_card_ids.shape[:1], -1, jnp.int32)
    eligible = jnp.zeros_like(state.route_variant_bits, jnp.bool_)
    return prove_responses(state, state, views, supporting, enabled, eligible, (absent, absent))[0]


def deferred_suppliers(state, views, eligible, played):
    """Prove original deferred suppliers through the shared evidence traversal.

    Args:
        state: Original bank before response filtering.
        views: Original matching witnesses and observer cohort.
        eligible: Original successful prerequisite route flags [B, R].
        played: Original acting seats and played cards, each [B].

    Returns:
        Agreed original supplier candidates and deferred-only overflow.
    """
    # Standalone callers request no response filtering or observer partitioning.
    enabled = jnp.zeros_like(views.variant_active)
    supporting = jnp.zeros(enabled.shape + state.route_identity_mask.shape[1:], jnp.bool_)
    return prove_responses(state, state, views, supporting, enabled, eligible, played)[1]


def _agreed_deferred_candidates(evidence, views):
    """Require an observer's live interpretations to agree on the supplier.

    Args:
        evidence: Complete explanation agreement for each original variant.
        views: Original active variants and their physical outer observers.

    Returns:
        Supplier bits [B, V, R], empty where any live interpretation disagrees.
    """
    # Each observer has one public conclusion, even when their hidden hand still
    # admits several variants. A live interpretation without this duty vetoes it.
    variants = evidence.shape[1]

    def agree(index):
        """Intersect one observer's original live proofs without expanding banks.

        Args:
            index: Original flattened game and variant coordinate.

        Returns:
            Supplier bits shared by every live interpretation of this observer.
        """
        # Inactive interpretations are neutral, while overflow proves nothing.
        game, variant = index // variants, index % variants
        same = views.variant_active[game] & (
            views.outer_observer[game] == views.outer_observer[game, variant]
        )
        agreed = jnp.bitwise_and.reduce(jnp.where(
            same[:, None], evidence[game], jnp.uint8(255)
        ), axis=0)
        complete = jnp.any(same) & ~jnp.any(same & views.capacity_overflow[game])
        return jnp.where(complete, agreed, jnp.uint8(0))

    indices = jnp.arange(evidence.shape[0] * variants)
    return jax.lax.map(agree, indices).reshape(evidence.shape)

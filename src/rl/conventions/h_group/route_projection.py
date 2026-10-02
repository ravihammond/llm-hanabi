# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Read stored Route meanings and find the responses ready to play.

Check stored candidate cards against the identities still possible in each
observer view. Keep the supported meanings on those cards and mark the first
available candidate for the Route's current step as ready.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import promise_records
from rl.conventions.h_group import route_state
from rl.conventions.h_group import route_constraints


class RouteProjection(NamedTuple):
    """Store Route meanings and ready candidates for the current hands.

    Keep Play, Prompt, and Finesse identity sets for cards that remain in a
    connection. Store ready-response identity sets and the chosen candidate
    indices separately so callers can distinguish waiting meanings from the next
    expected play.

    Attributes:
        meanings: Packed retained identities shaped [B, V, P, H, 3], with final
            lanes ordered established Play, Prompt, and Finesse.
        ready_masks: Actionable identities in the same shape and lane order.
        effective_indices: First supported candidate index shaped [B, V, R];
            unavailable stages retain their stored index, and completed Routes
            use zero because they have no current prerequisite.
    """

    meanings: jax.Array
    ready_masks: jax.Array
    effective_indices: jax.Array


def _candidate_support(
    state: hsm_types.HSMState, support: jax.Array, cards: jax.Array,
    positions: jax.Array,
) -> jax.Array:
    """Look up each Route candidate's possible identities.

    Resolve each original card once, carrying observer interpretations as value
    dimensions. Restore the observer axis after reading the supported identities.

    Args:
        state: Current Stable Card IDs shaped [B, P, H].
        support: Packed semantic identity masks shaped [B, V, P, H].
        cards: Queried Stable Card IDs shaped [B, ...].
        positions: Prepared stable-card positions for the unchanged current hands.

    Returns:
        Identity masks shaped [B, V, ...], with zero for absent or unmatched
        cards.
    """

    # Observers share the same stable references while retaining separate values.
    values = route_state.gather_card_values(
        state.hand_card_ids, jnp.moveaxis(support, 1, -1), cards,
        prepared_positions=positions,
    )
    return jnp.moveaxis(values, -1, 1)


def _stage_candidates(
    state: hsm_types.HSMState, support: jax.Array, position: int,
    positions: jax.Array,
    candidate_bits: jax.Array | None = None,
) -> tuple[jax.Array, ...]:
    """Find supported candidates for one required Route step.

    Read the step's candidate cards, stored index, count, and required identity.
    Keep untried cards that can still have that identity in each observer view.
    Choose the first available candidate, or retain the stored index if none is
    available.

    Args:
        state: Current retained Routes and Stable Card IDs.
        support: Packed semantic hand support shaped [B, V, P, H].
        position: Static prerequisite index shared across stored Routes.
        positions: Prepared stable-card positions for the unchanged current hands.
        candidate_bits: Optional owner-relative choice support [B, V, R, K].

    Returns:
        A tuple (cards, required, available, effective). Cards are [B, R, H],
        required identity masks are [B, R], availability is [B, V, R, H], and
        effective indices are [B, V, R]. If none is supported, retain the stored
        candidate index; availability still records that no candidate qualifies.
    """

    # Read the step's candidate cards, stored index, count, and required identity.
    cards = route_state.stage_values(state.route_candidate_card_ids, position)
    stored = route_state.stage_values(state.route_candidate_indices, position)
    count = route_state.stage_values(state.route_candidate_counts, position)
    required = route_state.stage_values(state.route_prerequisite_identity_masks, position)
    candidates = jnp.arange(cards.shape[-1], dtype=jnp.int8)
    retained = route_state.retained_candidates(cards, stored, count)
    retained &= route_state.stage_values(route_constraints.eligible(state), position)
    supported = (
        _candidate_support(state, support, cards, positions) & required[:, None, :, None]
    ) != 0
    available = retained[:, None] & supported
    if candidate_bits is not None:
        bits = jnp.left_shift(jnp.uint8(1), candidates.astype(jnp.uint8))
        available &= (candidate_bits[..., position, None] & bits) != 0
    first = jnp.min(jnp.where(available, candidates, cards.shape[-1]), axis=-1)
    effective = jnp.where(first < cards.shape[-1], first, stored[:, None])
    return cards, required, available, effective


def _stage_meanings(
    state: hsm_types.HSMState,
    membership: jax.Array,
    remaining: jax.Array,
    position: int,
    candidates: tuple[jax.Array, ...],
    shape: tuple[int, ...],
) -> tuple[jax.Array, jax.Array]:
    """Build card meanings and readiness for one required step.

    Keep the unfinished steps belonging to each observer interpretation. Visit
    the Routes and add their required identities to supported candidate cards.
    Mark only the chosen candidate of the current step as ready to play.

    Args:
        state: Current Route state and Stable Card IDs.
        membership: Applicable variant memberships shaped [B, V, R].
        remaining: Prepared unfinished prerequisite flags shaped [B, R, K].
        position: Static prerequisite index shared across Routes.
        candidates: Ordered tuple returned by _stage_candidates for this stage.
        shape: Output hand shape (B, V, P, H).

    Returns:
        A tuple (meanings, ready) of packed identity masks shaped [B, V, P, H,
        3]. Only the current stage can contribute ready masks; waiting stages
        retain their meanings in established Play, Prompt, Finesse lane order.
    """

    # Keep the unfinished steps belonging to each observer interpretation.
    cards, required, available, effective = candidates
    remaining = route_state.stage_values(remaining, position)
    kind = route_state.stage_values(state.route_prerequisite_kinds, position)
    lanes = jnp.arange(3) + int(hsm_types.RouteKind.PLAY)
    applies = membership & remaining[:, None]
    current = position == state.route_cursor
    candidate_axis = jnp.arange(cards.shape[-1])
    selected = candidate_axis == effective[..., None]
    empty = jnp.zeros(shape + (3,), dtype=jnp.uint32)

    def collect(
        row: int, result: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        """Add one Route's meanings and ready response to the result.

        Find the Route's supported candidate cards in the current hands. Add its
        required identity under the matching Play, Prompt, or Finesse role. Add
        readiness only for the selected candidate when this is the Route's
        current step.

        Args:
            row: Scalar stored-Route index.
            result: Current (meanings, ready) mask tuple shaped [B, V, P, H, 3].

        Returns:
            The same-shaped tuple with this Route's applicable identities ORed
            in.
        """

        # Find the Route's supported candidate cards in the current hands.
        matches = (
            state.hand_card_ids[:, None, None]
            == cards[:, None, row, :, None, None]
        )
        retained = available[:, :, row, :, None, None] & matches
        found = jnp.any(retained, axis=2) & applies[:, :, row, None, None]
        ready = jnp.any(retained & selected[:, :, row, :, None, None], axis=2)
        ready &= (
            applies[:, :, row, None, None] & current[:, row, None, None, None]
        )
        lane = kind[:, row, None, None, None, None] == lanes
        mask = required[:, row, None, None, None, None]
        return (
            result[0] | jnp.where(found[..., None] & lane, mask, jnp.uint32(0)),
            result[1] | jnp.where(ready[..., None] & lane, mask, jnp.uint32(0)),
        )

    # Nonmembers add only zero masks; preserve original indices for live rows.
    return promise_records.apply_active_records(applies, collect, (empty, empty))


def project_routes(
    state: hsm_types.HSMState, support: jax.Array,
    candidate_bits: jax.Array | None = None,
) -> RouteProjection:
    """Read all remaining Route meanings without changing stored state.

    Find which observer interpretations belong to each Route and start with
    empty results. Visit every stored required-step position, combine its card
    meanings and readiness, and keep the candidate index chosen for each Route's
    current step.

    Args:
        state: Current retained Routes, memberships, and Stable Card IDs.
        support: Packed semantic hand support shaped [B, V, P, H].
        candidate_bits: Optional original candidates supported by complete
            compatible owner-frame group combinations, shaped [B, V, R, K].

    Returns:
        A RouteProjection over the first V stored observer variants. All
        remaining prerequisite stages contribute meanings; only current
        effective candidates contribute readiness. This projection does not
        advance persistent cursors.
    """

    # Find which observer interpretations belong to each Route and start with empty
    # results.
    variants = support.shape[1]
    membership = observer_state.variant_membership(
        state.route_variant_bits, variants
    )
    # Every stage uses the same original hands and unfinished prerequisites.
    positions = route_state.card_positions(state.hand_card_ids)
    remaining = route_state.remaining_prerequisites(state)
    empty = jnp.zeros(support.shape + (3,), dtype=jnp.uint32)
    indices = jnp.zeros(membership.shape, dtype=jnp.int8)

    def project(position: int, result: RouteProjection) -> RouteProjection:
        """Add one required-step position to the Route results.

        Find the supported candidates at this position and build their meanings
        and ready-response flags. Combine those flags with the accumulated
        result and copy the chosen index where this position is the current
        Route step.

        Args:
            position: Scalar prerequisite index visited by the fixed-bound loop.
            result: Current accumulated RouteProjection for the captured
                state/support.

        Returns:
            A new projection with this stage's meanings and current candidate
            indices.
        """

        # Find the supported candidates at this position and build their meanings and
        # ready-response flags.
        candidates = _stage_candidates(state, support, position, positions, candidate_bits)
        meanings, ready = _stage_meanings(
            state, membership, remaining, position, candidates, support.shape
        )
        current = position == state.route_cursor
        return RouteProjection(
            result.meanings | meanings,
            result.ready_masks | ready,
            jnp.where(
                current[:, None], candidates[3], result.effective_indices
            ),
        )

    return jax.lax.fori_loop(
        0,
        state.route_candidate_indices.shape[2],
        project,
        RouteProjection(empty, empty, indices),
    )

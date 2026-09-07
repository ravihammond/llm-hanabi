"""Shared retained connection meanings and current response readiness."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .perspective_state import _variant_membership
from .route_state import gather_card_values, remaining_prerequisites
from .types import HSMState, RouteKind


class RouteProjection(NamedTuple):
    """Transient Play, Prompt, and Finesse masks and effective cursors."""

    meanings: jax.Array
    ready_masks: jax.Array
    effective_indices: jax.Array


def _candidate_support(
    state: HSMState, support: jax.Array, cards: jax.Array
) -> jax.Array:
    """Gather candidate identities in each observer variant."""

    batch_size, variants = support.shape[:2]
    hands = jnp.broadcast_to(state.hand_card_ids[:, None], support.shape)
    candidates = jnp.broadcast_to(
        cards[:, None], (batch_size, variants) + cards.shape[1:]
    )
    values = gather_card_values(
        hands.reshape(batch_size * variants, *hands.shape[2:]),
        support.reshape(batch_size * variants, *support.shape[2:]),
        candidates.reshape(batch_size * variants, *cards.shape[1:]),
    )
    return values.reshape(candidates.shape)


def _stage_candidates(
    state: HSMState, support: jax.Array, position: int
) -> tuple[jax.Array, ...]:
    """Select the first supported candidate without collapsing alternatives."""

    cards = state.route_candidate_card_ids[:, :, position]
    stored = state.route_candidate_indices[:, :, position]
    count = state.route_candidate_counts[:, :, position]
    required = state.route_prerequisite_identity_masks[:, :, position]
    candidates = jnp.arange(cards.shape[-1], dtype=jnp.int8)
    retained = (candidates >= stored[..., None]) & (candidates < count[..., None])
    supported = (
        _candidate_support(state, support, cards) & required[:, None, :, None]
    ) != 0
    available = retained[:, None] & supported & (cards[:, None] >= 0)
    first = jnp.min(jnp.where(available, candidates, cards.shape[-1]), axis=-1)
    effective = jnp.where(first < cards.shape[-1], first, stored[:, None])
    return cards, required, available, effective


def _stage_meanings(
    state: HSMState,
    membership: jax.Array,
    position: int,
    candidates: tuple[jax.Array, ...],
    shape: tuple[int, ...],
) -> tuple[jax.Array, jax.Array]:
    """Project retained candidates and the currently actionable candidate."""

    cards, required, available, effective = candidates
    remaining = remaining_prerequisites(state)[:, :, position]
    kind = state.route_prerequisite_kinds[:, :, position]
    lanes = jnp.arange(3) + int(RouteKind.PLAY)
    applies = membership & remaining[:, None]
    current = position == state.route_cursor
    candidate_axis = jnp.arange(cards.shape[-1])
    selected = candidate_axis == effective[..., None]
    empty = jnp.zeros(shape + (3,), dtype=jnp.uint32)

    def collect(row: int, result: tuple[jax.Array, jax.Array]):
        matches = (
            state.hand_card_ids[:, None, None] == cards[:, None, row, :, None, None]
        )
        retained = available[:, :, row, :, None, None] & matches
        found = jnp.any(retained, axis=2) & applies[:, :, row, None, None]
        ready = jnp.any(retained & selected[:, :, row, :, None, None], axis=2)
        ready &= applies[:, :, row, None, None] & current[:, row, None, None, None]
        lane = kind[:, row, None, None, None, None] == lanes
        mask = required[:, row, None, None, None, None]
        return (
            result[0] | jnp.where(found[..., None] & lane, mask, jnp.uint32(0)),
            result[1] | jnp.where(ready[..., None] & lane, mask, jnp.uint32(0)),
        )

    return jax.lax.fori_loop(0, cards.shape[1], collect, (empty, empty))


def project_routes(state: HSMState, support: jax.Array) -> RouteProjection:
    """Derive waiting meanings and current response indices in one traversal."""

    variants = support.shape[1]
    membership = _variant_membership(state.route_variant_bits, variants)
    empty = jnp.zeros(support.shape + (3,), dtype=jnp.uint32)
    indices = jnp.zeros(membership.shape, dtype=jnp.int8)

    def project(position: int, result: RouteProjection) -> RouteProjection:
        candidates = _stage_candidates(state, support, position)
        meanings, ready = _stage_meanings(
            state, membership, position, candidates, support.shape
        )
        current = position == state.route_cursor
        return RouteProjection(
            result.meanings | meanings,
            result.ready_masks | ready,
            jnp.where(current[:, None], candidates[3], result.effective_indices),
        )

    return jax.lax.fori_loop(
        0,
        state.route_candidate_indices.shape[2],
        project,
        RouteProjection(empty, empty, indices),
    )

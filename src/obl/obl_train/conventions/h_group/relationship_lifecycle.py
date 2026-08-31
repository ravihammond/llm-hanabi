"""Public lifecycle for compact observer-tagged Routes."""

from __future__ import annotations

import jax.numpy as jnp

from .route_state import CurrentRoutes, card_owner_and_slot, current_routes
from .types import (
    MAX_CARDS,
    MAX_PREREQUISITES,
    NUM_IDENTITIES,
    ActionKind,
    HSMState,
    RouteKind,
    _PublicTransition,
)


def _clear_rows(summary: HSMState, clear: jnp.ndarray) -> HSMState:
    """Reclaim all storage belonging to selected complete Route rows."""

    keep = ~clear
    fields = {
        "route_variant_bits": jnp.where(keep, summary.route_variant_bits, 0),
        "route_focus_card_id": jnp.where(keep, summary.route_focus_card_id, -1),
        "route_identity_mask": jnp.where(keep, summary.route_identity_mask, 0),
        "route_final_kind": jnp.where(keep, summary.route_final_kind, 0),
        "route_candidate_card_ids": jnp.where(
            keep[..., None, None], summary.route_candidate_card_ids, -1
        ),
        "route_candidate_counts": jnp.where(
            keep[..., None], summary.route_candidate_counts, 0
        ),
        "route_candidate_indices": jnp.where(
            keep[..., None], summary.route_candidate_indices, 0
        ),
        "route_prerequisite_identity_masks": jnp.where(
            keep[..., None], summary.route_prerequisite_identity_masks, 0
        ),
        "route_prerequisite_kinds": jnp.where(
            keep[..., None], summary.route_prerequisite_kinds, 0
        ),
        "route_prerequisite_owners": jnp.where(
            keep[..., None], summary.route_prerequisite_owners, -1
        ),
        "route_prerequisite_count": jnp.where(
            keep, summary.route_prerequisite_count, 0
        ),
        "route_cursor": jnp.where(keep, summary.route_cursor, 0),
    }
    return summary.replace(**fields)


def _fulfilled_prerequisites(summary: HSMState, fireworks: jnp.ndarray) -> jnp.ndarray:
    """Return stored prerequisites already installed in public fireworks."""

    masks = summary.route_prerequisite_identity_masks
    identity_bits = jnp.left_shift(
        jnp.uint32(1), jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    )
    supported = (masks[..., None] & identity_bits) != 0
    identities = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    heights = fireworks[:, None, None, identities // 5]
    complete = heights > identities[None, None, None, :] % 5
    return (masks != 0) & jnp.all(~supported | complete, axis=3)


def _public_cursor(summary: HSMState, fireworks: jnp.ndarray) -> jnp.ndarray:
    """Find the first prerequisite not complete in public fireworks."""

    positions = jnp.arange(MAX_PREREQUISITES, dtype=jnp.int8)
    required = positions < summary.route_prerequisite_count[..., None]
    pending = required & ~_fulfilled_prerequisites(summary, fireworks)
    first = jnp.min(jnp.where(pending, positions, MAX_PREREQUISITES), axis=2)
    return jnp.minimum(first, summary.route_prerequisite_count).astype(jnp.int8)


def _required_identity(summary: HSMState) -> jnp.ndarray:
    """Gather the identity mask prescribed at each current Route cursor."""

    cursor = jnp.clip(summary.route_cursor.astype(jnp.int32), 0, MAX_PREREQUISITES - 1)
    return jnp.take_along_axis(
        summary.route_prerequisite_identity_masks, cursor[..., None], axis=2
    )[..., 0]


def _candidate_progress(
    summary: HSMState,
    routes: CurrentRoutes,
    applicable: jnp.ndarray,
    selected: jnp.ndarray,
    transition: _PublicTransition,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Advance a wrong Prompt to its next retained candidate when possible."""

    safe_identity = jnp.clip(
        transition.revealed_identity.astype(jnp.int32), 0, NUM_IDENTITIES - 1
    )
    revealed_bit = jnp.left_shift(jnp.uint32(1), safe_identity)
    matches = (_required_identity(summary) & revealed_bit[:, None]) != 0
    prompt = routes.kind == int(RouteKind.PROMPT)
    wrong = applicable & selected & prompt & transition.play_successful[:, None]
    wrong &= ~matches
    cursor = jnp.clip(summary.route_cursor.astype(jnp.int32), 0, MAX_PREREQUISITES - 1)
    index = jnp.take_along_axis(
        summary.route_candidate_indices, cursor[..., None], axis=2
    )[..., 0]
    count = jnp.take_along_axis(
        summary.route_candidate_counts, cursor[..., None], axis=2
    )[..., 0]
    advance = wrong & (index + 1 < count)
    positions = jnp.arange(MAX_PREREQUISITES, dtype=jnp.int32)
    update = advance[..., None] & (positions == cursor[..., None])
    indices = jnp.where(
        update,
        summary.route_candidate_indices + jnp.int8(1),
        summary.route_candidate_indices,
    )
    return advance, indices.astype(jnp.int8), matches


def _ended_routes(
    summary: HSMState,
    routes: CurrentRoutes,
    applicable: jnp.ndarray,
    selected: jnp.ndarray,
    card_id: jnp.ndarray,
    candidate_advance: jnp.ndarray,
    matches: jnp.ndarray,
    transition: _PublicTransition,
) -> jnp.ndarray:
    """Return complete Route rows resolved, invalidated, or expired now."""

    connection = routes.kind >= int(RouteKind.PROMPT)
    save = routes.kind == int(RouteKind.SAVE)
    selected_save = (
        applicable & save & (summary.route_focus_card_id == card_id[:, None])
    )
    direct = applicable & (routes.kind == int(RouteKind.PLAY)) & selected
    bad_connection = (
        applicable
        & connection
        & selected
        & (
            ~transition.play_successful[:, None]
            | ((routes.kind == int(RouteKind.FINESSE)) & ~matches)
            | ((routes.kind == int(RouteKind.PROMPT)) & ~matches & ~candidate_advance)
        )
    )
    expired = applicable & connection & ~selected
    return selected_save | direct | bad_connection | expired


def advance_route_lifecycle(
    summary: HSMState,
    actor: jnp.ndarray,
    action_kind: jnp.ndarray,
    card_id: jnp.ndarray,
    transition: _PublicTransition,
) -> HSMState:
    """Advance, resolve, invalidate, or expire Routes from one public event."""

    zero_variant = jnp.zeros((summary.hand_card_ids.shape[0],), dtype=jnp.int32)
    routes = current_routes(summary, zero_variant)
    active = summary.route_variant_bits != 0
    applicable = (
        active & transition.accepted[:, None] & (routes.owner == actor[:, None])
    )
    selected = (action_kind[:, None] == int(ActionKind.PLAY)) & (
        routes.candidate_card_id == card_id[:, None]
    )
    advance, indices, matches = _candidate_progress(
        summary, routes, applicable, selected, transition
    )
    ended = _ended_routes(
        summary,
        routes,
        applicable,
        selected,
        card_id,
        advance,
        matches,
        transition,
    )
    cursor = _public_cursor(summary, transition.public_fireworks)
    cursor = jnp.where(active & ~ended, cursor, summary.route_cursor)
    changed = summary.replace(route_candidate_indices=indices, route_cursor=cursor)
    return _clear_rows(changed, ended)


def _remaining_candidate_exists(summary: HSMState) -> jnp.ndarray:
    """Return whether every remaining prerequisite has a live owner candidate."""

    cards = summary.route_candidate_card_ids
    owner, _ = card_owner_and_slot(summary.hand_card_ids)
    safe_cards = jnp.clip(cards, 0, MAX_CARDS - 1)
    batch = jnp.arange(summary.hand_card_ids.shape[0], dtype=jnp.int32)[
        :, None, None, None
    ]
    card_owner = owner[batch, safe_cards]
    expected = summary.route_prerequisite_owners[..., None]
    candidate = jnp.arange(cards.shape[3], dtype=jnp.int8)
    not_tried = candidate >= summary.route_candidate_indices[..., None]
    valid = (cards >= 0) & (card_owner == expected) & not_tried
    return jnp.any(valid, axis=3)


def retract_impossible_routes(summary: HSMState) -> HSMState:
    """Reclaim Routes whose focus or remaining candidates left current hands."""

    owner, _ = card_owner_and_slot(summary.hand_card_ids)
    safe_focus = jnp.clip(summary.route_focus_card_id, 0, MAX_CARDS - 1)
    batch = jnp.arange(summary.hand_card_ids.shape[0], dtype=jnp.int32)[:, None]
    focus_live = owner[batch, safe_focus] >= 0
    positions = jnp.arange(MAX_PREREQUISITES, dtype=jnp.int8)
    remaining = (positions >= summary.route_cursor[..., None]) & (
        positions < summary.route_prerequisite_count[..., None]
    )
    missing = jnp.any(remaining & ~_remaining_candidate_exists(summary), axis=2)
    impossible = (summary.route_variant_bits != 0) & (~focus_live | missing)
    return _clear_rows(summary, impossible)

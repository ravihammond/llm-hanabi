"""Bounded public lifecycle for retained H-Group relationships."""

from __future__ import annotations

import jax.numpy as jnp

from reward_types import (
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    MAX_PREREQUISITES,
    NUM_IDENTITIES,
    ActionKind,
    CardZone,
    PostActionEvidence,
    PreActionEvidence,
    ROUTE_EXPECTS_PLAY_TABLE,
    ROUTE_IS_SAVE_TABLE,
    ROUTE_PRIORITY_TABLE,
    RewardSummary,
    RouteKind,
)


def _gather_stage_fields(
    summary: RewardSummary,
    cursor: jnp.ndarray,
    candidate_indices: jnp.ndarray,
) -> tuple[jnp.ndarray, ...]:
    """Gather kind, owner, and selected candidate for each route cursor."""

    safe_cursor = jnp.clip(cursor.astype(jnp.int32), 0, MAX_PREREQUISITES - 1)
    kinds = jnp.take_along_axis(
        summary.route_prerequisite_kinds, safe_cursor[..., None], axis=2
    )[..., 0]
    owners = jnp.take_along_axis(
        summary.route_prerequisite_owners, safe_cursor[..., None], axis=2
    )[..., 0]
    candidates = jnp.take_along_axis(
        summary.route_candidate_card_ids,
        safe_cursor[..., None, None],
        axis=2,
    )[..., 0, :]
    index = jnp.take_along_axis(candidate_indices, safe_cursor[..., None], axis=2)[
        ..., 0
    ]
    card = jnp.take_along_axis(
        candidates,
        jnp.clip(index, 0, MAX_HAND_SIZE - 1)[..., None].astype(jnp.int32),
        axis=2,
    )[..., 0]
    return kinds, owners, card


def _fulfilled_prerequisites(
    fireworks: jnp.ndarray, summary: RewardSummary
) -> jnp.ndarray:
    """Return prerequisites already proven complete by public fireworks."""

    masks = summary.route_prerequisite_identity_masks
    identities = jnp.argmax(
        ((masks[..., None] >> jnp.arange(NUM_IDENTITIES)) & 1).astype(jnp.int8),
        axis=3,
    )
    colors = identities // 5
    ranks = identities % 5
    heights = jnp.take_along_axis(
        fireworks[:, None, :], colors.astype(jnp.int32), axis=2
    )
    return (masks != 0) & (heights > ranks)


def _public_cursor(summary: RewardSummary, fireworks: jnp.ndarray) -> jnp.ndarray:
    """Find the first prerequisite not yet reflected in public fireworks."""

    q_axis = jnp.arange(MAX_PREREQUISITES, dtype=jnp.int8)
    required = q_axis[None, None, :] < summary.route_prerequisite_count[..., None]
    pending = required & ~_fulfilled_prerequisites(fireworks, summary)
    first_pending = jnp.min(
        jnp.where(pending, q_axis[None, None, :], MAX_PREREQUISITES), axis=2
    )
    return jnp.minimum(first_pending, summary.route_prerequisite_count).astype(jnp.int8)


def _route_event_facts(
    summary: RewardSummary,
    pre: PreActionEvidence,
    post: PostActionEvidence,
) -> tuple[jnp.ndarray, ...]:
    """Gather event facts shared by all lifecycle outcomes."""

    applicable = (
        summary.route_active
        & (summary.route_owner == pre.actor[:, None])
        & post.accepted[:, None]
    )
    selected = (pre.action_kind[:, None] == int(ActionKind.PLAY)) & (
        pre.card_id[:, None] == summary.route_candidate_card_id
    )
    cursor = jnp.clip(summary.route_cursor.astype(jnp.int32), 0, MAX_PREREQUISITES - 1)
    required = jnp.take_along_axis(
        summary.route_prerequisite_identity_masks, cursor[..., None], axis=2
    )[..., 0]
    connection = summary.route_kind >= int(RouteKind.PROMPT)
    required = jnp.where(connection, required, summary.route_identity_mask)
    safe_identity = jnp.clip(post.revealed_identity, 0, NUM_IDENTITIES - 1)
    revealed_bit = jnp.left_shift(jnp.uint32(1), safe_identity.astype(jnp.uint32))
    matches = (required & revealed_bit[:, None]) != 0
    success = selected & post.play_successful[:, None]
    return applicable, selected, connection, matches, success


def _event_outcomes(
    summary: RewardSummary,
    pre: PreActionEvidence,
    post: PostActionEvidence,
    *,
    applicable: jnp.ndarray,
    selected: jnp.ndarray,
    connection: jnp.ndarray,
    matches: jnp.ndarray,
    success: jnp.ndarray,
) -> tuple[jnp.ndarray, ...]:
    """Return candidate progress and terminal route outcomes for one event."""

    is_prompt = summary.route_kind == int(RouteKind.PROMPT)
    is_finesse = summary.route_kind == int(RouteKind.FINESSE)
    is_save = ROUTE_IS_SAVE_TABLE[summary.route_kind.astype(jnp.int32)]
    expects_play = ROUTE_EXPECTS_PLAY_TABLE[summary.route_kind.astype(jnp.int32)]
    cursor = jnp.clip(summary.route_cursor.astype(jnp.int32), 0, MAX_PREREQUISITES - 1)
    current_index = jnp.take_along_axis(
        summary.route_candidate_indices, cursor[..., None], axis=2
    )[..., 0]
    current_count = jnp.take_along_axis(
        summary.route_candidate_counts, cursor[..., None], axis=2
    )[..., 0]
    wrong_prompt = applicable & is_prompt & success & ~matches
    candidate_advance = wrong_prompt & (current_index + 1 < current_count)
    q_axis = jnp.arange(MAX_PREREQUISITES, dtype=jnp.int32)
    update_index = candidate_advance[..., None] & (q_axis == cursor[..., None])
    candidate_indices = jnp.where(
        update_index,
        summary.route_candidate_indices + 1,
        summary.route_candidate_indices,
    ).astype(jnp.int8)
    selected_saved_card = (
        applicable
        & is_save
        & (pre.card_id[:, None] == summary.route_focus_card_id)
        & (pre.action_kind[:, None] <= int(ActionKind.PLAY))
    )
    save_resolved = selected_saved_card & success & matches
    save_invalid = selected_saved_card & ~save_resolved
    direct = applicable & expects_play & ~connection & ~is_save & selected
    direct_resolved = direct & success & matches
    invalid_response = (
        applicable
        & connection
        & selected
        & (
            ~post.play_successful[:, None]
            | (is_finesse & ~matches)
            | (wrong_prompt & ~candidate_advance)
        )
    )
    invalid = (direct & ~direct_resolved) | invalid_response | save_invalid
    expired = applicable & connection & ~selected
    resolved = direct_resolved | save_resolved
    return (
        candidate_advance,
        candidate_indices,
        invalid,
        expired,
        resolved,
        invalid | expired | resolved,
    )


def advance_route_lifecycle(
    summary: RewardSummary,
    pre: PreActionEvidence,
    post: PostActionEvidence,
) -> RewardSummary:
    """Advance, resolve, invalidate, or expire routes from one public event."""

    applicable, selected, connection, matches, success = _route_event_facts(
        summary, pre, post
    )
    (
        candidate_advance,
        candidate_indices,
        invalid,
        expired,
        resolved,
        ended,
    ) = _event_outcomes(
        summary,
        pre,
        post,
        applicable=applicable,
        selected=selected,
        connection=connection,
        matches=matches,
        success=success,
    )

    public_cursor = _public_cursor(summary, post.fireworks)
    stage_advance = (
        summary.route_active
        & (summary.route_prerequisite_count > 0)
        & (public_cursor > summary.route_cursor)
        & ~ended
    )
    ready_focus = stage_advance & (public_cursor >= summary.route_prerequisite_count)
    next_kind, next_owner, next_card = _gather_stage_fields(
        summary, public_cursor, candidate_indices
    )
    _, _, current_card = _gather_stage_fields(
        summary, summary.route_cursor, candidate_indices
    )
    batch = jnp.arange(summary.turn.shape[0], dtype=jnp.int32)[:, None]
    safe_focus = jnp.clip(summary.route_focus_card_id, 0, MAX_CARDS - 1)
    focus_owner = summary.card_owner[batch, safe_focus]
    new_kind = jnp.where(ready_focus, int(RouteKind.PLAY), next_kind)
    changed_kind = jnp.where(stage_advance, new_kind, summary.route_kind)
    changed_owner = jnp.where(
        ready_focus,
        focus_owner,
        jnp.where(stage_advance, next_owner, summary.route_owner),
    )
    changed_card = jnp.where(
        ready_focus,
        summary.route_focus_card_id,
        jnp.where(
            stage_advance,
            next_card,
            jnp.where(candidate_advance, current_card, summary.route_candidate_card_id),
        ),
    )
    return summary.replace(
        route_active=summary.route_active & ~ended,
        route_expired=summary.route_expired | expired,
        route_resolved=summary.route_resolved | resolved,
        route_invalid=summary.route_invalid | invalid,
        route_kind=changed_kind.astype(jnp.uint8),
        route_priority=jnp.where(
            stage_advance,
            ROUTE_PRIORITY_TABLE[new_kind.astype(jnp.int32)],
            summary.route_priority,
        ).astype(jnp.uint8),
        route_owner=changed_owner.astype(jnp.int8),
        route_candidate_card_id=changed_card.astype(jnp.int8),
        route_candidate_indices=candidate_indices,
        route_cursor=jnp.where(stage_advance, public_cursor, summary.route_cursor),
    )


def _candidate_viability(summary: RewardSummary) -> jnp.ndarray:
    """Return whether each stored prerequisite retains a legal candidate."""

    cards = summary.route_candidate_card_ids
    safe_cards = jnp.clip(cards.astype(jnp.int32), 0, MAX_CARDS - 1)
    owners = jnp.broadcast_to(summary.route_prerequisite_owners[..., None], cards.shape)
    safe_owners = jnp.clip(owners.astype(jnp.int32), 0, MAX_PLAYERS - 1)
    batch = jnp.arange(summary.turn.shape[0], dtype=jnp.int32)[:, None, None, None]
    domains = summary.literal_identity_masks[batch, safe_owners, safe_cards]
    in_hand = summary.card_zone[batch, safe_cards] == int(CardZone.HAND)
    owner_matches = summary.card_owner[batch, safe_cards] == owners
    supports = (domains & summary.route_prerequisite_identity_masks[..., None]) != 0
    candidate_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int8)
    not_tried = candidate_axis >= summary.route_candidate_indices[..., None]
    valid = (cards >= 0) & in_hand & owner_matches & supports & not_tried
    return jnp.any(valid, axis=3)


def retract_impossible_routes(summary: RewardSummary) -> RewardSummary:
    """Invalidate active routes whose retained public obligations became impossible."""

    q_axis = jnp.arange(MAX_PREREQUISITES, dtype=jnp.int8)
    remaining = (q_axis[None, None, :] >= summary.route_cursor[..., None]) & (
        q_axis[None, None, :] < summary.route_prerequisite_count[..., None]
    )
    remaining &= ~_fulfilled_prerequisites(summary.fireworks, summary)
    missing_prerequisite = jnp.any(remaining & ~_candidate_viability(summary), axis=2)

    batch = jnp.arange(summary.turn.shape[0], dtype=jnp.int32)[:, None]
    safe_focus = jnp.clip(summary.route_focus_card_id, 0, MAX_CARDS - 1)
    focus_in_hand = summary.card_zone[batch, safe_focus] == int(CardZone.HAND)
    focus_owner = summary.card_owner[batch, safe_focus]
    focus_domain = summary.literal_identity_masks[
        batch, jnp.clip(focus_owner, 0, MAX_PLAYERS - 1), safe_focus
    ]
    focus_viable = (
        (summary.route_focus_card_id >= 0)
        & focus_in_hand
        & ((focus_domain & summary.route_identity_mask) != 0)
    )
    impossible = summary.route_active & (~focus_viable | missing_prerequisite)
    return summary.replace(
        route_active=summary.route_active & ~impossible,
        route_invalid=summary.route_invalid | impossible,
    )

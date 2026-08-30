"""Exact fixed-shape Good Touch projection for forward clue classification."""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct

from .types import (
    FULL_IDENTITY_MASK,
    MAX_CARDS,
    NUM_IDENTITIES,
    ActionKind,
    CardZone,
    _PreAction,
    HSMState,
)
from .route_state import effective_gotten
from .trash_semantics import trash_identity_mask

_COPY_COUNTS = jnp.asarray([3, 2, 2, 2, 1] * 5, dtype=jnp.int8)
_IDENTITY_BITS = jnp.left_shift(
    jnp.uint32(1), jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
)


@struct.dataclass
class GoodTouchClueGeometry:
    """One or many fixed-shape clues with a final five-slot hand axis."""

    valid: jnp.ndarray
    target_player: jnp.ndarray
    card_ids: jnp.ndarray
    source_identity_masks: jnp.ndarray
    recipient_identity_masks: jnp.ndarray
    touched: jnp.ndarray
    newly_touched: jnp.ndarray
    focus_slot: jnp.ndarray


@struct.dataclass
class GoodTouchProjection:
    """Complete selected-clue Good Touch facts.

    ``useful_identity_masks`` uses view 0 for the recipient and view 1 for
    every outside observer. Card-indexed fields use target-hand slots.
    """

    follow: jnp.ndarray
    violation: jnp.ndarray
    focus_bad: jnp.ndarray
    side_bad_by_card: jnp.ndarray
    known_trash_by_card: jnp.ndarray
    useful_identity_masks: jnp.ndarray
    source_accepted: jnp.ndarray


@struct.dataclass
class GoodTouchContext:
    """Hand feasibility and Trash facts shared across candidate clues."""

    actor_card_ids: jnp.ndarray
    actor_identity_domains: jnp.ndarray
    actor_card_valid: jnp.ndarray
    remaining_copy_capacities: jnp.ndarray
    base_feasible: jnp.ndarray
    existing_gotten_counts: jnp.ndarray
    trash_identity_mask: jnp.ndarray


def hall_feasible(
    domains: jnp.ndarray,
    card_valid: jnp.ndarray,
    capacities: jnp.ndarray,
) -> jnp.ndarray:
    """Return capacitated Hall feasibility for at most five hidden cards."""

    hand_size = domains.shape[-1]
    subsets = (
        jnp.arange(1 << hand_size, dtype=jnp.uint8)[:, None]
        & jnp.left_shift(jnp.uint8(1), jnp.arange(hand_size, dtype=jnp.uint8)[None, :])
    ) != 0
    selected = subsets.reshape((1,) * (domains.ndim - 1) + subsets.shape)
    valid = card_valid[..., None, :] & selected
    union = jnp.bitwise_or.reduce(
        jnp.where(valid, domains[..., None, :], jnp.uint32(0)), axis=-1
    )
    supported_identity = (union[..., None] & _IDENTITY_BITS) != 0
    available = jnp.sum(
        supported_identity * capacities[..., None, :], axis=-1, dtype=jnp.int16
    )
    required = jnp.sum(valid, axis=-1, dtype=jnp.int16)
    nonempty = jnp.all(~card_valid | (domains != 0), axis=-1)
    return nonempty & jnp.all(available >= required, axis=-1)


def _remaining_copy_capacity(
    summary: HSMState,
    pre: _PreAction,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return actor-hidden copy capacities and their consistency proof."""

    identities = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    colors = identities // 5
    ranks = identities % 5
    played = summary.fireworks[:, colors] > ranks[None, :]
    actor = jnp.clip(pre.actor.astype(jnp.int32), 0, summary.hand_card_ids.shape[1] - 1)
    exact = (pre.observer_identity_masks != 0) & (
        pre.observer_identity_masks & (pre.observer_identity_masks - jnp.uint32(1)) == 0
    )
    visible_other = (
        summary.card_valid
        & (summary.card_zone == int(CardZone.HAND))
        & (summary.card_owner != actor[:, None])
        & exact
    )
    visible_counts = jnp.sum(
        visible_other[:, :, None]
        & (pre.observer_identity_masks[:, :, None] == _IDENTITY_BITS[None, None, :]),
        axis=1,
        dtype=jnp.int8,
    )
    raw = (
        _COPY_COUNTS[None, :]
        - summary.discard_counts.astype(jnp.int8)
        - played.astype(jnp.int8)
        - visible_counts
    )
    return jnp.maximum(raw, 0), jnp.all(raw >= 0, axis=1)


def _actor_feasibility(
    summary: HSMState,
    pre: _PreAction,
) -> tuple[jnp.ndarray, ...]:
    """Build the actor-hand domains and one shared base feasibility proof."""

    batch_size = summary.early_game.shape[0]
    batch = jnp.arange(batch_size, dtype=jnp.int32)
    actor = jnp.clip(pre.actor.astype(jnp.int32), 0, summary.hand_card_ids.shape[1] - 1)
    cards = summary.hand_card_ids[batch, actor]
    safe_cards = jnp.clip(cards, 0, MAX_CARDS - 1)
    literal = pre.observer_identity_masks[batch[:, None], safe_cards]
    meanings = pre.observer_meaning_masks[batch[:, None], safe_cards]
    semantic_domain = jnp.bitwise_or.reduce(meanings, axis=-1)
    domains = literal & jnp.where(
        semantic_domain != 0, semantic_domain, FULL_IDENTITY_MASK
    )
    valid = cards >= 0
    capacities, capacity_consistent = _remaining_copy_capacity(summary, pre)
    base_feasible = capacity_consistent & hall_feasible(domains, valid, capacities)
    return cards, domains, valid, capacities, base_feasible


def _hidden_identity_support(context: GoodTouchContext) -> jnp.ndarray:
    """Return exact supported identities for the acting player's hand."""

    domains = context.actor_identity_domains
    valid = context.actor_card_valid
    capacities = context.remaining_copy_capacities
    batch_size, hand_size = domains.shape
    possible = (domains[..., None] & _IDENTITY_BITS) != 0
    forced = jnp.broadcast_to(
        domains[:, None, None, :],
        (batch_size, hand_size, NUM_IDENTITIES, hand_size),
    )
    forced = jnp.where(
        jnp.eye(hand_size, dtype=jnp.bool_)[:, None, :],
        _IDENTITY_BITS[None, :, None],
        forced,
    )
    forced_valid = jnp.broadcast_to(valid[:, None, None, :], forced.shape)
    feasible = hall_feasible(
        forced,
        forced_valid,
        capacities[:, None, None, :],
    )
    return possible & feasible & context.base_feasible[:, None, None]


def selected_clue_geometry(
    summary: HSMState,
    pre: _PreAction,
) -> GoodTouchClueGeometry:
    """Build five-slot geometry for the selected public clue."""

    batch = jnp.arange(summary.early_game.shape[0], dtype=jnp.int32)
    target = jnp.clip(
        pre.target_player.astype(jnp.int32), 0, summary.hand_card_ids.shape[1] - 1
    )
    cards = summary.hand_card_ids[batch, target]
    safe_cards = jnp.clip(cards, 0, MAX_CARDS - 1)
    source_domains = pre.observer_identity_masks[batch[:, None], safe_cards]
    literal = summary.literal_identity_masks[
        batch[:, None], target[:, None], safe_cards
    ]
    identities = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    matches = jnp.where(
        pre.clue_is_color[:, None],
        identities[None, :] // 5 == pre.clue_value[:, None],
        identities[None, :] % 5 == pre.clue_value[:, None],
    )
    clue_mask = jnp.bitwise_or.reduce(
        jnp.where(matches, _IDENTITY_BITS[None, :], jnp.uint32(0)), axis=1
    )
    touched = (cards >= 0) & pre.touched_card_mask[batch[:, None], safe_cards]
    restriction = jnp.where(
        touched,
        clue_mask[:, None],
        FULL_IDENTITY_MASK ^ clue_mask[:, None],
    )
    gotten = effective_gotten(summary)[batch[:, None], safe_cards]
    slots = jnp.arange(summary.hand_card_ids.shape[2], dtype=jnp.int8)
    focus_match = cards == pre.focus_card_id[:, None]
    focus_slot = jnp.max(jnp.where(focus_match, slots[None, :], jnp.int8(-1)), axis=1)
    clue = pre.action_kind >= int(ActionKind.REVEAL_COLOR)
    return GoodTouchClueGeometry(
        valid=pre.active & clue & jnp.any(touched, axis=1),
        target_player=pre.target_player,
        card_ids=cards,
        source_identity_masks=jnp.where(cards >= 0, source_domains, jnp.uint32(0)),
        recipient_identity_masks=jnp.where(
            cards >= 0, literal & restriction, jnp.uint32(0)
        ),
        touched=touched,
        newly_touched=touched & ~gotten,
        focus_slot=focus_slot,
    )


def _existing_gotten_counts(
    summary: HSMState,
    pre: _PreAction,
    context: GoodTouchContext,
) -> jnp.ndarray:
    """Return feasible identity support counts for already gotten cards."""

    cards = context.actor_card_ids
    hidden_support = _hidden_identity_support(context)
    batch = jnp.arange(summary.early_game.shape[0], dtype=jnp.int32)[:, None]
    hidden_by_card = jnp.zeros(
        (summary.early_game.shape[0], MAX_CARDS, NUM_IDENTITIES), dtype=jnp.bool_
    )
    hidden_by_card = hidden_by_card.at[
        batch, jnp.where(cards >= 0, cards, MAX_CARDS)
    ].set(hidden_support, mode="drop")
    actor = jnp.clip(pre.actor.astype(jnp.int32), 0, summary.hand_card_ids.shape[1] - 1)
    exact_visible = (pre.observer_identity_masks != 0) & (
        pre.observer_identity_masks & (pre.observer_identity_masks - jnp.uint32(1)) == 0
    )
    visible_other = (
        summary.card_valid
        & (summary.card_zone == int(CardZone.HAND))
        & (summary.card_owner != actor[:, None])
        & exact_visible
    )
    visible_support = visible_other[:, :, None] & (
        pre.observer_identity_masks[:, :, None] == _IDENTITY_BITS[None, None, :]
    )
    support = hidden_by_card | visible_support
    counts = jnp.sum(
        effective_gotten(summary)[:, :, None] & support,
        axis=1,
        dtype=jnp.int8,
    )
    return counts


def _duplicate_membership(
    domains: jnp.ndarray,
    newly_touched: jnp.ndarray,
    existing_counts: jnp.ndarray,
) -> jnp.ndarray:
    """Return identity membership that can duplicate another gotten card."""

    support = (domains[..., None] & _IDENTITY_BITS) != 0
    lead_dims = domains.ndim - 2
    existing = existing_counts.reshape(
        (existing_counts.shape[0],) + (1,) * lead_dims + (NUM_IDENTITIES,)
    )
    new_support = newly_touched[..., None] & support
    new_counts = jnp.sum(new_support, axis=-2, dtype=jnp.int8)
    other_count = existing[..., None, :] + new_counts[..., None, :] - new_support
    return support & (other_count >= 1)


def _recipient_duplicate_membership(
    recipient_domains: jnp.ndarray,
    source_domains: jnp.ndarray,
    newly_touched: jnp.ndarray,
    existing_counts: jnp.ndarray,
) -> jnp.ndarray:
    """Test recipient hypotheses against other cards' source-time identities."""

    recipient_support = (recipient_domains[..., None] & _IDENTITY_BITS) != 0
    source_support = (source_domains[..., None] & _IDENTITY_BITS) != 0
    lead_dims = recipient_domains.ndim - 2
    existing = existing_counts.reshape(
        (existing_counts.shape[0],) + (1,) * lead_dims + (NUM_IDENTITIES,)
    )
    new_source = newly_touched[..., None] & source_support
    source_counts = jnp.sum(new_source, axis=-2, dtype=jnp.int8)
    other_count = existing[..., None, :] + source_counts[..., None, :] - new_source
    return recipient_support & (other_count >= 1)


def _pack_membership(membership: jnp.ndarray) -> jnp.ndarray:
    """Pack a final identity-membership axis into uint32 masks."""

    bits = _IDENTITY_BITS.reshape((1,) * (membership.ndim - 1) + (NUM_IDENTITIES,))
    return jnp.bitwise_or.reduce(jnp.where(membership, bits, jnp.uint32(0)), axis=-1)


def good_touch_context(summary: HSMState, pre: _PreAction) -> GoodTouchContext:
    """Compute actor-hand feasibility once for any number of clue candidates."""

    cards, domains, valid, capacities, feasible = _actor_feasibility(summary, pre)
    context = GoodTouchContext(
        actor_card_ids=cards,
        actor_identity_domains=domains,
        actor_card_valid=valid,
        remaining_copy_capacities=capacities,
        base_feasible=feasible,
        existing_gotten_counts=jnp.zeros(
            (summary.early_game.shape[0], NUM_IDENTITIES), dtype=jnp.int8
        ),
        trash_identity_mask=trash_identity_mask(summary, pre),
    )
    return context.replace(
        existing_gotten_counts=_existing_gotten_counts(summary, pre, context)
    )


def project_good_touch(
    summary: HSMState,
    pre: _PreAction,
    geometry: GoodTouchClueGeometry | None = None,
    context: GoodTouchContext | None = None,
) -> GoodTouchProjection:
    """Project exact Good Touch facts for arbitrary fixed leading clue axes."""

    geometry = selected_clue_geometry(summary, pre) if geometry is None else geometry
    context = good_touch_context(summary, pre) if context is None else context
    existing_counts = context.existing_gotten_counts
    complete = context.base_feasible
    source_domains = geometry.source_identity_masks
    recipient_domains = geometry.recipient_identity_masks
    source_duplicates = _pack_membership(
        _duplicate_membership(source_domains, geometry.newly_touched, existing_counts)
    )
    recipient_duplicates = _pack_membership(
        _recipient_duplicate_membership(
            recipient_domains,
            source_domains,
            geometry.newly_touched,
            existing_counts,
        )
    )
    trash = context.trash_identity_mask
    lead_dims = source_domains.ndim - 2
    trash = trash.reshape((trash.shape[0],) + (1,) * lead_dims + (1,))
    known_trash = (recipient_domains != 0) & (recipient_domains & ~trash == 0)
    bad_masks = source_domains & (trash | source_duplicates)
    outside_useful = source_domains & ~trash & ~source_duplicates
    recipient_useful = recipient_domains & ~trash & ~recipient_duplicates
    hand_size = source_domains.shape[-1]
    slot = jnp.arange(hand_size, dtype=jnp.int8)
    focus = slot.reshape((1,) * (geometry.focus_slot.ndim) + (hand_size,)) == (
        geometry.focus_slot[..., None]
    )
    checked = geometry.newly_touched & (focus | (~focus & ~known_trash))
    bad_by_card = checked & (bad_masks != 0)
    focus_bad = jnp.any(bad_by_card & focus, axis=-1)
    side_bad = bad_by_card & ~focus
    violation = jnp.any(bad_by_card, axis=-1)
    useful_exists = (outside_useful != 0) | known_trash
    every_checked_useful = jnp.all(~checked | useful_exists, axis=-1)
    shared_complete = complete.reshape(
        (complete.shape[0],) + (1,) * (geometry.valid.ndim - 1)
    )
    touched_complete = jnp.all(~geometry.touched | (source_domains != 0), axis=-1)
    valid = geometry.valid & shared_complete & touched_complete
    follow = valid & every_checked_useful & ~violation
    view_axis = source_domains.ndim - 1
    useful = jnp.stack((recipient_useful, outside_useful), axis=view_axis)
    return GoodTouchProjection(
        follow=follow,
        violation=valid & violation,
        focus_bad=valid & focus_bad,
        side_bad_by_card=valid[..., None] & side_bad,
        known_trash_by_card=known_trash,
        useful_identity_masks=useful,
        source_accepted=follow,
    )

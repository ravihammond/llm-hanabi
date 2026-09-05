"""Exact fixed-shape Good Touch projection for forward clue classification."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

from .card_notes import gather_card_values
from .copy_grounding import repair_grounding
from .route_state import card_owner_and_slot
from .trash_semantics import known_trash_by_slot, trash_identity_mask
from .types import (
    FULL_IDENTITY_MASK,
    IDENTITY_BITS,
    IDENTITY_COLORS,
    IDENTITY_RANKS,
    MAX_CARDS,
    NUM_IDENTITIES,
    ActionKind,
    _PreAction,
    _SafeProjection,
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
    """Reusable grounded facts for Good Touch and connections."""

    actor_identity_domains: jnp.ndarray
    base_feasible: jnp.ndarray
    actor_required_identity_mask: jnp.ndarray
    existing_gotten_counts: jnp.ndarray
    trash_identity_mask: jnp.ndarray


@struct.dataclass
class _ActorGrounding:
    """Construction-only actor-first grounding and repair witness."""

    card_ids: jnp.ndarray
    identity_domains: jnp.ndarray
    card_valid: jnp.ndarray
    copy_capacities: jnp.ndarray
    promised: jnp.ndarray
    promise_capacities: jnp.ndarray
    promise_minimums: jnp.ndarray
    feasible: jnp.ndarray
    matching: jnp.ndarray


def _gather_hand(
    hand_card_ids: jnp.ndarray,
    owner: jnp.ndarray,
) -> jnp.ndarray:
    """Gather one dynamic owner hand from a batched projection."""

    batch = jnp.arange(hand_card_ids.shape[0], dtype=jnp.int32)
    safe_owner = jnp.clip(owner.astype(jnp.int32), 0, hand_card_ids.shape[1] - 1)
    return hand_card_ids[batch, safe_owner]


def _gather_stable_masks(masks: jnp.ndarray, cards: jnp.ndarray) -> jnp.ndarray:
    """Gather Stable Card masks for one batched hand."""

    batch = jnp.arange(masks.shape[0], dtype=jnp.int32)[:, None]
    return masks[batch, jnp.clip(cards, 0, MAX_CARDS - 1)]


def _actor_frame(summary: _SafeProjection, pre: _PreAction) -> _ActorGrounding:
    """Put the shared semantic witness in actor-first order."""

    grounding = summary.grounding
    cards = _gather_hand(summary.hand_card_ids, pre.actor)
    hand_size = cards.shape[-1]
    distinct = pre.actor != summary.outer_observer

    def actor_first(value: jnp.ndarray) -> jnp.ndarray:
        swapped = jnp.concatenate(
            (value[..., hand_size:], value[..., :hand_size]), axis=-1
        )
        return jnp.where(distinct[:, None], swapped, value)

    domains = actor_first(grounding.subject_domains)
    valid = actor_first(grounding.subject_valid)
    matching = actor_first(grounding.subject_matching)
    return _ActorGrounding(
        card_ids=cards,
        identity_domains=domains,
        card_valid=valid,
        copy_capacities=grounding.subject_capacities,
        promised=actor_first(grounding.subject_promised),
        promise_capacities=grounding.subject_promise_capacities,
        promise_minimums=grounding.subject_promise_minimums,
        feasible=pre.active & grounding.subject_feasible,
        matching=matching,
    )


def selected_clue_geometry(
    summary: _SafeProjection,
    pre: _PreAction,
) -> GoodTouchClueGeometry:
    """Build five-slot geometry for the selected public clue."""

    batch = jnp.arange(summary.early_game.shape[0], dtype=jnp.int32)
    target = jnp.clip(
        pre.target_player.astype(jnp.int32), 0, summary.hand_card_ids.shape[1] - 1
    )
    cards = summary.hand_card_ids[batch, target]
    safe_cards = jnp.clip(cards, 0, MAX_CARDS - 1)
    source_domains = summary.subject_identity_masks[batch[:, None], safe_cards]
    recipient = summary.semantic_identity_masks[batch, target]
    matches = jnp.where(
        pre.clue_is_color[:, None],
        IDENTITY_COLORS[None, :] == pre.clue_value[:, None],
        IDENTITY_RANKS[None, :] == pre.clue_value[:, None],
    )
    clue_mask = jnp.bitwise_or.reduce(
        jnp.where(matches, IDENTITY_BITS[None, :], jnp.uint32(0)), axis=1
    )
    touched = (cards >= 0) & pre.touched_card_mask[batch[:, None], safe_cards]
    restriction = jnp.where(
        touched,
        clue_mask[:, None],
        FULL_IDENTITY_MASK ^ clue_mask[:, None],
    )
    gotten = summary.gotten[batch[:, None], safe_cards]
    slots = jnp.arange(summary.hand_card_ids.shape[2], dtype=jnp.int8)
    focus_match = cards == pre.focus_card_id[:, None]
    focus_slot = jnp.max(jnp.where(focus_match, slots[None, :], jnp.int8(-1)), axis=1)
    clue = pre.action_kind >= int(ActionKind.REVEAL_COLOR)
    return GoodTouchClueGeometry(
        valid=pre.active & clue & jnp.any(touched, axis=1),
        target_player=pre.target_player,
        card_ids=cards,
        source_identity_masks=jnp.where(
            cards >= 0, source_domains & restriction, jnp.uint32(0)
        ),
        recipient_identity_masks=jnp.where(
            cards >= 0, recipient & restriction, jnp.uint32(0)
        ),
        touched=touched,
        newly_touched=touched & ~gotten,
        focus_slot=focus_slot,
    )


def _existing_gotten_counts(
    summary: _SafeProjection,
    pre: _PreAction,
    grounding: _ActorGrounding,
) -> jnp.ndarray:
    """Return feasible identity support counts for already gotten cards."""

    cards = grounding.card_ids
    hand_size = cards.shape[-1]
    actor_domains = grounding.identity_domains[..., :hand_size]
    hidden_support = (
        (actor_domains[..., None] & IDENTITY_BITS) != 0
    ) & grounding.feasible[:, None, None]
    batch = jnp.arange(summary.early_game.shape[0], dtype=jnp.int32)[:, None]
    hidden_by_card = jnp.zeros(
        (summary.early_game.shape[0], MAX_CARDS, NUM_IDENTITIES), dtype=jnp.bool_
    )
    hidden_by_card = hidden_by_card.at[
        batch, jnp.where(cards >= 0, cards, MAX_CARDS)
    ].set(hidden_support, mode="drop")
    actor = jnp.clip(pre.actor.astype(jnp.int32), 0, summary.hand_card_ids.shape[1] - 1)
    exact_visible = (summary.subject_identity_masks != 0) & (
        summary.subject_identity_masks
        & (summary.subject_identity_masks - jnp.uint32(1))
        == 0
    )
    card_owner, _ = card_owner_and_slot(summary.hand_card_ids)
    visible_other = (card_owner >= 0) & (card_owner != actor[:, None]) & exact_visible
    visible_support = visible_other[:, :, None] & (
        summary.subject_identity_masks[:, :, None] == IDENTITY_BITS[None, None, :]
    )
    support = hidden_by_card | visible_support
    counts = jnp.sum(
        summary.gotten[:, :, None] & support,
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

    support = (domains[..., None] & IDENTITY_BITS) != 0
    lead_dims = domains.ndim - 2
    existing = existing_counts.reshape(
        (existing_counts.shape[0],) + (1,) * lead_dims + (NUM_IDENTITIES,)
    )
    new_support = newly_touched[..., None] & support
    new_counts = jnp.sum(new_support, axis=-2, dtype=jnp.int8)
    other_count = existing[..., None, :] + new_counts[..., None, :] - new_support
    return support & (other_count >= 1)


def _pack_membership(membership: jnp.ndarray) -> jnp.ndarray:
    """Pack a final identity-membership axis into uint32 masks."""

    bits = IDENTITY_BITS.reshape((1,) * (membership.ndim - 1) + (NUM_IDENTITIES,))
    return jnp.bitwise_or.reduce(jnp.where(membership, bits, jnp.uint32(0)), axis=-1)


def _required_actor_identities(
    grounding: _ActorGrounding,
    actor_gotten: jnp.ndarray,
) -> jnp.ndarray:
    """Pack identities that some gotten actor card must contain."""

    hand_size = actor_gotten.shape[-1]
    matching = grounding.matching[..., :hand_size]
    assigned = jnp.where(actor_gotten, matching, jnp.int8(-1))
    slots = jnp.arange(hand_size, dtype=jnp.int8)
    earlier = slots[None, None, :] < slots[None, :, None]
    repeated = jnp.any(
        earlier & (assigned[:, :, None] == assigned[:, None, :]), axis=-1
    )
    query_valid = (assigned >= 0) & ~repeated
    safe_query = jnp.clip(assigned.astype(jnp.int32), 0, NUM_IDENTITIES - 1)
    query_bits = jnp.left_shift(
        jnp.uint32(1), safe_query.astype(jnp.uint32)
    )
    query_domains = jnp.broadcast_to(
        grounding.identity_domains[:, None],
        (grounding.identity_domains.shape[0], hand_size)
        + grounding.identity_domains.shape[1:],
    )
    actor_domains = query_domains[..., :hand_size]
    remove = query_valid[..., None] & actor_gotten[:, None, :]
    actor_domains &= jnp.where(
        remove, ~query_bits[..., None], jnp.bitwise_not(jnp.uint32(0))
    )
    query_domains = query_domains.at[..., :hand_size].set(actor_domains)
    query_valid_cards = jnp.broadcast_to(
        grounding.card_valid[:, None], query_domains.shape
    )
    query_capacities = jnp.broadcast_to(
        grounding.copy_capacities[:, None],
        query_domains.shape[:-1] + (NUM_IDENTITIES,),
    )
    query_feasible = jnp.broadcast_to(
        grounding.feasible[:, None], query_valid.shape
    )
    query_matching = jnp.broadcast_to(
        grounding.matching[:, None], query_domains.shape
    )
    query_promised = jnp.broadcast_to(
        grounding.promised[:, None], query_domains.shape
    )
    query_promise_capacities = jnp.broadcast_to(
        grounding.promise_capacities[:, None], query_capacities.shape
    )
    query_promise_minimums = jnp.broadcast_to(
        grounding.promise_minimums[:, None], query_capacities.shape
    )
    repaired = repair_grounding(
        query_domains,
        query_valid_cards,
        query_capacities,
        query_feasible,
        query_matching,
        max_repairs=3,
        promised=query_promised,
        promise_capacities=query_promise_capacities,
        promise_minimums=query_promise_minimums,
    )
    proven = query_valid & grounding.feasible[:, None] & ~repaired.feasible
    return jnp.bitwise_or.reduce(
        jnp.where(proven, query_bits, jnp.uint32(0)), axis=-1
    )


def good_touch_context(summary: _SafeProjection, pre: _PreAction) -> GoodTouchContext:
    """Build reusable exact semantic facts for the current actor frame."""

    grounding = _actor_frame(summary, pre)
    hand_size = grounding.card_ids.shape[-1]
    actor_gotten = _gather_stable_masks(
        summary.gotten, grounding.card_ids
    ) & grounding.card_valid[..., :hand_size]
    return GoodTouchContext(
        actor_identity_domains=grounding.identity_domains[..., :hand_size],
        base_feasible=grounding.feasible,
        actor_required_identity_mask=_required_actor_identities(
            grounding, actor_gotten
        ),
        existing_gotten_counts=_existing_gotten_counts(summary, pre, grounding),
        trash_identity_mask=trash_identity_mask(summary),
    )


def project_good_touch(
    summary: _SafeProjection,
    pre: _PreAction,
    geometry: GoodTouchClueGeometry,
    context: GoodTouchContext,
) -> GoodTouchProjection:
    """Project exact Good Touch facts for arbitrary fixed leading clue axes."""

    existing_counts = context.existing_gotten_counts
    complete = context.base_feasible
    source_domains = geometry.source_identity_masks
    recipient_domains = geometry.recipient_identity_masks
    source_duplicates = _pack_membership(
        _duplicate_membership(source_domains, geometry.newly_touched, existing_counts)
    )
    trash = context.trash_identity_mask
    lead_dims = source_domains.ndim - 2
    existing = existing_counts.reshape(
        (existing_counts.shape[0],) + (1,) * lead_dims + (NUM_IDENTITIES,)
    )
    trash = trash.reshape((trash.shape[0],) + (1,) * lead_dims + (1,))
    known_trash = gather_card_values(
        summary.hand_card_ids, known_trash_by_slot(summary), geometry.card_ids
    )
    bad_masks = source_domains & (trash | source_duplicates)
    outside_useful = source_domains & ~trash & ~source_duplicates
    recipient_support = (recipient_domains[..., None] & IDENTITY_BITS) != 0
    recipient_duplicates = _pack_membership(
        recipient_support & (existing[..., None, :] >= 1)
    )
    trusted_outside = outside_useful
    trusted_recipient = recipient_domains & ~trash & ~recipient_duplicates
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
    useful = jnp.stack((trusted_recipient, trusted_outside), axis=view_axis)
    return GoodTouchProjection(
        follow=follow,
        violation=valid & violation,
        focus_bad=valid & focus_bad,
        side_bad_by_card=valid[..., None] & side_bad,
        known_trash_by_card=known_trash,
        useful_identity_masks=useful,
        source_accepted=follow,
    )

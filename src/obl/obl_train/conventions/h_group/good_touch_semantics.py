"""Exact fixed-shape Good Touch projection for forward clue classification."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

from .copy_grounding import domains_feasible, ground_domains
from .route_state import card_owner_and_slot
from .trash_semantics import trash_identity_mask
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

    actor_card_ids: jnp.ndarray
    actor_identity_domains: jnp.ndarray
    actor_card_valid: jnp.ndarray
    frame_identity_domains: jnp.ndarray
    frame_card_valid: jnp.ndarray
    frame_copy_capacities: jnp.ndarray
    base_feasible: jnp.ndarray
    actor_required_identity_mask: jnp.ndarray
    existing_gotten_counts: jnp.ndarray
    trash_identity_mask: jnp.ndarray


def _gather_hand(
    hand_card_ids: jnp.ndarray,
    owner: jnp.ndarray,
) -> jnp.ndarray:
    """Gather one dynamic owner hand from a batched projection."""

    batch = jnp.arange(hand_card_ids.shape[0], dtype=jnp.int32)
    safe_owner = jnp.clip(owner.astype(jnp.int32), 0, hand_card_ids.shape[1] - 1)
    return hand_card_ids[batch, safe_owner]


def _gather_card_masks(masks: jnp.ndarray, cards: jnp.ndarray) -> jnp.ndarray:
    """Gather Stable Card masks for one batched hand."""

    batch = jnp.arange(masks.shape[0], dtype=jnp.int32)[:, None]
    return masks[batch, jnp.clip(cards, 0, MAX_CARDS - 1)]


def _actor_frame(
    summary: _SafeProjection,
    pre: _PreAction,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Return actor-first current observer/subject domains and validity."""

    actor_cards = _gather_hand(summary.hand_card_ids, pre.actor)
    actor_domains = _gather_card_masks(summary.identity_masks, actor_cards)
    meanings = _gather_card_masks(summary.meaning_masks, actor_cards)
    semantic_domain = jnp.bitwise_or.reduce(meanings, axis=-1)
    actor_domains &= jnp.where(
        semantic_domain != 0, semantic_domain, FULL_IDENTITY_MASK
    )
    outer_cards = _gather_hand(summary.hand_card_ids, summary.outer_observer)
    outer_domains = _gather_card_masks(summary.identity_masks, outer_cards)
    distinct = pre.actor != summary.outer_observer
    domains = jnp.concatenate((actor_domains, outer_domains), axis=-1)
    valid = jnp.concatenate(
        (
            actor_cards >= 0,
            distinct[:, None] & (outer_cards >= 0),
        ),
        axis=-1,
    )
    return actor_cards, domains, valid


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
    source_domains = summary.identity_masks[batch[:, None], safe_cards]
    recipient = summary.belief_masks[batch[:, None], safe_cards]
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
    context: GoodTouchContext,
) -> jnp.ndarray:
    """Return feasible identity support counts for already gotten cards."""

    cards = context.actor_card_ids
    hidden_support = (
        (context.actor_identity_domains[..., None] & IDENTITY_BITS) != 0
    ) & context.base_feasible[:, None, None]
    batch = jnp.arange(summary.early_game.shape[0], dtype=jnp.int32)[:, None]
    hidden_by_card = jnp.zeros(
        (summary.early_game.shape[0], MAX_CARDS, NUM_IDENTITIES), dtype=jnp.bool_
    )
    hidden_by_card = hidden_by_card.at[
        batch, jnp.where(cards >= 0, cards, MAX_CARDS)
    ].set(hidden_support, mode="drop")
    actor = jnp.clip(pre.actor.astype(jnp.int32), 0, summary.hand_card_ids.shape[1] - 1)
    exact_visible = (summary.identity_masks != 0) & (
        summary.identity_masks & (summary.identity_masks - jnp.uint32(1)) == 0
    )
    card_owner, _ = card_owner_and_slot(summary.hand_card_ids)
    visible_other = (card_owner >= 0) & (card_owner != actor[:, None]) & exact_visible
    visible_support = visible_other[:, :, None] & (
        summary.identity_masks[:, :, None] == IDENTITY_BITS[None, None, :]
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


def _recipient_duplicate_membership(
    recipient_domains: jnp.ndarray,
    source_domains: jnp.ndarray,
    newly_touched: jnp.ndarray,
    existing_counts: jnp.ndarray,
) -> jnp.ndarray:
    """Test recipient hypotheses against other cards' source-time identities."""

    recipient_support = (recipient_domains[..., None] & IDENTITY_BITS) != 0
    source_support = (source_domains[..., None] & IDENTITY_BITS) != 0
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

    bits = IDENTITY_BITS.reshape((1,) * (membership.ndim - 1) + (NUM_IDENTITIES,))
    return jnp.bitwise_or.reduce(jnp.where(membership, bits, jnp.uint32(0)), axis=-1)


def _required_actor_identities(
    context: GoodTouchContext,
    actor_gotten: jnp.ndarray,
) -> jnp.ndarray:
    """Pack identities that some gotten actor card must contain."""

    hand_size = context.actor_identity_domains.shape[-1]

    def solve(_):
        def check(identity, required):
            bit = IDENTITY_BITS[identity]
            restricted = jnp.where(
                actor_gotten,
                context.actor_identity_domains & ~bit,
                context.actor_identity_domains,
            )
            frame = context.frame_identity_domains.at[:, :hand_size].set(restricted)
            feasible = domains_feasible(
                frame, context.frame_card_valid, context.frame_copy_capacities
            )
            proven = context.base_feasible & ~feasible
            return required | jnp.where(proven, bit, jnp.uint32(0))

        return jax.lax.fori_loop(
            0,
            NUM_IDENTITIES,
            check,
            jnp.zeros(context.base_feasible.shape, dtype=jnp.uint32),
        )

    return jax.lax.cond(
        jnp.any(actor_gotten),
        solve,
        lambda _: jnp.zeros(context.base_feasible.shape, dtype=jnp.uint32),
        operand=None,
    )


def good_touch_context(summary: _SafeProjection, pre: _PreAction) -> GoodTouchContext:
    """Build reusable exact semantic facts for the current actor frame."""

    cards, domains, valid = _actor_frame(summary, pre)
    grounded = ground_domains(domains, valid, summary.frame_copy_capacities)
    hand_size = cards.shape[-1]
    actor_gotten = _gather_card_masks(summary.gotten, cards) & valid[..., :hand_size]
    context = GoodTouchContext(
        actor_card_ids=cards,
        actor_identity_domains=grounded.identity_masks[..., :hand_size],
        actor_card_valid=valid[..., :hand_size],
        frame_identity_domains=grounded.identity_masks,
        frame_card_valid=valid,
        frame_copy_capacities=summary.frame_copy_capacities,
        base_feasible=pre.active & grounded.feasible,
        actor_required_identity_mask=jnp.zeros(
            summary.early_game.shape, dtype=jnp.uint32
        ),
        existing_gotten_counts=jnp.zeros(
            (summary.early_game.shape[0], NUM_IDENTITIES), dtype=jnp.int8
        ),
        trash_identity_mask=trash_identity_mask(summary),
    )
    return context.replace(
        actor_required_identity_mask=_required_actor_identities(context, actor_gotten),
        existing_gotten_counts=_existing_gotten_counts(summary, pre, context),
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

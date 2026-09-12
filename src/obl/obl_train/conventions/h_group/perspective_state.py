"""Bounded symbolic observer variants and compact semantic facts."""

from __future__ import annotations

import jax.numpy as jnp
from .types import (
    MAX_GOOD_TOUCH_FACTS,
    MAX_OBSERVER_VARIANTS,
    FULL_IDENTITY_MASK,
    HSMState,
)


def initialize_variants(owner_masks: jnp.ndarray) -> dict[str, jnp.ndarray]:
    """Create one guarded root variant for each player.

    Args:
        owner_masks: Packed current self-knowledge shaped ``[B, P, H]``.

    Returns:
        Initial fixed-capacity variant arrays.
    """

    batch_size, num_players, hand_size = owner_masks.shape
    outer = jnp.full((batch_size, MAX_OBSERVER_VARIANTS), -1, dtype=jnp.int8)
    roots = jnp.arange(num_players, dtype=jnp.int8)
    outer = outer.at[:, :num_players].set(roots[None, :])
    guards = jnp.zeros((batch_size, MAX_OBSERVER_VARIANTS, hand_size), dtype=jnp.uint32)
    guards = guards.at[:, :num_players].set(owner_masks)
    return {
        "variant_outer": outer,
        "variant_guard_masks": guards,
    }


def empty_good_touch_facts(batch_size: int) -> dict[str, jnp.ndarray]:
    """Create the compact fixed-capacity Good Touch fact table."""

    shape = (batch_size, MAX_GOOD_TOUCH_FACTS)
    return {
        "good_touch_card_id": jnp.full(shape, -1, dtype=jnp.int8),
        "good_touch_identity_mask": jnp.zeros(shape, dtype=jnp.uint32),
        "good_touch_variant_bits": jnp.zeros(shape, dtype=jnp.uint32),
    }


def insert_good_touch_facts(
    summary: HSMState,
    *,
    valid: jnp.ndarray,
    card_id: jnp.ndarray,
    identity_mask: jnp.ndarray,
    variant_bits: jnp.ndarray,
) -> HSMState:
    """Merge or insert one compact observer-tagged Good Touch fact."""

    occupied = summary.good_touch_variant_bits != 0
    matching = (
        occupied
        & (summary.good_touch_card_id == card_id[:, None])
        & (summary.good_touch_identity_mask == identity_mask[:, None])
    )
    has_match = jnp.any(matching, axis=1)
    match_slot = jnp.argmax(matching.astype(jnp.int8), axis=1)
    free = ~occupied
    has_free = jnp.any(free, axis=1)
    free_slot = jnp.argmax(free.astype(jnp.int8), axis=1)
    slot = jnp.where(has_match, match_slot, free_slot)
    batch = jnp.arange(summary.hand_card_ids.shape[0], dtype=jnp.int32)
    write = valid & (card_id >= 0) & (identity_mask != 0) & (variant_bits != 0)
    available = has_match | has_free
    commit = write & available
    current_bits = summary.good_touch_variant_bits[batch, slot]
    bits = summary.good_touch_variant_bits.at[batch, slot].set(
        jnp.where(commit, current_bits | variant_bits, current_bits)
    )
    current_card = summary.good_touch_card_id[batch, slot]
    cards = summary.good_touch_card_id.at[batch, slot].set(
        jnp.where(commit, card_id, current_card)
    )
    current_mask = summary.good_touch_identity_mask[batch, slot]
    masks = summary.good_touch_identity_mask.at[batch, slot].set(
        jnp.where(commit, identity_mask, current_mask)
    )
    return summary.replace(
        good_touch_card_id=cards,
        good_touch_identity_mask=masks,
        good_touch_variant_bits=bits,
        capacity_overflow=summary.capacity_overflow | (write & ~available),
    )


def _remap_memberships(
    stored_bits: jnp.ndarray, selected_bits: jnp.ndarray, child_bits: jnp.ndarray
) -> jnp.ndarray:
    """Replace selected parent bits by the exact allocated child bits."""

    parents = _variant_membership(stored_bits).transpose(0, 2, 1)
    parents = parents[..., : child_bits.shape[1]]
    propagated = jnp.bitwise_or.reduce(
        jnp.where(parents, child_bits[:, None, :], jnp.uint32(0)), axis=2
    )
    return (stored_bits & ~selected_bits[:, None]) | propagated


def _commit_variant_split(
    summary: HSMState,
    *,
    capacity_ok: jnp.ndarray,
    replace: jnp.ndarray,
    next_outer: jnp.ndarray,
    next_guards: jnp.ndarray,
    selected_bits: jnp.ndarray,
    child_bits: jnp.ndarray,
) -> HSMState:
    """Commit one complete allocation or only its sticky overflow bit."""

    next_fact_bits = _remap_memberships(
        summary.good_touch_variant_bits, selected_bits, child_bits
    )
    next_route_bits = _remap_memberships(
        summary.route_variant_bits, selected_bits, child_bits
    )
    return summary.replace(
        variant_outer=jnp.where(replace, next_outer, summary.variant_outer).astype(
            jnp.int8
        ),
        variant_guard_masks=jnp.where(
            replace[..., None], next_guards, summary.variant_guard_masks
        ),
        good_touch_variant_bits=jnp.where(
            capacity_ok[:, None], next_fact_bits, summary.good_touch_variant_bits
        ),
        route_variant_bits=jnp.where(
            capacity_ok[:, None], next_route_bits, summary.route_variant_bits
        ),
        capacity_overflow=summary.capacity_overflow | ~capacity_ok,
    )


def _allocate_partition_slots(
    variant_outer: jnp.ndarray,
    selected: jnp.ndarray,
    feasible: jnp.ndarray,
) -> tuple[jnp.ndarray, ...]:
    """Allocate child memberships atomically, reusing each parent's first slot."""

    batch_size, parent_count, _ = feasible.shape
    storage_count = variant_outer.shape[1]
    parents = jnp.arange(parent_count, dtype=jnp.int32)
    child_order = jnp.cumsum(feasible, axis=2)
    first = feasible & (child_order == 1)
    extra = feasible & (child_order > 1)
    child_count = jnp.sum(feasible, axis=2)
    dropped = selected & (child_count == 0)
    dropped_slots = jnp.pad(dropped, ((0, 0), (0, storage_count - parent_count)))
    storage_slots = jnp.arange(storage_count, dtype=jnp.int32)
    free = (variant_outer < 0) | dropped_slots
    free_order = jnp.sort(
        jnp.where(free, storage_slots[None, :], storage_count), axis=1
    )
    extra_rank = jnp.cumsum(extra.reshape(batch_size, -1), axis=1) - 1
    extra_slots = jnp.take_along_axis(
        free_order,
        jnp.clip(extra_rank, 0, storage_count - 1),
        axis=1,
    ).reshape(extra.shape)
    child_slots = jnp.where(first, parents[None, :, None], extra_slots)
    capacity_ok = jnp.sum(extra, axis=(1, 2)) <= jnp.sum(free, axis=1)
    write = feasible & capacity_ok[:, None, None]
    membership = jnp.where(
        write,
        jnp.left_shift(jnp.uint32(1), child_slots.astype(jnp.uint32)),
        jnp.uint32(0),
    )
    target = jnp.arange(storage_count, dtype=jnp.int32)
    writes_target = write[..., None] & (child_slots[..., None] == target)
    return membership, writes_target, dropped_slots, capacity_ok


def split_all_variants_with_membership(
    summary: HSMState,
    *,
    partition_guard_masks: jnp.ndarray,
    partition_valid: jnp.ndarray,
    selected_parents: jnp.ndarray,
) -> tuple[HSMState, jnp.ndarray]:
    """Allocate every selected parent's already-proven exact partitions."""

    parent_count = partition_guard_masks.shape[1]
    parents = jnp.arange(parent_count, dtype=jnp.int32)
    outer = summary.variant_outer[:, :parent_count]
    guards = (
        summary.variant_guard_masks[:, :parent_count, None, :] & partition_guard_masks
    )
    selected = selected_parents & (outer >= 0)
    feasible = partition_valid & selected[..., None]
    membership, writes_target, dropped_slots, capacity_ok = _allocate_partition_slots(
        summary.variant_outer, selected, feasible
    )
    has_write = jnp.any(writes_target, axis=(1, 2))
    next_outer = jnp.max(
        jnp.where(writes_target, outer[:, :, None, None], -1), axis=(1, 2)
    )
    next_guards = jnp.bitwise_or.reduce(
        jnp.bitwise_or.reduce(
            jnp.where(writes_target[..., None], guards[..., None, :], jnp.uint32(0)),
            axis=2,
        ),
        axis=1,
    )
    child_bits = jnp.bitwise_or.reduce(membership, axis=2)
    parent_bits = jnp.left_shift(jnp.uint32(1), parents.astype(jnp.uint32))
    selected_bits = jnp.bitwise_or.reduce(
        jnp.where(selected, parent_bits[None, :], jnp.uint32(0)), axis=1
    )
    replace = capacity_ok[:, None] & (has_write | dropped_slots)
    next_state = _commit_variant_split(
        summary,
        capacity_ok=capacity_ok,
        replace=replace,
        next_outer=next_outer,
        next_guards=next_guards,
        selected_bits=selected_bits,
        child_bits=child_bits,
    )
    return next_state, membership


def _variant_membership(
    bits: jnp.ndarray, variant_limit: int = MAX_OBSERVER_VARIANTS
) -> jnp.ndarray:
    """Expand stored uint32 membership into the static variant axis."""

    variant_bits = jnp.left_shift(
        jnp.uint32(1), jnp.arange(variant_limit, dtype=jnp.uint32)
    )
    return (bits[:, None, :] & variant_bits[None, :, None]) != 0


def _mergeable_variant_pairs(
    summary: HSMState, variant_limit: int
) -> tuple[jnp.ndarray, ...]:
    """Find matching semantic rows differing in at most one guard slot."""

    outer = summary.variant_outer[:, :variant_limit]
    stored_guards = summary.variant_guard_masks[:, :variant_limit]
    batch = jnp.arange(summary.hand_card_ids.shape[0], dtype=jnp.int32)[:, None]
    safe_outer = jnp.clip(outer, 0, summary.hand_card_ids.shape[1] - 1)
    hand_valid = summary.hand_card_ids[batch, safe_outer] >= 0
    guard_nonempty = jnp.all(~hand_valid | (stored_guards != 0), axis=2)
    active = (outer >= 0) & guard_nonempty
    same_semantics = active[:, :, None] & active[:, None, :]
    same_semantics &= outer[:, :, None] == outer[:, None, :]
    fact_membership = _variant_membership(
        summary.good_touch_variant_bits, variant_limit
    )
    route_membership = _variant_membership(summary.route_variant_bits, variant_limit)
    same_semantics &= jnp.all(
        fact_membership[:, :, None, :] == fact_membership[:, None, :, :], axis=3
    )
    same_semantics &= jnp.all(
        route_membership[:, :, None, :] == route_membership[:, None, :, :], axis=3
    )
    guard_difference = stored_guards[:, :, None, :] != stored_guards[:, None, :, :]
    difference_count = jnp.sum(guard_difference, axis=3)
    variants = jnp.arange(variant_limit, dtype=jnp.int32)
    earlier = variants[None, :, None] < variants[None, None, :]
    compatible = same_semantics & (difference_count <= 1) & earlier
    return active, compatible, guard_difference, difference_count


def _assign_variant_merges(
    active: jnp.ndarray,
    compatible: jnp.ndarray,
    guard_difference: jnp.ndarray,
    difference_count: jnp.ndarray,
) -> jnp.ndarray:
    """Assign children to roots while varying only one guard slot per root."""

    variant_limit = active.shape[1]
    hand_size = guard_difference.shape[-1]
    variants = jnp.arange(variant_limit, dtype=jnp.int32)
    has_predecessor = jnp.any(compatible, axis=1)
    roots = active & ~has_predecessor
    slots = jnp.arange(hand_size, dtype=jnp.int32)
    differing_slots = jnp.where(
        compatible[..., None] & guard_difference,
        slots[None, None, None, :],
        hand_size,
    )
    preferred_slot = jnp.min(differing_slots, axis=(2, 3))
    same_slot = jnp.any(
        guard_difference
        & (slots[None, None, None, :] == preferred_slot[:, :, None, None]),
        axis=3,
    )
    mergeable = compatible & roots[:, :, None] & ((difference_count == 0) | same_slot)
    targets = jnp.min(
        jnp.where(mergeable, variants[None, :, None], variant_limit), axis=1
    )
    return mergeable & (variants[None, :, None] == targets[:, None, :])


def merge_variants(
    summary: HSMState, variant_limit: int = MAX_OBSERVER_VARIANTS
) -> HSMState:
    """Reclaim variants when their exact guarded union stays conjunctive."""

    active, compatible, guard_difference, difference_count = _mergeable_variant_pairs(
        summary, variant_limit
    )
    assigned = _assign_variant_merges(
        active, compatible, guard_difference, difference_count
    )
    stored_guards = summary.variant_guard_masks[:, :variant_limit]
    merged = jnp.any(assigned, axis=2)
    removed = jnp.any(assigned, axis=1)
    contributors = assigned | jnp.eye(variant_limit, dtype=jnp.bool_)[None]
    guard_unions = jnp.bitwise_or.reduce(
        jnp.where(
            contributors[..., None],
            stored_guards[:, None, :, :],
            jnp.uint32(0),
        ),
        axis=2,
    )
    guards = jnp.where(merged[..., None], guard_unions, stored_guards)
    keep = active & ~removed
    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(variant_limit, dtype=jnp.uint32))
    keep_bits = jnp.bitwise_or.reduce(
        jnp.where(keep, bits[None, :], jnp.uint32(0)), axis=1
    )
    keep = jnp.pad(keep, ((0, 0), (0, MAX_OBSERVER_VARIANTS - variant_limit)))
    guards = jnp.pad(
        guards,
        ((0, 0), (0, MAX_OBSERVER_VARIANTS - variant_limit), (0, 0)),
    )
    return summary.replace(
        variant_outer=jnp.where(keep, summary.variant_outer, -1).astype(jnp.int8),
        variant_guard_masks=jnp.where(keep[..., None], guards, jnp.uint32(0)),
        good_touch_variant_bits=(summary.good_touch_variant_bits & keep_bits[:, None]),
        route_variant_bits=summary.route_variant_bits & keep_bits[:, None],
    )


def retain_variants(
    summary: HSMState,
    keep: jnp.ndarray,
    variant_limit: int,
) -> HSMState:
    """Delete selected variants and all of their semantic memberships."""

    full_keep = jnp.pad(
        keep,
        ((0, 0), (0, MAX_OBSERVER_VARIANTS - variant_limit)),
        constant_values=True,
    )
    bits = jnp.left_shift(
        jnp.uint32(1), jnp.arange(MAX_OBSERVER_VARIANTS, dtype=jnp.uint32)
    )
    keep_bits = jnp.bitwise_or.reduce(
        jnp.where(full_keep, bits[None, :], jnp.uint32(0)), axis=1
    )
    return summary.replace(
        variant_outer=jnp.where(full_keep, summary.variant_outer, -1).astype(jnp.int8),
        variant_guard_masks=jnp.where(
            full_keep[..., None], summary.variant_guard_masks, jnp.uint32(0)
        ),
        good_touch_variant_bits=summary.good_touch_variant_bits & keep_bits[:, None],
        route_variant_bits=summary.route_variant_bits & keep_bits[:, None],
    )


def condition_revealed_variants(
    summary: HSMState,
    *,
    actor: jnp.ndarray,
    removed_slot: jnp.ndarray,
    revealed_identity: jnp.ndarray,
    accepted: jnp.ndarray,
    observer_domains: jnp.ndarray,
    variant_limit: int,
) -> HSMState:
    """Retract outer variants contradicted by an exact public reveal."""

    hand_size = summary.variant_guard_masks.shape[2]
    slot = jnp.clip(removed_slot.astype(jnp.int32), 0, hand_size - 1)
    support = jnp.take_along_axis(
        observer_domains[..., :hand_size], slot[:, None, None], axis=2
    )[..., 0]
    identity = jnp.clip(revealed_identity.astype(jnp.int32), 0, 24)
    bit = jnp.left_shift(jnp.uint32(1), identity.astype(jnp.uint32))
    outer = summary.variant_outer[:, :variant_limit]
    applies = (
        accepted[:, None]
        & (removed_slot[:, None] >= 0)
        & (revealed_identity[:, None] >= 0)
        & (outer == actor[:, None])
    )
    keep = ~applies | ((support & bit[:, None]) != 0)
    return retain_variants(summary, keep, variant_limit)


def advance_variant_hands(
    summary: HSMState,
    *,
    actor: jnp.ndarray,
    removed_slot: jnp.ndarray,
    drew: jnp.ndarray,
    accepted: jnp.ndarray,
) -> HSMState:
    """Compact guards only for variants whose outer observer acted."""

    hand_size = summary.variant_guard_masks.shape[2]
    slots = jnp.arange(hand_size, dtype=jnp.int32)
    sources = jnp.minimum(
        jnp.where(slots[None, :] < removed_slot[:, None], slots, slots + 1),
        hand_size - 1,
    )
    compacted = jnp.take_along_axis(
        summary.variant_guard_masks, sources[:, None, :], axis=2
    )
    compacted = compacted.at[:, :, -1].set(
        jnp.where(drew[:, None], FULL_IDENTITY_MASK, jnp.uint32(0))
    )
    applies = (
        accepted[:, None]
        & (removed_slot[:, None] >= 0)
        & (summary.variant_outer == actor[:, None])
    )
    return summary.replace(
        variant_guard_masks=jnp.where(
            applies[..., None], compacted, summary.variant_guard_masks
        )
    )


def restrict_variant_guards(
    summary: HSMState, owner_identity_masks: jnp.ndarray
) -> HSMState:
    """Intersect each outer guard with its current public self-knowledge."""

    outer = summary.variant_outer.astype(jnp.int32)
    batch = jnp.arange(summary.hand_card_ids.shape[0], dtype=jnp.int32)[:, None]
    safe_outer = jnp.clip(outer, 0, owner_identity_masks.shape[1] - 1)
    owner_masks = owner_identity_masks[batch, safe_outer]
    valid_cards = summary.hand_card_ids[batch, safe_outer] >= 0
    guards = summary.variant_guard_masks & owner_masks
    guards = jnp.where(valid_cards, guards, jnp.uint32(0))
    return summary.replace(
        variant_guard_masks=jnp.where((outer >= 0)[..., None], guards, jnp.uint32(0))
    )


def clear_good_touch_cards(summary: HSMState, removed_card_id: jnp.ndarray) -> HSMState:
    """Reclaim Good Touch facts for Stable Cards that leave a hand."""

    clear = (removed_card_id[:, None] >= 0) & (
        summary.good_touch_card_id == removed_card_id[:, None]
    )
    return summary.replace(
        good_touch_card_id=jnp.where(clear, -1, summary.good_touch_card_id),
        good_touch_identity_mask=jnp.where(
            clear, jnp.uint32(0), summary.good_touch_identity_mask
        ),
        good_touch_variant_bits=jnp.where(
            clear, jnp.uint32(0), summary.good_touch_variant_bits
        ),
    )

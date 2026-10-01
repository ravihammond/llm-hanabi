# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Store observer hand restrictions and shared Good Touch facts.

Create, split, combine, and remove observer variants. Store restrictions on one
player's hand in each variant and use bit masks to record which variants keep
each Route and Good Touch row. Move restrictions with real hand changes and
remove facts about cards that leave the hands.

Use B games, P players, H hand slots, V selected variants, G child groups, W =
MAX_OBSERVER_VARIANTS storage slots, and F = MAX_GOOD_TOUCH_FACTS rows to read
the array shapes. Add D card positions for observer assignment arrays. Return a
new state from updates and report insufficient space through its
capacity_overflow flag.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import route_state


def initialize_variants(owner_masks: jax.Array) -> dict[str, jax.Array]:
    """Create one starting variant from each player's card knowledge.

    Fill the observer table with -1 and the hand restrictions with zero. Put the
    player seats in the first slots and copy each player's literal card masks
    into that player's starting variant.

    Args:
        owner_masks: uint32 literal knowledge of the player's own cards masks
            shaped [B, P, H].

    Returns:
        HSMState field mapping. variant_outer has shape [B, W], with observer
        roots 0 through P-1 and -1 elsewhere. variant_guard_masks has shape [B,
        W, H], copies owner_masks into the roots, and is zero elsewhere.
    """

    # Fill the observer table with -1 and the hand restrictions with zero.
    batch_size, num_players, hand_size = owner_masks.shape
    outer = jnp.full(
        (batch_size, hsm_types.MAX_OBSERVER_VARIANTS), -1, dtype=jnp.int8
    )
    roots = jnp.arange(num_players, dtype=jnp.int8)
    outer = outer.at[:, :num_players].set(roots[None, :])
    guards = jnp.zeros(
        (batch_size, hsm_types.MAX_OBSERVER_VARIANTS, hand_size),
        dtype=jnp.uint32,
    )
    guards = guards.at[:, :num_players].set(owner_masks)
    return {
        "variant_outer": outer,
        "variant_guard_masks": guards,
    }


def empty_good_touch_facts(batch_size: int) -> dict[str, jax.Array]:
    """Create empty Good Touch rows for each game.

    Allocate the fixed number of fact rows and fill card IDs with -1. Set
    identity and variant-membership masks to zero so every row starts unused and
    ready for later insertion.

    Args:
        batch_size: Number B of independent games.

    Returns:
        HSMState field mapping with [B, F] arrays: card IDs are int8 -1,
        identity masks are uint32 zero, and membership bitsets are uint32 zero.
        Zero membership marks a free row. Strength defaults to a useful-copy
        guarantee, preserving direct population of the original record fields.
    """

    # Allocate the fixed number of fact rows and fill card IDs with -1.
    shape = (batch_size, hsm_types.MAX_GOOD_TOUCH_FACTS)
    return {
        "good_touch_card_id": jnp.full(shape, -1, dtype=jnp.int8),
        "good_touch_identity_mask": jnp.zeros(shape, dtype=jnp.uint32),
        "good_touch_variant_bits": jnp.zeros(shape, dtype=jnp.uint32),
        "good_touch_requires_useful_copy": jnp.ones(shape, dtype=jnp.bool_),
    }


def insert_good_touch_facts(
    state: hsm_types.HSMState,
    *,
    valid: jax.Array,
    card_id: jax.Array,
    identity_mask: jax.Array,
    variant_bits: jax.Array,
    requires_useful_copy: jax.Array | bool = True,
) -> hsm_types.HSMState:
    """Add one Good Touch fact per game or share an existing matching fact.

    Look for an occupied row with the same card, identity mask, and strength,
    then for the first free row. Add variant bits to the matching row or write
    the new fact in free space; record overflow when a valid request has no
    space.

    Args:
        state: Batched state containing the compact Good Touch table.
        valid: Boolean insertion requests shaped [B].
        card_id: Stable Card IDs shaped [B]; negative IDs are ignored.
        identity_mask: uint32 supported identity masks shaped [B]; zero is
            ignored.
        variant_bits: uint32 observer membership bitsets shaped [B]; zero is
            ignored.
        requires_useful_copy: Boolean guarantees [B], defaulting to strong facts.

    Returns:
        A new state. A row with the same card, mask, and strength gains the
        requested memberships; otherwise the first free row is used.
        Requests without space leave their facts unchanged and set sticky
        capacity_overflow. The caller must undo any other additions from a
        failed update.
    """

    # Look for an occupied row with the same card and identity mask, then for the first
    # free row.
    strength = jnp.broadcast_to(requires_useful_copy, card_id.shape)
    occupied = state.good_touch_variant_bits != 0
    matching = (
        occupied
        & (state.good_touch_card_id == card_id[:, None])
        & (state.good_touch_identity_mask == identity_mask[:, None])
        & (state.good_touch_requires_useful_copy == strength[:, None])
    )
    has_match = jnp.any(matching, axis=1)
    match_slot = jnp.argmax(matching.astype(jnp.int8), axis=1)
    free = ~occupied
    has_free = jnp.any(free, axis=1)
    free_slot = jnp.argmax(free.astype(jnp.int8), axis=1)
    slot = jnp.where(has_match, match_slot, free_slot)
    batch = jnp.arange(state.hand_card_ids.shape[0], dtype=jnp.int32)
    write = valid & (card_id >= 0) & (identity_mask != 0) & (variant_bits != 0)
    available = has_match | has_free
    commit = write & available
    current_bits = state.good_touch_variant_bits[batch, slot]
    bits = state.good_touch_variant_bits.at[batch, slot].set(
        jnp.where(commit, current_bits | variant_bits, current_bits)
    )
    current_card = state.good_touch_card_id[batch, slot]
    cards = state.good_touch_card_id.at[batch, slot].set(
        jnp.where(commit, card_id, current_card)
    )
    current_mask = state.good_touch_identity_mask[batch, slot]
    masks = state.good_touch_identity_mask.at[batch, slot].set(
        jnp.where(commit, identity_mask, current_mask)
    )
    # Reused rows take the new guarantee; inactive requests preserve their payload.
    current_strength = state.good_touch_requires_useful_copy[batch, slot]
    strengths = state.good_touch_requires_useful_copy.at[batch, slot].set(
        jnp.where(commit, strength, current_strength)
    )
    return state.replace(
        good_touch_card_id=cards,
        good_touch_identity_mask=masks,
        good_touch_variant_bits=bits,
        good_touch_requires_useful_copy=strengths,
        capacity_overflow=state.capacity_overflow | (write & ~available),
    )


def _remap_memberships(
    stored_bits: jax.Array,
    selected_bits: jax.Array,
    child_bits: jax.Array,
) -> jax.Array:
    """Replace parent-variant bits with their child-variant bits.

    Read which parents each stored row belongs to and combine the allocated
    child bits for those parents. Remove the selected parent bits, keep
    unselected bits, and add the collected child bits.

    Args:
        stored_bits: uint32 membership bitsets shaped [B, rows].
        selected_bits: uint32 bitsets shaped [B] identifying replaced parents.
        child_bits: Child membership unions shaped [B, V], zero for parents
            without allocated children.

    Returns:
        Bitsets shaped like stored_bits, retaining unselected memberships and
        adding children of each parent referenced by a stored row.
    """

    # Read which parents each stored row belongs to and combine the allocated child bits
    # for those parents.
    parents = variant_membership(stored_bits).transpose(0, 2, 1)
    parents = parents[..., : child_bits.shape[1]]
    propagated = mask_reductions.union(
        jnp.where(parents, child_bits[:, None, :], jnp.uint32(0)), axis=2
    )
    return (stored_bits & ~selected_bits[:, None]) | propagated


def _commit_variant_split(
    state: hsm_types.HSMState,
    *,
    capacity_ok: jax.Array,
    replace: jax.Array,
    next_outer: jax.Array,
    next_guards: jax.Array,
    selected_bits: jax.Array,
    child_bits: jax.Array,
) -> hsm_types.HSMState:
    """Write complete variant splits and record games without enough space.

    Update observer seats, hand restrictions, and Route and Good Touch
    memberships together for games whose children fit. Keep the old arrays in
    failed games and set their capacity-overflow flag.

    Args:
        state: Batched state before splitting.
        capacity_ok: Boolean [B] flags indicating a complete allocation fits.
        replace: Boolean [B, W] write mask, already enabled by capacity_ok.
        next_outer: Proposed observer seats shaped [B, W].
        next_guards: Proposed uint32 hand restrictions shaped [B, W, H].
        selected_bits: Replaced parent membership bitsets shaped [B].
        child_bits: Allocated child unions for V parents, shaped [B, V].

    Returns:
        A new state with guards and both semantic membership tables updated
        together. Failed games retain their arrays and set capacity_overflow;
        replace must exclude those games.
    """

    # Update observer seats, hand restrictions, and Route and Good Touch memberships
    # together for games whose children fit.
    next_fact_bits = _remap_memberships(
        state.good_touch_variant_bits, selected_bits, child_bits
    )
    next_route_bits = _remap_memberships(
        state.route_variant_bits, selected_bits, child_bits
    )
    return state.replace(
        variant_outer=jnp.where(
            replace, next_outer, state.variant_outer
        ).astype(jnp.int8),
        variant_guard_masks=jnp.where(
            replace[..., None], next_guards, state.variant_guard_masks
        ),
        good_touch_variant_bits=jnp.where(
            capacity_ok[:, None],
            next_fact_bits,
            state.good_touch_variant_bits,
        ),
        route_variant_bits=jnp.where(
            capacity_ok[:, None], next_route_bits, state.route_variant_bits
        ),
        capacity_overflow=state.capacity_overflow | ~capacity_ok,
    )


def _allocate_partition_slots(
    variant_outer: jax.Array,
    selected: jax.Array,
    feasible: jax.Array,
) -> tuple[jax.Array, ...]:
    """Find storage slots for valid child variants.

    Keep each parent's first child in the parent's slot. Put further children in
    free slots, including slots from selected parents with no children. Return
    write locations only for games with enough room for all their children.

    Args:
        variant_outer: Observer seats shaped [B, W], with -1 for free slots.
        selected: Boolean parent flags shaped [B, V], where V <= W.
        feasible: Boolean proven-child flags shaped [B, V, G]; unselected
            parents must have no feasible children.

    Returns:
        A tuple (membership, child_slots, dropped_slots, capacity_ok).
        membership is uint32 [B, V, G], with one allocated bit per child.
        child_slots is int32 [B, V, G], with W marking children without a write.
        dropped_slots is boolean [B, W] and marks selected childless parents.
        capacity_ok is boolean [B]. Failed games have no memberships or writes.
        A parent's first child reuses its slot; later children use free slots,
        including slots of dropped parents.
    """

    # Keep each parent's first child in the parent's slot.
    batch_size, parent_count, _ = feasible.shape
    storage_count = variant_outer.shape[1]
    parents = jnp.arange(parent_count, dtype=jnp.int32)
    child_order = jnp.cumsum(feasible, axis=2)
    first = feasible & (child_order == 1)
    extra = feasible & (child_order > 1)
    child_count = jnp.sum(feasible, axis=2)
    dropped = selected & (child_count == 0)
    dropped_slots = jnp.pad(
        dropped, ((0, 0), (0, storage_count - parent_count))
    )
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
    child_slots = jnp.where(write, child_slots, storage_count)
    return membership, child_slots, dropped_slots, capacity_ok


def split_all_variants_with_membership(
    state: hsm_types.HSMState,
    *,
    partition_guard_masks: jax.Array,
    partition_valid: jax.Array,
    selected_parents: jax.Array,
) -> tuple[hsm_types.HSMState, jax.Array]:
    """Store the supplied child hand restrictions for selected parents.

    Intersect child masks with their parent's restrictions and find slots for
    all valid children. Build the replacement rows, pass parent Route and Good
    Touch memberships to the children, and keep failed games unchanged except
    for overflow.

    Args:
        state: Batched state containing W observer slots and convention tables.
        partition_guard_masks: uint32 child restrictions shaped [B, V, G, H],
            intersected with each parent's current hand restrictions.
        partition_valid: Boolean proven-feasible children shaped [B, V, G]. This
            function does not solve or validate their feasibility.
        selected_parents: Boolean [B, V] selection mask. Unused parents are
            ignored; selected parents without valid children are removed.

    Returns:
        A tuple (next_state, memberships). memberships is uint32 [B, V, G], with
        one allocated variant bit per committed child. Route and Good Touch
        memberships propagate to each parent's children. Allocation is atomic
        per game: insufficient space preserves that game's arrays, returns zero
        memberships, and sets sticky capacity_overflow.
    """
    parent_count = partition_guard_masks.shape[1]
    parents = jnp.arange(parent_count, dtype=jnp.int32)
    outer = state.variant_outer[:, :parent_count]
    guards = (
        state.variant_guard_masks[:, :parent_count, None, :]
        & partition_guard_masks
    )
    selected = selected_parents & (outer >= 0)
    feasible = partition_valid & selected[..., None]
    membership, child_slots, dropped_slots, capacity_ok = (
        _allocate_partition_slots(state.variant_outer, selected, feasible)
    )
    # Allocation assigns at most one child per slot. Write it directly without
    # expanding every child against every storage slot; inactive writes drop.
    batch_size, _, _, hand_size = guards.shape
    batch = jnp.arange(batch_size)[:, None]
    slots = child_slots.reshape(batch_size, -1)
    child_outer = jnp.broadcast_to(outer[..., None], child_slots.shape)
    next_outer = jnp.full_like(state.variant_outer, -1).at[batch, slots].set(
        child_outer.reshape(batch_size, -1), mode="drop"
    )
    next_guards = jnp.zeros_like(state.variant_guard_masks).at[batch, slots].set(
        guards.reshape(batch_size, -1, hand_size), mode="drop"
    )
    has_write = next_outer >= 0
    child_bits = mask_reductions.union(membership, axis=2)
    parent_bits = jnp.left_shift(jnp.uint32(1), parents.astype(jnp.uint32))
    selected_bits = mask_reductions.union(
        jnp.where(selected, parent_bits[None, :], jnp.uint32(0)), axis=1
    )
    replace = capacity_ok[:, None] & (has_write | dropped_slots)
    next_state = _commit_variant_split(
        state,
        capacity_ok=capacity_ok,
        replace=replace,
        next_outer=next_outer,
        next_guards=next_guards,
        selected_bits=selected_bits,
        child_bits=child_bits,
    )
    return next_state, membership


def variant_membership(
    bits: jax.Array, variant_limit: int = hsm_types.MAX_OBSERVER_VARIANTS
) -> jax.Array:
    """Expand variant-membership bits into boolean rows.

    Create one bit for each requested variant and compare it with every stored
    membership mask. Put the resulting true-or-false membership values on a new
    variant axis.

    Args:
        bits: uint32 observer membership bitsets shaped [B, rows].
        variant_limit: Number V of leading variants, at most the bitset width.

    Returns:
        Boolean membership shaped [B, V, rows], with bit index equal to the
        middle-axis index.
    """

    # Create one bit for each requested variant and compare it with every stored
    # membership mask.
    variant_bits = jnp.left_shift(
        jnp.uint32(1), jnp.arange(variant_limit, dtype=jnp.uint32)
    )
    return (bits[:, None, :] & variant_bits[None, :, None]) != 0


def _mergeable_variant_pairs(
    state: hsm_types.HSMState, variant_limit: int
) -> tuple[jax.Array, ...]:
    """Find variants with the same meanings and nearly identical hands.

    Require the same observer, the same Good Touch and Route memberships, and
    nonempty restrictions for occupied cards. Compare hand masks and keep
    earlier variant pairs that differ in at most one slot.

    Args:
        state: Batched state with observer guards and variant memberships.
        variant_limit: Number V of leading stored variants to compare.

    Returns:
        A tuple (active, compatible, guard_difference, difference_count). active
        is boolean [B, V] and requires an observer and nonempty guards for
        occupied slots. compatible is boolean [B, V, V], with earlier roots on
        axis 1 and later children on axis 2. Pairs share observer and variant
        memberships and differ in at most one guard slot. guard_difference is
        boolean [B, V, V, H]; difference_count is [B, V, V].
    """

    # Require the same observer, the same Good Touch and Route memberships, and nonempty
    # restrictions for occupied cards.
    outer = state.variant_outer[:, :variant_limit]
    stored_guards = state.variant_guard_masks[:, :variant_limit]
    batch = jnp.arange(state.hand_card_ids.shape[0], dtype=jnp.int32)[:, None]
    safe_outer = jnp.clip(outer, 0, state.hand_card_ids.shape[1] - 1)
    hand_valid = state.hand_card_ids[batch, safe_outer] >= 0
    guard_nonempty = jnp.all(~hand_valid | (stored_guards != 0), axis=2)
    active = (outer >= 0) & guard_nonempty
    same_semantics = active[:, :, None] & active[:, None, :]
    same_semantics &= outer[:, :, None] == outer[:, None, :]
    # Compare exact membership sets as bytes instead of expanding every record
    # across both variant axes. Padding bits are zero in every packed set.
    fact_membership = jnp.packbits(variant_membership(
        state.good_touch_variant_bits, variant_limit
    ), axis=-1)
    route_membership = jnp.packbits(variant_membership(
        state.route_variant_bits, variant_limit
    ), axis=-1)
    same_semantics &= jnp.all(
        fact_membership[:, :, None, :] == fact_membership[:, None, :, :], axis=3
    )
    same_semantics &= jnp.all(
        route_membership[:, :, None, :] == route_membership[:, None, :, :],
        axis=3,
    )
    guard_difference = (
        stored_guards[:, :, None, :] != stored_guards[:, None, :, :]
    )
    difference_count = jnp.sum(guard_difference, axis=3)
    variants = jnp.arange(variant_limit, dtype=jnp.int32)
    earlier = variants[None, :, None] < variants[None, None, :]
    compatible = same_semantics & (difference_count <= 1) & earlier
    return active, compatible, guard_difference, difference_count


def _assign_variant_merges(
    active: jax.Array,
    compatible: jax.Array,
    guard_difference: jax.Array,
    difference_count: jax.Array,
) -> jax.Array:
    """Choose earlier variants to receive compatible later variants.

    Use variants with no compatible predecessor as roots. Choose one differing
    hand slot per root, then send each compatible child to its earliest eligible
    root so combining masks changes at most that one slot.

    Args:
        active: Boolean live-variant flags shaped [B, V].
        compatible: Boolean earlier-root/later-child pairs shaped [B, V, V].
        guard_difference: Boolean guard differences shaped [B, V, V, H].
        difference_count: Differing guard-slot counts shaped [B, V, V].

    Returns:
        Boolean assignments shaped [B, V, V], roots on axis 1 and children on
        axis 2. Roots have no compatible predecessor. Each root uses its lowest
        differing slot; each child chooses its lowest eligible root. The guard
        union therefore remains representable by independent per-slot masks.
    """

    # Use variants with no compatible predecessor as roots.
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
    mergeable = (
        compatible & roots[:, :, None] & ((difference_count == 0) | same_slot)
    )
    targets = jnp.min(
        jnp.where(mergeable, variants[None, :, None], variant_limit), axis=1
    )
    return mergeable & (variants[None, :, None] == targets[:, None, :])


def merge_variants(
    state: hsm_types.HSMState,
    variant_limit: int = hsm_types.MAX_OBSERVER_VARIANTS,
) -> hsm_types.HSMState:
    """Combine variants whose meanings and hand restrictions allow it.

    Find compatible variants and choose an earlier root for each child. Combine
    the children's allowed identities into the root, clear removed variant rows,
    and remove their bits from the shared Route and Good Touch records.

    Args:
        state: Batched state with observer guards and variant memberships.
        variant_limit: Number V of leading variants to consider. All live
            variants must be in this prefix because later slots are cleared.

    Returns:
        A new state with compatible children merged into earlier roots, guards
        unioned, and removed memberships cleared. Merging requires identical
        observer and semantic records and varies at most one slot per root.
        Inactive variants and slots outside the prefix are cleared; semantic row
        fields other than memberships are retained.
    """

    # Find compatible variants and choose an earlier root for each child.
    active, compatible, guard_difference, difference_count = (
        _mergeable_variant_pairs(state, variant_limit)
    )
    assigned = _assign_variant_merges(
        active, compatible, guard_difference, difference_count
    )
    stored_guards = state.variant_guard_masks[:, :variant_limit]
    merged = jnp.any(assigned, axis=2)
    removed = jnp.any(assigned, axis=1)
    contributors = assigned | jnp.eye(variant_limit, dtype=jnp.bool_)[None]
    guard_unions = mask_reductions.union(
        jnp.where(
            contributors[..., None],
            stored_guards[:, None, :, :],
            jnp.uint32(0),
        ),
        axis=2,
    )
    guards = jnp.where(merged[..., None], guard_unions, stored_guards)
    keep = active & ~removed
    bits = jnp.left_shift(
        jnp.uint32(1), jnp.arange(variant_limit, dtype=jnp.uint32)
    )
    keep_bits = mask_reductions.union(
        jnp.where(keep, bits[None, :], jnp.uint32(0)), axis=1
    )
    keep = jnp.pad(
        keep, ((0, 0), (0, hsm_types.MAX_OBSERVER_VARIANTS - variant_limit))
    )
    guards = jnp.pad(
        guards,
        ((0, 0), (0, hsm_types.MAX_OBSERVER_VARIANTS - variant_limit), (0, 0)),
    )
    return state.replace(
        variant_outer=jnp.where(keep, state.variant_outer, -1).astype(jnp.int8),
        variant_guard_masks=jnp.where(keep[..., None], guards, jnp.uint32(0)),
        good_touch_variant_bits=(
            state.good_touch_variant_bits & keep_bits[:, None]
        ),
        route_variant_bits=state.route_variant_bits & keep_bits[:, None],
    )


def retain_variants(
    state: hsm_types.HSMState,
    keep: jax.Array,
    variant_limit: int,
) -> hsm_types.HSMState:
    """Remove the variants rejected by the supplied keep mask.

    Extend the keep mask to preserve slots outside the requested range. Clear
    the rejected observers and hand restrictions, then remove their membership
    bits from Route and Good Touch rows.

    Args:
        state: Batched state containing W stored observer variants.
        keep: Boolean retention mask shaped [B, V].
        variant_limit: V, the number of leading variants covered by keep.

    Returns:
        A new state with rejected observer seats set to -1, their guards zeroed,
        and their Route and Good Touch memberships removed. Variants outside the
        prefix and other semantic row fields are retained.
    """

    # Extend the keep mask to preserve slots outside the requested range.
    full_keep = jnp.pad(
        keep,
        ((0, 0), (0, hsm_types.MAX_OBSERVER_VARIANTS - variant_limit)),
        constant_values=True,
    )
    bits = jnp.left_shift(
        jnp.uint32(1),
        jnp.arange(hsm_types.MAX_OBSERVER_VARIANTS, dtype=jnp.uint32),
    )
    keep_bits = mask_reductions.union(
        jnp.where(full_keep, bits[None, :], jnp.uint32(0)), axis=1
    )
    return state.replace(
        variant_outer=jnp.where(full_keep, state.variant_outer, -1).astype(
            jnp.int8
        ),
        variant_guard_masks=jnp.where(
            full_keep[..., None], state.variant_guard_masks, jnp.uint32(0)
        ),
        good_touch_variant_bits=state.good_touch_variant_bits
        & keep_bits[:, None],
        route_variant_bits=state.route_variant_bits & keep_bits[:, None],
    )


def retain_route_groups(state, keys, membership, keep):
    """Retire an interpretation when none of its original clue explanations survive.

    Args:
        state: Current route, guard, and useful-touch storage.
        keys: Original clue-group and focus keys [B, R].
        membership: Original relevant route memberships [B, V, R].
        keep: Surviving memberships on the same coordinates.

    Returns:
        State retaining coherent routes, hand guards, and useful-touch facts.
    """
    # Losing one alternative is harmless; losing an entire clue explanation
    # also invalidates the side promises and hand assumptions attached to it.
    bits = jnp.uint32(1) << jnp.arange(membership.shape[1], dtype=jnp.uint32)
    surviving = route_state.group_membership(keys, keep)
    retained = ~jnp.any(membership & ~surviving, axis=-1)
    removed = mask_reductions.union(jnp.where(
        membership & ~keep, bits[None, :, None], jnp.uint32(0)
    ), axis=1)
    changed = state.replace(route_variant_bits=state.route_variant_bits & ~removed)
    return retain_variants(changed, retained, membership.shape[1])


def condition_revealed_variants(
    state: hsm_types.HSMState,
    *,
    actor: jax.Array,
    removed_slot: jax.Array,
    revealed_identity: jax.Array,
    accepted: jax.Array,
    observer_domains: jax.Array,
    variant_limit: int,
) -> hsm_types.HSMState:
    """Remove actor variants that disagree with a revealed card.

    Read each actor variant's possible identities for the removed slot. For an
    accepted public reveal, keep the variant only if that slot allowed the
    revealed identity; keep other players' variants and games without a reveal.

    Args:
        state: Batched state before hand restrictions are compacted.
        actor: Acting seats shaped [B].
        removed_slot: Pre-removal hand slots shaped [B], or -1 for no removal.
        revealed_identity: Identity indices shaped [B], or -1 for no reveal.
        accepted: Boolean accepted-transition flags shaped [B].
        observer_domains: Observer support shaped [B, V, D], whose first H
            positions correspond to the observer's pre-removal hand slots.
        variant_limit: Number V of leading observer variants represented.

    Returns:
        A new state retaining only acting-observer variants whose selected slot
        supports an accepted public reveal. Other observers and lanes without
        reveals are retained. Rejected memberships are cleared through
        retain_variants.
    """

    # Read each actor variant's possible identities for the removed slot.
    hand_size = state.variant_guard_masks.shape[2]
    slot = jnp.clip(removed_slot.astype(jnp.int32), 0, hand_size - 1)
    support = jnp.take_along_axis(
        observer_domains[..., :hand_size], slot[:, None, None], axis=2
    )[..., 0]
    identity = jnp.clip(revealed_identity.astype(jnp.int32), 0, 24)
    bit = jnp.left_shift(jnp.uint32(1), identity.astype(jnp.uint32))
    outer = state.variant_outer[:, :variant_limit]
    applies = (
        accepted[:, None]
        & (removed_slot[:, None] >= 0)
        & (revealed_identity[:, None] >= 0)
        & (outer == actor[:, None])
    )
    keep = ~applies | ((support & bit[:, None]) != 0)
    return retain_variants(state, keep, variant_limit)


def advance_variant_hands(
    state: hsm_types.HSMState,
    *,
    actor: jax.Array,
    removed_slot: jax.Array,
    drew: jax.Array,
    accepted: jax.Array,
) -> hsm_types.HSMState:
    """Move hand restrictions after the observer plays or discards a card.

    Shift restrictions after the removed slot to the left. Fill the final slot
    with all identities if a card was drawn and zero otherwise, then apply that
    hand only to the acting observer's variants in accepted games.

    Args:
        state: Batched state with guards in pre-removal hand order.
        actor: Acting seats shaped [B].
        removed_slot: Pre-removal hand slots shaped [B], or -1 for no removal.
        drew: Boolean [B] flags indicating a replacement card was drawn.
        accepted: Boolean accepted-transition flags shaped [B].

    Returns:
        A new state with accepted acting-observer guards shifted after the
        removed slot. The final slot gets the full identity mask on a draw and
        zero otherwise. Other variants and the hand ID registry are unchanged;
        the caller updates the registry separately.
    """

    # Shift restrictions after the removed slot to the left.
    hand_size = state.variant_guard_masks.shape[2]
    slots = jnp.arange(hand_size, dtype=jnp.int32)
    sources = jnp.minimum(
        jnp.where(slots[None, :] < removed_slot[:, None], slots, slots + 1),
        hand_size - 1,
    )
    compacted = jnp.take_along_axis(
        state.variant_guard_masks, sources[:, None, :], axis=2
    )
    compacted = compacted.at[:, :, -1].set(
        jnp.where(drew[:, None], hsm_types.FULL_IDENTITY_MASK, jnp.uint32(0))
    )
    applies = (
        accepted[:, None]
        & (removed_slot[:, None] >= 0)
        & (state.variant_outer == actor[:, None])
    )
    return state.replace(
        variant_guard_masks=jnp.where(
            applies[..., None], compacted, state.variant_guard_masks
        )
    )


def restrict_variant_guards(
    state: hsm_types.HSMState, owner_identity_masks: jax.Array
) -> hsm_types.HSMState:
    """Limit stored hand restrictions to current literal card knowledge.

    Read the hand knowledge belonging to each variant's observer and intersect
    it with the stored masks. Clear absent hand slots and unused variants,
    leaving variant removal and membership cleanup to later operations.

    Args:
        state: Batched state with current hand IDs and aligned observer guards.
        owner_identity_masks: uint32 public owner-hand masks shaped [B, P, H].

    Returns:
        A new state with intersected guards; absent hand slots and unused
        variants have zero guards. Empty intersections do not remove variants or
        variant memberships here.
    """

    # Read the hand knowledge belonging to each variant's observer and intersect it with
    # the stored masks.
    outer = state.variant_outer.astype(jnp.int32)
    batch = jnp.arange(state.hand_card_ids.shape[0], dtype=jnp.int32)[:, None]
    safe_outer = jnp.clip(outer, 0, owner_identity_masks.shape[1] - 1)
    owner_masks = owner_identity_masks[batch, safe_outer]
    valid_cards = state.hand_card_ids[batch, safe_outer] >= 0
    guards = state.variant_guard_masks & owner_masks
    guards = jnp.where(valid_cards, guards, jnp.uint32(0))
    return state.replace(
        variant_guard_masks=jnp.where(
            (outer >= 0)[..., None], guards, jnp.uint32(0)
        )
    )


def retain_good_touch_identities(
    state: hsm_types.HSMState, identity_masks: jax.Array
) -> hsm_types.HSMState:
    """Keep useful Good Touch identities and reclaim disproved facts.

    Args:
        state: Batched state containing the compact Good Touch table.
        identity_masks: Currently possible useful identities shaped [B, F],
            with zero for cards no longer in a hand.

    Returns:
        State with surviving identities narrowed and empty facts cleared.
        Observer memberships of surviving facts remain unchanged.
    """

    # The same public evidence retires removed, contradicted, and useless cards.
    masks = state.good_touch_identity_mask & identity_masks
    clear = (masks == 0) | (state.good_touch_variant_bits == 0)
    return state.replace(
        good_touch_card_id=jnp.where(clear, -1, state.good_touch_card_id),
        good_touch_identity_mask=jnp.where(
            clear, jnp.uint32(0), masks
        ),
        good_touch_requires_useful_copy=jnp.where(
            clear, True, state.good_touch_requires_useful_copy
        ),
        good_touch_variant_bits=jnp.where(
            clear, jnp.uint32(0), state.good_touch_variant_bits
        ),
    )

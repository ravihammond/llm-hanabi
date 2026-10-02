# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Build card restrictions for an observer and a modeled player.

Use conditioned_frames to combine literal card possibilities with stored
convention meanings. Count visible useful cards outside the two hands, then
return the remaining card possibilities and copy limits. Shapes use B games, V
observer variants, P modeled players, and H hand slots.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import (
    conditional_finesse,
    copy_grounding,
    grounding_support,
    hsm_types,
)


class AssignmentFrames(NamedTuple):
    """Store card possibilities and copy counts for two hands.

    Put the outer observer's cards in the first H positions and the modeled
    player's cards in the next H positions. Leave the second half unused when
    they are the same player. Keep the physical-copy counts remaining after
    accounting for other visible hands.

    Attributes:
        domains: Packed domains shaped [B, observers_or_variants, P, 2H].
        valid: Present-card flags with the same shape as domains.
        capacities: Remaining physical copies shaped [B, observers_or_variants,
            P, 25], excluding visible hands outside each joint frame.
        outer_cards: Outer-hand Stable Card IDs shaped [B,
            observers_or_variants, P, H], repeated across the modeled-owner
            axis.
        owner_cards: Modeled-owner Stable Card IDs with the outer_cards shape.
        distinct: Whether outer and modeled owners differ, shaped [B,
            observers_or_variants, P].
    """

    domains: jax.Array
    valid: jax.Array
    capacities: jax.Array
    outer_cards: jax.Array
    owner_cards: jax.Array
    distinct: jax.Array


def gather_owner(values: jax.Array, owner: jax.Array) -> jax.Array:
    """Read one modeled player from each game and observer variant.

    Use the supplied player indices to select the third array axis. If there is
    one index per game, repeat it for every variant; otherwise use the separate
    index supplied for each variant.

    Args:
        values: Frame data shaped [B, V, P, ...].
        owner: Valid modeled-owner indices shaped [B] or [B, V].

    Returns:
        Data shaped [B, V, ...], selecting owner on the third axis.
    """
    # Select the same modeled player from each aligned observer frame.
    batch_size, variant_count = values.shape[:2]
    batch = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    variant = jnp.arange(variant_count, dtype=jnp.int32)[None, :]
    selected = (
        jnp.broadcast_to(owner[:, None], (batch_size, variant_count))
        if owner.ndim == 1
        else owner
    )
    return values[batch, variant, selected]


def _promise_capacity(
    local, promised, physical_domains, outer, unreachable, modeled_owners
):
    """Check visible positive facts and count only strong useful-copy guarantees.

    Args:
        local: All positive identity restrictions [B, V, frame_owner, card_owner, H].
        promised: Established useful-card flags with the same shape.
        physical_domains: Exact visible identities [B, card_owner, H].
        outer: Outer-observer seats [B, V].
        unreachable: Publicly unusable identity masks [B].
        modeled_owners: Absolute seats represented by the frame-owner axis [M].

    Returns:
        Remaining useful capacities, frame feasibility, and visible loads.
    """
    # Each frame hides its two hands before counting any established supplier.
    players = jnp.arange(physical_domains.shape[1])
    outside = players[None, None, None, :] != outer[:, :, None, None]
    outside &= (
        players[None, None, None, :] != modeled_owners[None, None, :, None]
    )
    physical = physical_domains[:, None, None]
    visible_cards = promised & outside[..., None]
    # Contract card positions directly instead of expanding every frame by
    # identity. At most 25 cards contribute, so signed-byte counts stay exact.
    live = grounding_support.useful_copy_charge(
        jnp.asarray(True), jnp.arange(hsm_types.NUM_IDENTITIES),
        ~unreachable[:, None],
    )
    exact = (
        (physical_domains[..., None] == hsm_types.IDENTITY_BITS)
        & live[:, None, None]
    ).astype(jnp.int8)
    visible = jnp.einsum(
        "bvmph,bphi->bvmi", visible_cards.astype(jnp.int8), exact
    )

    # Every retained identity fact must fit the observed card. A strong dead
    # identity still supplies evidence, but does not reserve a useful copy.
    # Empty hand positions have no physical identity to check against a fact.
    allowed = (local & physical) != 0
    present = outside[..., None] & (physical != 0)
    invalid = jnp.any(present & ~allowed, axis=(3, 4))
    feasible = jnp.all(visible <= 1, axis=-1) & ~invalid
    return jnp.maximum(jnp.int8(1) - visible, jnp.int8(0)), feasible, visible


def _frame_promises(state, raw, responses, omitted_card_ids):
    """Compile frame-specific card constraints and stable useful-card flags.

    Args:
        state: Current stable hand-card references.
        raw: Existing accepted promises shared by the observer's variants.
        responses: Requirements inferred separately within each joint frame.
        omitted_card_ids: Optional targets whose own requirements are omitted.

    Returns:
        Allowed masks and promise flags [B, V, frame_owner, card_owner, H],
        plus stable promise flags [B, V, frame_owner, C].
    """
    # Only the sole supplier in this frame can add an unconditional promise.
    hands = state.hand_card_ids
    flat_cards = hands.reshape(hands.shape[0], -1)
    required = conditional_finesse.required_card_masks(
        flat_cards[:, None, None], responses
    )
    required = required.reshape(required.shape[:3] + hands.shape[1:])
    enabled = required != 0
    if omitted_card_ids is not None:
        enabled &= (
            hands[:, None, None] != omitted_card_ids[:, None, None, None, None]
        )
    local = raw.local_masks[:, :, None] & jnp.where(
        enabled, required, hsm_types.FULL_IDENTITY_MASK
    )
    promised = raw.promised[:, :, None] | enabled

    # Preserve these exact flags for future clues checking the same frame.
    batch, variants, owners = promised.shape[:3]
    stable = jnp.zeros(
        (batch, variants, owners, hsm_types.MAX_CARDS), dtype=jnp.bool_
    )
    cards = jnp.where(flat_cards >= 0, flat_cards, hsm_types.MAX_CARDS)
    stable = stable.at[
        jnp.arange(batch)[:, None, None, None],
        jnp.arange(variants)[None, :, None, None],
        jnp.arange(owners)[None, None, :, None],
        cards[:, None, None],
    ].set(promised.reshape(batch, variants, owners, -1), mode="drop")
    return local, promised, stable


def _hidden_frame_values(values, outer, modeled_owners):
    """Select the two hidden hands from already compiled frame constraints.

    Args:
        values: Per-hand constraints [B, V, frame_owner, card_owner, H].
        outer: Outer-observer seats [B, V].
        modeled_owners: Absolute seats represented by the frame-owner axis [M].

    Returns:
        Outer-hand then modeled-owner constraints shaped [B, V, M, 2H].
    """
    # Both hands read the same frame's promises, preserving its private view.
    batch = jnp.arange(values.shape[0])[:, None, None]
    variant = jnp.arange(values.shape[1])[None, :, None]
    frame = jnp.arange(values.shape[2])[None, None, :]
    outer_hand = values[batch, variant, frame, outer[..., None]]
    owner_hand = values[batch, variant, frame, modeled_owners[None, None, :]]
    return jnp.concatenate((outer_hand, owner_hand), axis=-1)


def _owner_seats(raw, selected):
    """Normalize the absolute owners represented by the retained frame rows.

    Args:
        raw: Promises retaining every physical hand in their player axis.
        selected: Optional scalar or array of absolute modeled-owner seats.

    Returns:
        One-dimensional owner seats, defaulting to every player in seat order.
    """
    # Restrict modeled frames without dropping the other players' visible cards.
    return (
        jnp.arange(raw.local_masks.shape[2])
        if selected is None
        else jnp.atleast_1d(selected)
    )


def conditioned_frames(
    state: hsm_types.HSMState,
    grid: AssignmentFrames,
    literal: copy_grounding.GroundedDomains,
    raw: hsm_types.PromiseProjection,
    physical_domains: jax.Array,
    unreachable: jax.Array,
    omitted_card_ids: jax.Array | None = None,
    modeled_owners: jax.Array | None = None,
) -> tuple[jax.Array, ...]:
    """Combine literal card possibilities with stored promises.

    Read the outer observer's card restrictions and apply its hand guards,
    except for an omitted target. Join them with the modeled player's
    restrictions while preserving learned identities that became Trash. Count
    outside visible promises to update the useful-copy limits and required
    counts.

    Args:
        state: Current state whose first V observer variants match grid.
        grid: Literal joint frames with domains shaped [B, V, M, 2H].
        literal: Exact literal grounding for the same frames.
        raw: Compiled promises with hand fields shaped [B, V, P, H].
        physical_domains: Exact physical identity masks shaped [B, P, H].
        unreachable: Publicly unusable identity masks shaped [B].
        omitted_card_ids: Optional Stable Card IDs shaped [B]; remove an omitted
            outer-hand card's guard restriction. Negative IDs omit nothing.
        modeled_owners: Absolute seats for the M retained frame rows. None
            selects every player in seat order; a scalar selects one frame.

    Returns:
        A tuple (domains, promised, capacities, minimums, visible_feasible,
        responses, stable_promised), including paired conditional responses and
        stable useful-card flags for each joint frame.
        Domains and promise flags have shape [B, V, M, 2H]; useful-copy
        capacities and lower bounds have shape [B, V, M, 25]; visible
        feasibility has shape [B, V, M]. Caller-owned state and constraints
        remain unchanged.
    """
    modeled_owners = _owner_seats(raw, modeled_owners)
    domains, promised, safe_outer = _frame_restrictions(
        state, grid, literal, raw, omitted_card_ids, modeled_owners
    )
    responses = conditional_finesse.project_pending(
        state, grid, domains, physical_domains, omitted_card_ids
    )
    local, frame_promised, stable_promised = _frame_promises(
        state, raw, responses, omitted_card_ids
    )
    # Reuse the compiled hands instead of matching their cards to routes again.
    hidden_local = _hidden_frame_values(local, safe_outer, modeled_owners)
    domains &= jnp.where(
        grid.valid, hidden_local, hsm_types.FULL_IDENTITY_MASK
    )
    promised |= (
        _hidden_frame_values(frame_promised, safe_outer, modeled_owners)
        & grid.valid
    )

    # Visible and hidden promises must charge the same established useful cards.
    promise_capacities, visible_feasible, visible = _promise_capacity(
        local, frame_promised, physical_domains,
        safe_outer, unreachable, modeled_owners,
    )
    promise_minimums = jnp.maximum(
        raw.promise_minimums[:, :, None] - visible, jnp.int8(0)
    )
    promise_minimums = jnp.where(
        (unreachable[:, None, None, None] & hsm_types.IDENTITY_BITS) == 0,
        promise_minimums, jnp.int8(0),
    )
    return (
        domains,
        promised,
        promise_capacities,
        promise_minimums,
        visible_feasible,
        responses,
        stable_promised,
    )


def _frame_restrictions(
    state, grid, literal, raw, omitted_card_ids, modeled_owners
):
    """Combine existing promises and observer guards in each joint hand frame.

    Args:
        state: Current observer seats and hand guards.
        grid: Joint observer-owner assignment geometry.
        literal: Exact literal support on those frame positions.
        raw: Existing unconditional hand promises.
        omitted_card_ids: Optional targets exempt from their own guard.
        modeled_owners: Absolute seats represented by the frame-owner axis [M].

    Returns:
        Restricted domains, useful-card flags, and outer-observer coordinates.
    """
    # Put the outer observer's restrictions beside the modeled owner's hand.
    batch_size, variants = grid.owner_cards.shape[:2]
    outer = state.variant_outer[:, :variants]
    batch = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    variant = jnp.arange(variants, dtype=jnp.int32)[None, :]
    safe_outer = jnp.clip(
        outer.astype(jnp.int32), 0, raw.local_masks.shape[2] - 1
    )
    outer_local = raw.local_masks[batch, variant, safe_outer]
    guards = state.variant_guard_masks[:, :variants]
    if omitted_card_ids is not None:
        target = grid.outer_cards[:, :, 0] == omitted_card_ids[:, None, None]
        target &= omitted_card_ids[:, None, None] >= 0
        guards = jnp.where(target, hsm_types.FULL_IDENTITY_MASK, guards)
    outer_local &= guards
    outer_local = jnp.broadcast_to(
        outer_local[:, :, None], grid.outer_cards.shape
    )
    owner_local = jnp.take(raw.local_masks, modeled_owners, axis=2)
    local = jnp.concatenate((outer_local, owner_local), axis=-1)
    outer_promised = raw.promised[batch, variant, safe_outer]
    outer_promised = jnp.broadcast_to(
        outer_promised[:, :, None], grid.outer_cards.shape
    )
    owner_promised = jnp.take(raw.promised, modeled_owners, axis=2)
    promised = jnp.concatenate((outer_promised, owner_promised), axis=-1)
    # Usefulness can expire without widening the card's learned identity set.
    domains = literal.identity_masks & local
    return domains, promised, safe_outer

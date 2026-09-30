# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Find current Route instructions and the cards they refer to.

Look up card owners and hand slots from stable card IDs. Use Route cursors to
read the next required play or the final focus meaning, and include retained
Finesse cards when checking which cards are gotten.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import route_store


def retire_completed_connections(state: hsm_types.HSMState) -> hsm_types.HSMState:
    """Retain focus meanings without completed connection requirements.

    Args:
        state: Convention state after response resolution and support cleanup.

    Returns:
        State with fully completed prerequisites reset to their empty values.
    """
    # A partial chain still needs its remaining suppliers; only finished live
    # routes can use the same empty dependency representation as a direct Play.
    completed = (
        (state.route_variant_bits != 0)
        & (state.route_prerequisite_count > 0)
        & (state.route_cursor >= state.route_prerequisite_count)
    )
    empty = route_store.empty_routes(
        state.hand_card_ids.shape[0], state.route_variant_bits.shape[1],
        state.hand_card_ids.shape[2],
    )

    # Keep the focus, final meaning, clue group, and observer membership intact.
    fields = (
        "route_prerequisite_identity_masks", "route_candidate_card_ids",
        "route_candidate_counts", "route_candidate_indices",
        "route_prerequisite_kinds", "route_prerequisite_owners",
        "route_prerequisite_count", "route_cursor",
    )
    changes = {}
    for name in fields:
        values = getattr(state, name)
        mask = completed.reshape(
            completed.shape + (1,) * (values.ndim - completed.ndim)
        )
        changes[name] = jnp.where(mask, empty[name], values)
    return state.replace(**changes)


def grouped_focus_masks(
    state: hsm_types.HSMState, membership: jax.Array
) -> jax.Array:
    """Union alternatives within each clue while keeping independent clues apart.

    Args:
        state: Live Route identities, focus cards, and bounded clue-group IDs.
        membership: Applicable Route membership shaped [games, variants, routes].

    Returns:
        Focus restrictions with the membership shape. Each record receives its
        group's union in that variant; a negative group ID stays independent.
    """
    # Include the focus because different observer variants can select different
    # cards for the same public clue. Unassigned records each get a unique key.
    width = state.route_group_id.shape[1]
    independent = jnp.arange(width, dtype=jnp.int32) + width
    groups = jnp.where(
        state.route_group_id >= 0, state.route_group_id, independent
    )
    keys = groups * hsm_types.MAX_CARDS + state.route_focus_card_id
    masks = jnp.where(
        membership, state.route_identity_mask[:, None], jnp.uint32(0)
    )
    return mask_reductions.lookup(
        jnp.broadcast_to(keys[:, None], membership.shape), masks, keys[:, None]
    )


class CurrentRoutes(NamedTuple):
    """Describe the current instruction and card for each stored Route.

    Describe the next required play while a Route still has missing steps, or
    its final focus meaning once those steps are complete. Keep the owner, card,
    identity, role, priority, and Save reasons together for the selected
    observer view.

    Attributes:
        active: Boolean membership in the selected observer variant.
        kind: Current prerequisite kind or completed Route's final focus kind.
        priority: Response precedence from the canonical Route priority table.
        owner: Seat responsible for the prescription, or -1 for an absent focus.
        candidate_card_id: Stable ID of the current candidate or final focus.
        identity_mask: uint32 supported identities for the prescription.
        save_reasons: Encoded Save provenance flags, zero while a stage remains.
    """

    active: jax.Array
    kind: jax.Array
    priority: jax.Array
    owner: jax.Array
    candidate_card_id: jax.Array
    identity_mask: jax.Array
    save_reasons: jax.Array


def card_owner_and_slot(
    hand_card_ids: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Find the owner and hand slot of every stable card ID.

    Record each current card's player and slot at its Stable Card ID. Leave -1
    for both coordinates when the card is no longer in a hand.

    Args:
        hand_card_ids: Unique current Stable Card IDs shaped [B, P, H], with -1
            for unoccupied slots.

    Returns:
        A tuple (owner, slot) of int8 arrays shaped [B, C]. Each identifies the
        current coordinates of a card, or -1 when that card is absent.
    """
    # Stable Card IDs are unique across the hands. Write their coordinates
    # directly instead of comparing every hand slot with all fifty IDs.
    batch, players, hand_size = hand_card_ids.shape
    cards = hand_card_ids.reshape(batch, -1)
    destinations = jnp.where(cards >= 0, cards, hsm_types.MAX_CARDS)
    row = jnp.arange(batch)[:, None]
    empty = jnp.full((batch, hsm_types.MAX_CARDS), -1, dtype=jnp.int8)
    owners = jnp.repeat(jnp.arange(players, dtype=jnp.int8), hand_size)
    slots = jnp.tile(jnp.arange(hand_size, dtype=jnp.int8), players)
    owner = empty.at[row, destinations].set(owners[None], mode="drop")
    slot = empty.at[row, destinations].set(slots[None], mode="drop")
    return owner, slot


def _current_stage_card(
    state: hsm_types.HSMState, cursor: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Read the selected candidate and identity at each Route step.

    Get the candidate list and candidate index at each supplied cursor. Select
    the indexed card and return it with the identity required at that step.

    Args:
        state: Batched state containing Route candidate and prerequisite arrays.
        cursor: In-range prerequisite indices shaped [B, R].

    Returns:
        A tuple (candidate_card_id, required_mask), each shaped [B, R]. Stored
        candidate indices are clipped to the candidate axis before gathering;
        unused stages retain their stored sentinel values.
    """
    # Read the candidate at the current prerequisite and candidate cursor.
    candidates = jnp.take_along_axis(
        state.route_candidate_card_ids, cursor[..., None, None], axis=2, mode="clip"
    )[..., 0, :]
    indices = jnp.take_along_axis(
        state.route_candidate_indices, cursor[..., None], axis=2, mode="clip"
    )[..., 0]
    candidate = jnp.take_along_axis(
        candidates,
        jnp.clip(indices, 0, candidates.shape[2] - 1)[..., None],
        axis=2, mode="clip",
    )[..., 0]
    required = jnp.take_along_axis(
        state.route_prerequisite_identity_masks, cursor[..., None], axis=2, mode="clip"
    )[..., 0]
    return candidate, required


def current_routes(
    state: hsm_types.HSMState, variant_index: jax.Array
) -> CurrentRoutes:
    """Read the current Route instructions for one view per game.

    Check which Routes belong to the selected observer interpretation. For
    Routes with unfinished steps, read the required role, owner, candidate, and
    identity. Otherwise use the focus card and final meaning, then attach the
    role priority and any Save reasons.

    Args:
        state: Batched state containing Route storage and current hand IDs.
        variant_index: Observer variant indices shaped [B], within bitset width.

    Returns:
        CurrentRoutes with [B, R] fields. Pending Routes use the current
        prerequisite; completed Routes use their final focus and its current
        owner. Only active is variant-filtered; other fields remain populated
        for inactive Routes and must be interpreted with that mask.
    """
    # Gather each active route's current owner, card, and required identity.
    batch = jnp.arange(state.hand_card_ids.shape[0], dtype=jnp.int32)
    bit = jnp.left_shift(jnp.uint32(1), variant_index.astype(jnp.uint32))
    active = (state.route_variant_bits & bit[:, None]) != 0
    cursor = jnp.clip(
        state.route_cursor.astype(jnp.int32),
        0,
        hsm_types.MAX_PREREQUISITES - 1,
    )
    stage = state.route_cursor < state.route_prerequisite_count
    kind = jnp.take_along_axis(
        state.route_prerequisite_kinds, cursor[..., None], axis=2, mode="clip"
    )[..., 0]
    owner = jnp.take_along_axis(
        state.route_prerequisite_owners, cursor[..., None], axis=2, mode="clip"
    )[..., 0]
    candidate, required = _current_stage_card(state, cursor)
    card_owner, _ = card_owner_and_slot(state.hand_card_ids)
    safe_focus = jnp.clip(
        state.route_focus_card_id, 0, hsm_types.MAX_CARDS - 1
    )
    final_owner = card_owner[batch[:, None], safe_focus]
    final_kind = state.route_final_kind & jnp.int8(hsm_types.ROUTE_KIND_MASK)
    current_kind = jnp.where(stage, kind, final_kind).astype(jnp.int8)
    save_reasons = jnp.where(
        stage,
        jnp.int8(0),
        state.route_final_kind & jnp.int8(hsm_types.SAVE_REASON_MASK),
    )
    return CurrentRoutes(
        active,
        current_kind,
        hsm_types.ROUTE_PRIORITY_TABLE[current_kind.astype(jnp.int32)],
        jnp.where(stage, owner, final_owner).astype(jnp.int8),
        jnp.where(stage, candidate, state.route_focus_card_id).astype(
            jnp.int8
        ),
        jnp.where(stage, required, state.route_identity_mask),
        save_reasons,
    )


def remaining_prerequisites(state: hsm_types.HSMState) -> jax.Array:
    """Mark the required Route steps that have not been completed.

    Compare each stored step position with the current cursor and the Route's
    required-step count. Keep positions from the cursor onward and exclude
    positions beyond the final required step.

    Args:
        state: Batched state with Route cursors and prerequisite counts.

    Returns:
        A boolean [B, R, K] mask covering positions from cursor inclusive to
        prerequisite_count exclusive, without filtering Route membership.
    """
    # Keep only unfinished prerequisites from the public route cursor onward.
    positions = jnp.arange(state.route_candidate_indices.shape[-1])
    return (positions >= state.route_cursor[..., None]) & (
        positions < state.route_prerequisite_count[..., None]
    )


def _mark_gotten(gotten, cards, active):
    """Mark active card references without expanding multidimensional indices.

    Args:
        gotten: Existing Boolean flags shaped [games, variants, cards].
        cards: Stable Card IDs broadcastable to the active references.
        active: Boolean references with leading game and variant dimensions.

    Returns:
        Flags including every active valid reference on its original coordinates.
    """
    # One linear offset identifies each observer's card bank. Invalid references
    # use the complete array's sentinel so they cannot spill into the next bank.
    games, variants, card_count = gotten.shape
    offsets = jnp.arange(games * variants, dtype=jnp.int32).reshape(
        (games, variants) + (1,) * (active.ndim - 2)
    ) * card_count
    valid = active & (cards >= 0) & (cards < card_count)
    indices = jnp.where(valid, offsets + cards, gotten.size)
    # Duplicate references all add the same True fact; none can erase a prior one.
    marked = gotten.reshape(-1).at[indices.reshape(-1)].max(
        valid.reshape(-1), mode="drop"
    )
    return marked.reshape(gotten.shape)


def effective_gotten(
    state: hsm_types.HSMState,
    literal_gotten: jax.Array,
    inferred_finesses: jax.Array,
) -> jax.Array:
    """Combine literal clues with owner-supported current and waiting finesses.

    Args:
        state: Batched state containing current stable hand IDs.
        literal_gotten: Boolean public clue flags shaped [B, C].
        inferred_finesses: Owner-established Finesse masks [B, V, P, H].

    Returns:
        Boolean flags [B, V, C] for clued cards and supported finesse cards.
    """
    # The shared owner projection already covers every remaining stage. Reusing
    # it keeps a recipient's unsupported hypothesis out of clue calculations.
    obligated = jnp.zeros(
        inferred_finesses.shape[:2] + (hsm_types.MAX_CARDS,),
        dtype=jnp.bool_,
    )
    obligated = _mark_gotten(
        obligated, state.hand_card_ids[:, None], inferred_finesses != 0
    )
    return literal_gotten[:, None] | obligated


def gather_card_values(
    hand_card_ids: jax.Array,
    values: jax.Array,
    card_ids: jax.Array,
) -> jax.Array:
    """Look up hand values using stable card IDs.

    Find the current owner and slot of each requested card, then read its value
    from the hand arrays. Return zero for negative IDs or cards that are no
    longer held, keeping any extra dimensions of the stored values.

    Args:
        hand_card_ids: Current Stable Card IDs shaped [B, P, H], with -1 absent.
        values: Hand values shaped [B, P, H, ...].
        card_ids: Requested Stable Card IDs shaped [B, ...]; use -1 for absent
            requests and otherwise IDs in [0, MAX_CARDS).

    Returns:
        Values with card_ids.shape followed by values' axes after the hand
        axis. Requests for absent cards return zeros of values.dtype.
    """
    # Resolve stable references before reading values from current hand slots.
    owner, slot = card_owner_and_slot(hand_card_ids)
    batch = jnp.arange(values.shape[0], dtype=jnp.int32).reshape(
        (values.shape[0],) + (1,) * (card_ids.ndim - 1)
    )
    safe_cards = jnp.clip(card_ids, 0, hsm_types.MAX_CARDS - 1)
    # One flat index avoids constructing an owner/slot index tuple for every
    # requested card. Keep batches disjoint in both reference and value lookups.
    references = batch * hsm_types.MAX_CARDS + safe_cards
    selected_owner = owner.reshape(-1)[references]
    selected_slot = slot.reshape(-1)[references]
    hand_size = values.shape[2]
    positions = (
        batch * values.shape[1] * hand_size
        + jnp.clip(selected_owner, 0, values.shape[1] - 1) * hand_size
        + jnp.clip(selected_slot, 0, hand_size - 1)
    )
    gathered = values.reshape((-1,) + values.shape[3:])[positions]
    valid = (card_ids >= 0) & (selected_owner >= 0) & (selected_slot >= 0)
    valid = valid.reshape(valid.shape + (1,) * (gathered.ndim - valid.ndim))
    return jnp.where(valid, gathered, jnp.zeros((), gathered.dtype))


def effective_candidate_cards(
    state: hsm_types.HSMState, effective_indices: jax.Array
) -> jax.Array:
    """Read the current Route card for each observer interpretation.

    Take the candidate list at each Route's current required step and select the
    index chosen in each observer view. Use the focus card instead when the
    Route has no required steps left.

    Args:
        state: Batched state containing candidate lists, cursors, and focuses.
        effective_indices: Candidate indices shaped [B, V, R], clipped to the
            candidate axis before gathering.

    Returns:
        Stable Card IDs shaped [B, V, R]. Pending Routes use the effective
        candidate of their current stage; completed Routes use the focus.
        Route membership and feasibility are not masked here.
    """
    # Read each interpretation's supported current card by stable ID.
    cursor = jnp.clip(
        state.route_cursor.astype(jnp.int32),
        0,
        hsm_types.MAX_PREREQUISITES - 1,
    )
    candidates = jnp.take_along_axis(
        state.route_candidate_card_ids, cursor[..., None, None], axis=2, mode="clip"
    )[..., 0, :]
    candidates = jnp.broadcast_to(
        candidates[:, None], effective_indices.shape + (candidates.shape[2],)
    )
    selected = jnp.take_along_axis(
        candidates,
        jnp.clip(effective_indices, 0, candidates.shape[3] - 1)[..., None],
        axis=3, mode="clip",
    )[..., 0]
    pending = state.route_cursor < state.route_prerequisite_count
    return jnp.where(
        pending[:, None], selected, state.route_focus_card_id[:, None]
    )

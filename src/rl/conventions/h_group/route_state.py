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

from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import route_constraints
from rl.conventions.h_group import route_store


def response_event(identity_mask, candidates, action_kind, card_id, transition):
    """Compare original response candidates with one public action.

    Args:
        identity_mask: Required identities broadcastable to candidates.
        candidates: Stable card IDs with a leading game axis.
        action_kind: Canonical action kinds shaped [B].
        card_id: Selected stable card IDs shaped [B].
        transition: Public event carrying revealed identities and play success.

    Returns:
        Selected-play flags, identity matches, and public success flags with
        broadcastable candidate axes. Callers retain their own proof gates.
    """
    # Keep each caller's original observer or candidate window coordinates.
    shape = (candidates.shape[0],) + (1,) * (candidates.ndim - 1)
    played = action_kind.reshape(shape) == int(hsm_types.ActionKind.PLAY)
    selected = played & (candidates == card_id.reshape(shape))
    identity = jnp.clip(transition.revealed_identity, 0, hsm_types.NUM_IDENTITIES - 1)
    revealed = jnp.left_shift(jnp.uint32(1), identity.astype(jnp.uint32))
    matches = (identity_mask & revealed.reshape(shape)) != 0
    return selected, matches, transition.play_successful.reshape(shape)


def group_keys(state):
    """Identify alternatives belonging to the same clue and focus.

    Args:
        state: Stored clue groups and stable focus card references.

    Returns:
        Integer keys [B, R], with a separate key for each unassigned group.
    """
    # An unassigned record remains independent even when its focus is shared.
    width = state.route_group_id.shape[-1]
    independent = jnp.arange(width, dtype=jnp.int32) + width
    groups = jnp.where(state.route_group_id >= 0, state.route_group_id, independent)
    return groups * hsm_types.MAX_CARDS + state.route_focus_card_id


def group_masks(keys, masks):
    """Union each original row's masks with its equal-key alternatives.

    Args:
        keys: Original group keys with a final record axis.
        masks: Boolean or packed masks with the same record width and
            broadcastable batches.

    Returns:
        Group unions on original record coordinates, retaining the mask dtype.
    """
    # Bound temporary comparisons by visiting eight original query rows at once.
    width = 8
    count = keys.shape[-1]
    padding = (-count) % width if count else width
    queries = jnp.pad(keys, ((0, 0),) * (keys.ndim - 1) + ((0, padding),))
    shape = jnp.broadcast_shapes(keys.shape[:-1], masks.shape[:-1])
    result = jnp.zeros(shape + (count + padding,), dtype=masks.dtype)

    def collect(index, grouped):
        """Write one query slice's complete group unions.

        Args:
            index: Original query slice being visited.
            grouped: Previously completed group unions on padded coordinates.

        Returns:
            Group unions including this slice's original queries.
        """
        # Each query sees every original record, preserving inactive holes.
        selected = jax.lax.dynamic_slice_in_dim(queries, index * width, width, -1)
        same = selected[..., :, None] == keys[..., None, :]
        combined = mask_reductions.union(jnp.where(
            same, masks[..., None, :], jnp.zeros((), masks.dtype)
        ), axis=-1)
        return jax.lax.dynamic_update_slice_in_dim(grouped, combined, index * width, -1)

    # Padding affects only query positions and disappears before publishing results.
    return jax.lax.fori_loop(0, (count + padding) // width, collect, result)[..., :count]


def group_membership(keys, membership):
    """Share group membership without mixing observer interpretations.

    Args:
        keys: Original clue-group and focus keys shaped [B, R].
        membership: Boolean observer memberships shaped [B, V, R], with V <= 32.

    Returns:
        Boolean memberships [B, V, R] including each observer's group siblings.
    """
    # Each bit carries one observer through the shared group union.
    bits = jnp.uint32(1) << jnp.arange(membership.shape[1], dtype=jnp.uint32)
    packed = mask_reductions.union(jnp.where(
        membership, bits[None, :, None], jnp.uint32(0)
    ), axis=1)
    grouped = group_masks(keys, packed)
    return (grouped[:, None] & bits[None, :, None]) != 0


def stage_values(values, stage):
    """Read original prerequisite fields at one requested stage per route.

    Args:
        values: Stored fields shaped [B, R, K, ...].
        stage: Scalar stage or requested indices shaped [B, R].

    Returns:
        Fields [B, R, ...], safely gathered without establishing stage activity.
    """
    # Absent stages can be gathered safely; callers retain the original activity.
    stage = jnp.clip(jnp.asarray(stage), 0, values.shape[2] - 1)
    # A shared loop stage selects one slice instead of gathering every route.
    if stage.ndim == 0:
        return jax.lax.dynamic_index_in_dim(values, stage, axis=2, keepdims=False)
    indices = jnp.broadcast_to(stage, values.shape[:2])
    indices = indices.reshape(indices.shape + (1,) * (values.ndim - 2))
    return jnp.take_along_axis(values, indices, axis=2, mode="clip").squeeze(axis=2)


def candidate_window(cards, indices, counts):
    """Locate remaining positions in each original candidate window.

    Args:
        cards: Original stable card references on the final axis.
        indices: First remaining position in each window.
        counts: Original number of candidates in each window.

    Returns:
        Boolean position membership, including absent card references.
    """
    # Keep position membership separate from whether a stored card is present.
    # The promise ledger also needs equality between absent references and slots.
    positions = jnp.arange(cards.shape[-1])
    return ((positions >= indices[..., None]) & (positions < counts[..., None]))


def retained_candidates(cards, indices, counts):
    """Keep present card references within each remaining candidate window.

    Args:
        cards: Original stable card references on the final axis.
        indices: First remaining position in each window.
        counts: Original number of candidates in each window.

    Returns:
        Boolean membership excluding absent card references.
    """
    # Route eligibility requires a real original reference; draws cannot enter it.
    return (cards >= 0) & candidate_window(cards, indices, counts)


def stage_candidate(state, position):
    """Read the stored candidate at each route's requested prerequisite.

    Args:
        state: Original route candidates and saved candidate indices.
        position: Scalar stage or requested stages shaped [B, R].

    Returns:
        Stable card references [B, R], without semantic support filtering.
    """
    # Read the original window before selecting its saved candidate position.
    cards = stage_values(state.route_candidate_card_ids, position)
    indices = stage_values(state.route_candidate_indices, position)
    return jnp.take_along_axis(
        cards, jnp.clip(indices, 0, cards.shape[-1] - 1)[..., None],
        axis=-1, mode="clip",
    )[..., 0]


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
        & ~jnp.any(retained_identity_stages(state), axis=-1)
        & ~route_constraints.frozen(state)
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
    return candidate_storage.update(state, **changes)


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
    keys = group_keys(state)
    masks = jnp.where(
        membership, state.route_identity_mask[:, None], jnp.uint32(0)
    )
    return group_masks(keys[:, None], masks)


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


def card_positions(hand_card_ids: jax.Array) -> jax.Array:
    """Locate each stable card within the game's flattened current hands.

    Args:
        hand_card_ids: Unique current card IDs shaped [B, P, H], with -1 absent.

    Returns:
        Int8 positions [B, MAX_CARDS], with -1 for cards no longer held.
    """
    # Each original card has one current position; empty slots write nowhere.
    batch, players, hand_size = hand_card_ids.shape
    cards = hand_card_ids.reshape(batch, -1)
    destinations = jnp.where(cards >= 0, cards, hsm_types.MAX_CARDS)
    empty = jnp.full((batch, hsm_types.MAX_CARDS), -1, dtype=jnp.int8)
    positions = jnp.arange(players * hand_size, dtype=jnp.int8)
    return empty.at[jnp.arange(batch)[:, None], destinations].set(
        positions[None], mode="drop"
    )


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
    # Both coordinates come from the same original-card lookup.
    positions = card_positions(hand_card_ids)
    hand_size = hand_card_ids.shape[2]
    owner = jnp.where(positions >= 0, positions // hand_size, jnp.int8(-1))
    slot = jnp.where(positions >= 0, positions % hand_size, jnp.int8(-1))
    return owner, slot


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
    cursor = state.route_cursor
    stage = state.route_cursor < state.route_prerequisite_count
    kind = stage_values(state.route_prerequisite_kinds, cursor) & hsm_types.ROUTE_KIND_MASK
    owner = stage_values(state.route_prerequisite_owners, cursor)
    candidate = stage_candidate(state, cursor)
    required = stage_values(state.route_prerequisite_identity_masks, cursor)
    card_owner, _ = card_owner_and_slot(state.hand_card_ids)
    safe_focus = jnp.clip(
        state.route_focus_card_id, 0, hsm_types.MAX_CARDS - 1
    )
    final_owner = card_owner[batch[:, None], safe_focus]
    final_kind = state.route_final_kind & jnp.int8(hsm_types.ROUTE_KIND_MASK)
    current_kind = jnp.where(stage, kind, final_kind).astype(jnp.int8)
    active &= (state.route_final_kind & hsm_types.ROUTE_IDENTITY_ONLY_FLAG) == 0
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
    ) & ~retained_identity_stages(state) & (
        state.route_prerequisite_kinds != int(hsm_types.RouteKind.NONE)
    )


def retained_identity_stages(state: hsm_types.HSMState) -> jax.Array:
    """Identify original prerequisites retained solely as identity evidence.

    Args:
        state: Compact Route bank with role flags in its existing kind bytes.

    Returns:
        Boolean flags on the prerequisite coordinates, excluding unused stages.
    """
    # A retired response no longer prescribes a play, but its original supplier
    # choices still restrict the same Stable Card IDs.
    positions = jnp.arange(state.route_prerequisite_kinds.shape[-1])
    stored = positions < state.route_prerequisite_count[..., None]
    return stored & (
        state.route_prerequisite_kinds & hsm_types.ROUTE_IDENTITY_ONLY_FLAG != 0
    )


def evidence_prerequisites(state: hsm_types.HSMState) -> jax.Array:
    """Select every live or retained identity condition for exact grounding.

    Args:
        state: Current Route bank, including expired response roles.

    Returns:
        Boolean prerequisite flags for the shared complete-choice solver.
    """
    # Action consumers use remaining_prerequisites; identity queries additionally
    # retain conditional suppliers after another copy completes their stack.
    return (
        remaining_prerequisites(state) | retained_identity_stages(state)
        | route_constraints.stages(state)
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
    *,
    prepared_positions: jax.Array | None = None,
) -> jax.Array:
    """Look up hand values using stable card IDs.

    Find each requested card's current hand position, then read its value.
    Return zero for absent IDs, keeping any extra dimensions of the stored
    values.

    Args:
        hand_card_ids: Current Stable Card IDs shaped [B, P, H], with -1 absent.
        values: Hand values shaped [B, P, H, ...].
        card_ids: Requested Stable Card IDs shaped [B, ...]; use -1 for absent
            requests and otherwise IDs in [0, MAX_CARDS).
        prepared_positions: Optional [B, MAX_CARDS] lookup from card_positions
            for these same unchanged hand_card_ids.

    Returns:
        Values with card_ids.shape followed by values' axes after the hand
        axis. Requests for absent cards return zeros of values.dtype.
    """
    # Reuse the original hand lookup while a caller visits unchanged stages.
    positions = (
        card_positions(hand_card_ids)
        if prepared_positions is None else prepared_positions
    )
    batch = jnp.arange(values.shape[0], dtype=jnp.int32).reshape(
        (values.shape[0],) + (1,) * (card_ids.ndim - 1)
    )
    safe_cards = jnp.clip(card_ids, 0, hsm_types.MAX_CARDS - 1)
    # Keep games disjoint when looking up both references and their values.
    references = batch * hsm_types.MAX_CARDS + safe_cards
    selected = positions.reshape(-1)[references]
    offsets = batch * values.shape[1] * values.shape[2] + jnp.maximum(selected, 0)
    gathered = values.reshape((-1,) + values.shape[3:])[offsets]
    valid = (card_ids >= 0) & (selected >= 0)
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
    candidates = stage_values(state.route_candidate_card_ids, state.route_cursor)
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

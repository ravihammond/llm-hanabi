# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Enumerate bounded, complete choices of retained conditional Clue Groups.

Choices select Route prescriptions and original prerequisite candidates. They
never assign hidden card identities or allocate persistent observer variants.
The caller compiles each complete choice through the existing promise machinery.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import promise_records
from rl.conventions.h_group import route_state

MAX_COMBINATIONS = 256


class ChoicePlan(NamedTuple):
    """Keep one frame's compact route and candidate choice counts.

    Attributes:
        keys: Clue-group/focus keys [R], with independent keys for legacy rows.
        membership: Original active Route membership [R].
        conditional: Rows belonging to a group needing paired repair [R].
        representatives: First active row of each conditional group [R].
        weights: Complete prerequisite choices for each Route [R].
        group_weights: Sum of Route choices in each row's group [R].
        candidates: Eligible original hidden candidates [R, K, H].
        stage_counts: Candidate choice counts [R, K], one for visible suppliers.
        frame_cards: Original Stable Card IDs in matching order [C].
        count: Number of complete group combinations, capped above the budget.
        overflow: Whether the complete traversal exceeds its fixed budget.
    """

    keys: jax.Array
    membership: jax.Array
    conditional: jax.Array
    representatives: jax.Array
    weights: jax.Array
    group_weights: jax.Array
    candidates: jax.Array
    stage_counts: jax.Array
    frame_cards: jax.Array
    count: jax.Array
    overflow: jax.Array


def group_keys(state):
    """Give each Route its clue-group/focus key without merging legacy rows.

    Args:
        state: Current Route group identifiers and Stable Card focuses.

    Returns:
        Integer keys [B, R], shared only by alternatives for the same focus.
    """
    # A missing group identifier means an independent retained prescription.
    width = state.route_group_id.shape[-1]
    independent = jnp.arange(width, dtype=jnp.int32) + width
    groups = jnp.where(
        state.route_group_id >= 0, state.route_group_id, independent
    )
    return groups * hsm_types.MAX_CARDS + state.route_focus_card_id


def conditional_membership(state, membership):
    """Find alternatives sharing an unfinished established or response dependency.

    Args:
        state: Current Route roles, cursors, and group identifiers.
        membership: Applicable Route flags [B, ..., R].

    Returns:
        Boolean flags with the membership shape for complete conditional groups.
    """
    # A paired chain stays paired until all its suppliers finish. Completing
    # an earlier Play must not detach a later Finesse from its focus meaning.
    pending = route_state.remaining_prerequisites(state)
    paired = (state.route_prerequisite_kinds == int(hsm_types.RouteKind.PLAY)) | (
        state.route_prerequisite_kinds == int(hsm_types.RouteKind.PROMPT)
    )
    supplier = jnp.any(pending, axis=-1) & jnp.any(paired, axis=-1)
    shape = (
        (state.route_group_id.shape[0],) + (1,) * (membership.ndim - 2) + (-1,)
    )
    keys = jnp.broadcast_to(group_keys(state).reshape(shape), membership.shape)
    conditional = membership & supplier.reshape(shape)
    present = mask_reductions.lookup(
        keys, conditional.astype(jnp.uint32), keys
    )
    return membership & (present != 0)


def _card_domains(state, frame_cards, domains, physical):
    """Put hidden domains and visible physical facts on Stable Card IDs.

    Args:
        state: One-game current hand registry.
        frame_cards: Hidden assignment card IDs [C], with -1 for absent slots.
        domains: Hidden literal domains [C].
        physical: Exact physical hand masks [P, H].

    Returns:
        Stable identity masks [MAX_CARDS] and hidden-card flags of that shape.
    """
    # Hide the complete joint frame before any supplier is checked.
    hand_ids = state.hand_card_ids[0].reshape(-1)
    slots = jnp.where(hand_ids >= 0, hand_ids, hsm_types.MAX_CARDS)
    stable = jnp.zeros((hsm_types.MAX_CARDS,), dtype=jnp.uint32)
    stable = stable.at[slots].set(physical.reshape(-1), mode="drop")
    slots = jnp.where(frame_cards >= 0, frame_cards, hsm_types.MAX_CARDS)
    stable = stable.at[slots].set(domains, mode="drop")
    hidden = jnp.zeros((hsm_types.MAX_CARDS,), dtype=jnp.bool_)
    return stable, hidden.at[slots].set(True, mode="drop")


def _candidate_choices(state, stable, hidden, omitted_card_id):
    """Count original candidates that can witness each remaining prerequisite.

    Args:
        state: One-game Route candidate bank and prerequisite roles.
        stable: Frame-relative card domains [MAX_CARDS].
        hidden: Flags identifying cards in the matching frame [MAX_CARDS].
        omitted_card_id: Optional target whose own supplier obligation is omitted.

    Returns:
        Eligible hidden candidates [R, K, H] and choice counts [R, K].
    """
    # Remaining original candidates can supply a stage; draws cannot join it.
    cards = state.route_candidate_card_ids[0]
    safe = jnp.clip(cards, 0, hsm_types.MAX_CARDS - 1)
    positions = jnp.arange(cards.shape[-1])
    retained = (positions >= state.route_candidate_indices[0, ..., None]) & (
        positions < state.route_candidate_counts[0, ..., None]
    )
    kinds = state.route_prerequisite_kinds[0]
    designated = kinds == int(hsm_types.RouteKind.FINESSE)
    retained &= ~designated[..., None] | (
        positions == state.route_candidate_indices[0, ..., None]
    )
    matches = (
        stable[safe] & state.route_prerequisite_identity_masks[0, ..., None]
    ) != 0
    eligible = retained & (cards >= 0) & matches
    visible = jnp.any(eligible & ~hidden[safe], axis=-1)
    candidates = eligible & hidden[safe] & ~visible[..., None]
    counts = jnp.where(visible, 1, jnp.sum(candidates, axis=-1))
    pending = route_state.remaining_prerequisites(state)[0]
    required = pending & (
        kinds != int(hsm_types.RouteKind.CONDITIONAL_FINESSE)
    )
    if omitted_card_id is not None:
        # Omission removes the original group's existential requirement. It
        # does not delete the target and force another card to replace it.
        contains_target = jnp.any(
            retained & (cards == omitted_card_id) & (cards >= 0), axis=-1
        )
        required &= ~contains_target
    return candidates & required[..., None], jnp.where(required, counts, 1)


def _group_counts(keys, membership, conditional, weights):
    """Count Route choices and select one representative per conditional group.

    Args:
        keys: Group/focus keys [R].
        membership: Original Route membership [R].
        conditional: Conditional-group membership [R].
        weights: Complete prerequisite choice counts [R].

    Returns:
        First-row flags and group choice counts, both [R].
    """
    # Each active Route contributes to every row with its group key, including
    # inactive rows. This preserves the full count bank without scanning padding.
    rows = jnp.arange(keys.shape[0])

    def add_member(row, carry):
        """Add one active member and exclude later representatives of its group.

        Args:
            row: Original index of an active Route.
            carry: Representative flags and accumulated per-group counts [R].

        Returns:
            Updated flags and counts on every original Route coordinate.
        """
        # Any earlier active member prevents a later row leading this group,
        # even when that earlier member is not itself conditional.
        first, totals = carry
        same = keys == keys[row]
        totals += jnp.where(same, weights[row], 0)
        return first & ~(same & (rows > row)), totals

    first, totals = promise_records.apply_active_records(
        membership, add_member,
        (conditional, jnp.zeros(keys.shape, dtype=jnp.int32)),
    )
    return first, jnp.minimum(totals, MAX_COMBINATIONS + 1)


def prepare_choices(
    state, frame_cards, domains, physical, omitted_card_id=None, forced_choices=None
):
    """Prepare complete conditional choices for one observer/owner frame.

    Args:
        state: One-game bank with the selected observer mapped to membership bit 0.
        frame_cards: Hidden Stable Card IDs [C].
        domains: Literal hidden-card masks [C].
        physical: Exact visible hand facts [P, H].
        omitted_card_id: Optional target exempt from its own focus and supplier
            constraints in a Convention Trash comparison.
        forced_choices: Optional Route membership requiring separate alternatives,
            including prospective connections without established Play stages.

    Returns:
        ChoicePlan preserving every original stage and candidate position.
    """
    # Count only structurally possible prescriptions; matching will check their
    # joint physical and useful-copy compatibility after a whole choice exists.
    membership = state.route_variant_bits[0] != 0
    conditional = conditional_membership(state, membership[None])[0]
    if forced_choices is not None:
        conditional |= membership & forced_choices
    stable, hidden = _card_domains(state, frame_cards, domains, physical)
    candidates, counts = _candidate_choices(state, stable, hidden, omitted_card_id)
    focus = jnp.clip(state.route_focus_card_id[0], 0, hsm_types.MAX_CARDS - 1)
    compatible = (stable[focus] & state.route_identity_mask[0]) != 0
    if omitted_card_id is not None:
        compatible |= state.route_focus_card_id[0] == omitted_card_id
    weights = jnp.prod(counts, axis=-1, dtype=jnp.int32)
    weights = jnp.where(membership & compatible, weights, 0)
    keys = group_keys(state)[0]
    representatives, totals = _group_counts(
        keys, membership, conditional, weights
    )

    def multiply(total, factor):
        """Combine bounded group counts without integer overflow.

        Args:
            total: Bounded count for one collection of groups.
            factor: Bounded count for another collection of groups.

        Returns:
            The combined count, saturated just above traversal capacity.
        """
        # Nonnegative capped products are associative, including impossible groups
        # with zero choices. Both operands stay small enough for exact int32 math.
        return jnp.minimum(total * factor, MAX_COMBINATIONS + 1)

    count = jax.lax.reduce(
        jnp.where(representatives, totals, 1), jnp.int32(1), multiply,
        dimensions=(0,),
    )
    return ChoicePlan(
        keys,
        membership,
        conditional,
        representatives,
        weights,
        totals,
        candidates,
        counts,
        frame_cards,
        count,
        count > MAX_COMBINATIONS,
    )


def _choose_stage(position, carry, state, plan, route):
    """Decode one original candidate and restrict its hidden frame position.

    Args:
        position: Prerequisite position being visited.
        carry: Remaining mixed-radix index and accumulated local domains.
        state: One-game Route bank.
        plan: Prepared frame choice counts.
        route: Selected Route index.

    Returns:
        The residual choice index and updated local restrictions.
    """
    # A visible witness needs no hidden restriction; otherwise one original
    # candidate witnesses this existential stage in the complete combination.
    index, local = carry
    count = jnp.maximum(plan.stage_counts[route, position], 1)
    ordinal = index % count
    candidates = plan.candidates[route, position]
    selected = candidates & (jnp.cumsum(candidates) - 1 == ordinal)
    cards = state.route_candidate_card_ids[0, route, position]
    applies = jnp.any(
        selected[None] & (plan.frame_cards[:, None] == cards[None]), axis=-1
    )
    required = state.route_prerequisite_identity_masks[0, route, position]
    local &= jnp.where(applies, required, hsm_types.FULL_IDENTITY_MASK)
    return index // count, local


def decode_choice(state, plan, index):
    """Decode one complete combination into Route membership and restrictions.

    Args:
        state: One-game Route bank, unchanged by decoding.
        plan: Complete choice counts and original candidate coordinates.
        index: Combination number in [0, plan.count).

    Returns:
        Selected Route membership [R] and candidate restrictions [C].
    """
    # Independent unconditional groups retain their existing inexpensive union.
    selected = plan.membership & ~plan.conditional
    local = jnp.full(plan.frame_cards.shape, hsm_types.FULL_IDENTITY_MASK)

    def choose(row, carry):
        """Select one Route and all its prerequisites for the current group.

        Args:
            row: Active group representative.
            carry: Residual combination index, Route membership, and domains.

        Returns:
            The same tuple after selecting this group's complete prescription.
        """
        # Weighted route intervals include every candidate combination.
        remaining, membership, restrictions = carry
        radix = jnp.maximum(plan.group_weights[row], 1)
        ordinal = remaining % radix
        weights = jnp.where(plan.keys == plan.keys[row], plan.weights, 0)
        ends = jnp.cumsum(weights)
        route = jnp.argmax(ends > ordinal)
        candidate_index = ordinal - (ends[route] - weights[route])
        # Visible and omitted stages have radix one and no hidden restriction.
        # Only original hidden candidates can change the remaining choice.
        stages = jnp.any(plan.candidates[route], axis=-1)
        _, narrowed = promise_records.apply_active_records(
            stages,
            lambda stage, values: _choose_stage(
                stage, values, state, plan, route
            ),
            (candidate_index, restrictions),
        )
        return remaining // radix, membership.at[route].set(True), narrowed

    # Most Route rows are not group representatives. Skip their entire stage
    # decoder instead of calculating and then discarding the same restrictions.
    _, selected, local = promise_records.apply_active_records(
        plan.representatives, choose, (index, selected, local)
    )
    return selected, local

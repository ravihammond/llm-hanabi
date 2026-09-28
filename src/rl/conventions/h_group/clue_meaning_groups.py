# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Group accepted focus alternatives for prospective clue validation.

Keep meaning comparison and observer hand guards together. These groups only
prepare prospective validation; they do not allocate persistent records.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from rl.conventions.h_group import clue_analysis
from rl.conventions.h_group import clue_completion
from rl.conventions.h_group import established_connections
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_masks
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import route_state

MAX_SEMANTIC_GROUPS = 5


def _comparison_fields(
    analysis: clue_analysis.ClueAnalysis, identities: jax.Array
) -> tuple[jax.Array, ...]:
    """Read the Play, Save, and connection fields used to compare meanings.

    Select the requested identities from the direct Play and Save arrays. Add
    the connection validity, prerequisite, and candidate fields, replacing
    unused plan entries with their empty values so those entries do not affect
    comparisons.

    Args:
        analysis: Unconditioned clue evidence for N rows with L compact lanes.
        identities: Int normalized focus identities [N, L], used to select
            identity-indexed fields. Connection fields retain their compact
            order.

    Returns:
        A tuple in this order: direct Play, Five Save, Two Save,
        Critical Save, connection validity, prerequisite count, prerequisite
        masks, candidate card IDs, candidate counts, prerequisite kinds, and
        prerequisite owners. The first six fields have shape [N, L]; remaining
        fields have [N, L, K], except candidate IDs [N, L, K, S]. Inactive
        connection details are replaced with neutral fills before comparison.
    """

    # Compare stored prescriptions; Save Principle eligibility is separate evidence.
    def gather(field: jax.Array) -> jax.Array:
        """Read a meaning field at the requested identity indices.

        Repeat the captured identity indices across any extra field axes and
        select axis 1. Keep the remaining dimensions so fields with different
        payloads can be compared in the same identity order.

        Args:
            field: Array [N, 25, ...] of semantic evidence.

        Returns:
            Array [N, L, ...] selected using the captured normalized identities.
        """
        # Align identity choices with any connection-stage dimensions.
        indices = identities.reshape(
            identities.shape + (1,) * (field.ndim - identities.ndim)
        )
        return jnp.take_along_axis(
            field,
            jnp.broadcast_to(indices, identities.shape + field.shape[2:]),
            axis=1,
        )

    plan = analysis.connection_plan

    def route_field(field: jax.Array, fill: int) -> jax.Array:
        """Clear unused connection-plan entries before comparing them.

        Repeat the plan's validity mask across the field's extra axes. Keep
        valid entries and replace invalid entries with the supplied empty value
        so leftover data cannot make two meanings look different.

        Args:
            field: Connection array [N, L, ...] aligned with the captured plan.
            fill: Neutral scalar, converted to the field dtype for inactive
                lanes.

        Returns:
            An array of the same shape, retaining field only where plan.valid
            holds.
        """
        # Ignore unused payload so it cannot create a spurious distinction.
        mask = plan.valid.reshape(plan.valid.shape + (1,) * (field.ndim - 2))
        return jnp.where(mask, field, fill)

    return (
        gather(analysis.direct_play_lanes),
        gather(analysis.save.five_save),
        gather(analysis.save.two_save),
        gather(analysis.save.critical_save),
        plan.valid,
        route_field(plan.prerequisite_count, 0),
        route_field(plan.prerequisite_masks, 0),
        route_field(plan.candidate_card_ids, -1),
        route_field(plan.candidate_counts, 0),
        route_field(plan.prerequisite_kinds, 0),
        route_field(plan.prerequisite_owners, -1),
    )


def _same_focus_usefulness(
    pre: hsm_types.PreAction,
    analysis: clue_analysis.ClueAnalysis,
    identities: jax.Array,
) -> jax.Array:
    """Check whether focus identities have the same Good Touch usefulness.

    Find the focus's hand slot and read its useful-identity masks for the
    recipient and outside observer. Select the requested identities and compare
    each pair, requiring the same usefulness flags in both views.

    Args:
        pre: Selected-action facts for N rows with valid focus card geometry.
        analysis: Good Touch evidence with giver/recipient useful identity
            masks.
        identities: Int normalized focus identities [N, L].

    Returns:
        Boolean [N, L, L] pairwise equality: true when both identities have the
        same useful/not-useful status in both owner views. Lane validity is
        applied separately by the caller.
    """
    # Keep identities together only when both frames promise the same usefulness.
    _, card_slot = route_state.card_owner_and_slot(pre.view.hand_card_ids)
    batch = jnp.arange(pre.active.shape[0], dtype=jnp.int32)
    safe_focus = jnp.clip(pre.focus_card_id, 0, hsm_types.MAX_CARDS - 1)
    focus_slot = card_slot[batch, safe_focus]
    useful = jnp.take_along_axis(
        analysis.good_touch.useful_identity_masks,
        jnp.clip(focus_slot, 0, pre.view.hand_card_ids.shape[2] - 1)[
            :, None, None
        ],
        axis=2,
    )[..., 0]
    useful_support = (useful[..., None] & hsm_types.IDENTITY_BITS) != 0
    useful_support = jnp.take_along_axis(
        useful_support,
        identities[:, None, :],
        axis=2,
    )
    return jnp.all(
        useful_support[:, :, :, None] == useful_support[:, :, None, :], axis=1
    )


def _same_lane_semantics(
    pre: hsm_types.PreAction, analysis: clue_analysis.ClueAnalysis
) -> tuple[jax.Array, ...]:
    """Find supported focus identities that lead to the same meanings.

    Keep recognized focus identities, put them in identity order, and take the
    fixed number of available choices. Compare their direct Play, Save,
    connection, and focus-usefulness fields. Return the identity choices,
    valid-choice flags, and pairwise equality results.

    Args:
        pre: Selected-action facts for N flattened rows.
        analysis: Unconditioned direct Play, connection, Save, and Good Touch
            evidence aligned with pre.

    Returns:
        A tuple containing int normalized identity indices [N, L], boolean
        recognized-lane validity [N, L], and boolean pairwise semantic equality
        [N, L, L]. Identities are ordered ascending and padded with a clipped
        placeholder; invalid lanes never compare equal. Standard color/rank
        clues have at most L supported focus identities.
    """
    # Find supported identities before comparing their full prescriptions.
    recognized = (
        analysis.direct_play_lanes
        | analysis.connection_lanes
        | analysis.save.valid
    )
    ordered = jnp.sort(
        jnp.where(
            analysis.supported_focus_lanes & recognized,
            hsm_types.IDENTITY_INDEX[None, :],
            hsm_types.NUM_IDENTITIES,
        ),
        axis=1,
    )[:, :MAX_SEMANTIC_GROUPS]
    lane_valid = ordered < hsm_types.NUM_IDENTITIES
    identities = jnp.clip(ordered, 0, hsm_types.NUM_IDENTITIES - 1)
    same = lane_valid[:, :, None] & lane_valid[:, None, :]
    for field in _comparison_fields(analysis, identities):
        equal = field[:, :, None, ...] == field[:, None, :, ...]
        if equal.ndim > 3:
            equal = jnp.all(equal, axis=tuple(range(3, equal.ndim)))
        same &= equal
    same &= _same_focus_usefulness(pre, analysis, identities)
    touches = clue_completion.side_masks(
        pre, analysis, jnp.uint32(1) << identities.astype(jnp.uint32)
    )
    same &= jnp.all(touches[:, :, None] == touches[:, None, :], axis=-1)
    return identities, lane_valid, same


def _focus_group_guards(
    pre: hsm_types.PreAction, focus_slot: jax.Array, filters: jax.Array
) -> jax.Array:
    """Restrict the focus slot for each proposed identity group.

    Start every hand slot with the full set of identities for every group.
    Replace the focus slot with that group's supplied identity filter, leaving
    the other slots unrestricted.

    Args:
        pre: Selected-action facts supplying N rows and hand size H.
        focus_slot: Int focus hand slots [N]; inactive sentinels are clipped.
        filters: Packed focus restrictions [N, MAX_SEMANTIC_GROUPS].

    Returns:
        Packed guards [N, MAX_SEMANTIC_GROUPS, H] restricting only the selected
        slot. Other slots allow all identities. The caller must mask invalid
        focus rows and groups before consuming the guards.
    """
    # Leave the hand free except for the focus restriction of this meaning.
    guards = jnp.full(
        (
            pre.active.shape[0],
            MAX_SEMANTIC_GROUPS,
            pre.view.hand_card_ids.shape[2],
        ),
        hsm_types.FULL_IDENTITY_MASK,
        dtype=jnp.uint32,
    )
    batch = jnp.arange(pre.active.shape[0], dtype=jnp.int32)
    group = jnp.arange(MAX_SEMANTIC_GROUPS, dtype=jnp.int32)[None, :]
    guards = guards.at[
        batch[:, None],
        group,
        jnp.clip(focus_slot, 0, guards.shape[2] - 1)[:, None],
    ].set(filters)
    # A focus filter belongs only to its owner's hand, never an outside hand.
    return jnp.where((pre.target_player == pre.view.outer_observer)[:, None, None],
                     guards, hsm_types.FULL_IDENTITY_MASK)


def _shared_side_promises(pre, analysis, filters, valid):
    """Check whether merging focus groups preserves every side promise.

    Args:
        pre: Selected clue coordinates.
        analysis: Supported focus meanings and useful-touch evidence.
        filters: Candidate focus groups [N, G].
        valid: Enabled groups on those same axes.

    Returns:
        Boolean rows where one shared side vector describes every valid group.
    """
    # Compare only sides: distinct focuses may share a group when their side
    # consequences agree with the complete union of focus possibilities.
    sides = clue_completion.side_masks(pre, analysis, filters)
    shared = clue_completion.side_masks(
        pre, analysis, jnp.full((pre.active.size, 1), hsm_types.FULL_IDENTITY_MASK)
    )
    return jnp.all(~valid[..., None] | (sides == shared), axis=(1, 2))


def _shared_focus_group(pre, analysis, focus_slot, partitions):
    """Keep established alternatives together for the shared promise compiler.

    Args:
        pre: Canonical clue geometry and outer-observer coordinates.
        analysis: Accepted direct Play, Save, and existing connection evidence.
        focus_slot: Focus hand slot for each action/observer row.
        partitions: Existing guards, validity, filters, and meaning masks.

    Returns:
        The same four arrays with one focus union for established-only clues.
        Mixed Prompt/Finesse plans retain their existing separate handling.
    """
    # Complete grouped repair keeps established dependencies paired. Their
    # alternatives need separate Route records, but no persistent hand split.
    guards, valid, filters, meanings = partitions
    simple = established_connections.only_established(analysis.connection_plan)
    combined = identity_masks.pack_membership(
        analysis.direct_play_lanes | analysis.connection_lanes | analysis.save.valid
    )
    simple &= _shared_side_promises(pre, analysis, filters, valid)
    first = jnp.arange(MAX_SEMANTIC_GROUPS) == 0
    combined_filters = jnp.where(first, combined[:, None], jnp.uint32(0))
    combined_valid = first & jnp.any(valid, axis=1)[:, None]
    combined_guards = _focus_group_guards(pre, focus_slot, combined_filters)
    replacement = (
        combined_guards,
        combined_valid,
        combined_filters,
        combined_filters,
    )
    return tuple(
        jnp.where(
            simple.reshape(simple.shape + (1,) * (old.ndim - 1)), new, old
        )
        for old, new in zip(partitions, replacement)
    )


def semantic_partitions(
    pre: hsm_types.PreAction,
    analysis: clue_analysis.ClueAnalysis,
    follows: jax.Array,
) -> tuple[jax.Array, ...]:
    """Group focus identities that give the clue the same meaning.

    Choose the first representative of each distinct meaning and combine the
    identities that match it. When the following clue focuses the outer
    observer's own card, keep separate group restrictions for that slot.
    Established Play and Save choices share one union restriction. Mixed
    Prompt/Finesse prescriptions retain their existing separate focus groups.

    Args:
        pre: Selected-action facts for N flattened observer rows.
        analysis: Unconditioned clue evidence aligned with pre.
        follows: Boolean [N] rows enabled for focus partitioning; active clue
            geometry and focus ownership are checked separately.

    Returns:
        A tuple of packed hand guards [N, L, H], boolean group validity [N, L],
        packed focus filters [N, L], and represented meaning masks [N, L].
        Established meanings share one union. Mixed response groups split a
        receiver-owned focus where needed; an outside observer's hand is never
        restricted by the recipient's focus filter. Ignore invalid entries.
    """
    # Choose one representative for each meaning and collect its identities.
    identities, lane_valid, same = _same_lane_semantics(pre, analysis)
    lanes = jnp.arange(MAX_SEMANTIC_GROUPS, dtype=jnp.int32)
    earlier = lanes[None, None, :] < lanes[None, :, None]
    representative = lane_valid & ~jnp.any(same & earlier, axis=2)
    ordered = jnp.sort(
        jnp.where(representative, lanes[None, :], MAX_SEMANTIC_GROUPS), axis=1
    )
    group_valid = ordered < MAX_SEMANTIC_GROUPS
    safe_group = jnp.clip(ordered, 0, MAX_SEMANTIC_GROUPS - 1)
    members = jnp.take_along_axis(same, safe_group[..., None], axis=1)
    identity_bits = jnp.left_shift(
        jnp.uint32(1), identities.astype(jnp.uint32)
    )
    group_masks = mask_reductions.union(
        jnp.where(members, identity_bits[:, None, :], jnp.uint32(0)), axis=2
    )
    _, card_slot = route_state.card_owner_and_slot(pre.view.hand_card_ids)
    batch = jnp.arange(pre.active.shape[0], dtype=jnp.int32)
    safe_focus = jnp.clip(pre.focus_card_id, 0, hsm_types.MAX_CARDS - 1)
    focus_slot = card_slot[batch, safe_focus]
    group_count = jnp.sum(group_valid, axis=1)
    side_choices = ~_shared_side_promises(pre, analysis, group_masks, group_valid)
    needs_split = (
        follows
        & pre.active
        & (pre.action_kind >= 2)
        & ((pre.target_player == pre.view.outer_observer) | side_choices)
        & (group_count > 0)
    )
    first = jnp.arange(MAX_SEMANTIC_GROUPS) == 0
    valid = jnp.where(
        needs_split[:, None],
        group_valid,
        first[None, :] & (group_count > 0)[:, None],
    )
    filters = jnp.where(
        needs_split[:, None],
        group_masks,
        jnp.where(first[None, :], hsm_types.FULL_IDENTITY_MASK, jnp.uint32(0)),
    )
    meanings = jnp.where(valid, group_masks, jnp.uint32(0))
    guards = _focus_group_guards(pre, focus_slot, filters)
    return _shared_focus_group(
        pre, analysis, focus_slot, (guards, valid, filters, meanings)
    )

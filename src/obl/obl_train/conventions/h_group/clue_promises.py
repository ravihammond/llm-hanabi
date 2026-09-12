# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check whether proposed clue meanings can fit the available cards.

Call project_clue_promises to apply the literal clue, group focus identities
with the same meaning, and check their useful-card and connection requirements
together. Use condition_clue_analysis to remove meanings with no valid card
assignment. Neither call adds stored records. Shapes use N action/observer rows,
H hand slots, L=5 focus choices, G meaning groups, K prerequisite stages, and S
candidates per stage. The C=2*H card positions hold the outer observer first and
the recipient second; only the first half is used when they are the same player.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group import clue_analysis
from obl.obl_train.conventions.h_group import copy_grounding
from obl.obl_train.conventions.h_group import good_touch_semantics
from obl.obl_train.conventions.h_group import hsm_types
from obl.obl_train.conventions.h_group import identity_masks
from obl.obl_train.conventions.h_group import promise_constraints
from obl.obl_train.conventions.h_group import route_state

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
        A tuple in this order: direct Play, any Save, Five Save, Two Save,
        Critical Save, connection validity, prerequisite count, prerequisite
        masks, candidate card IDs, candidate counts, prerequisite kinds, and
        prerequisite owners. The first seven fields have shape [N, L]; remaining
        fields have [N, L, K], except candidate IDs [N, L, K, S]. Inactive
        connection details are replaced with neutral fills before comparison.
    """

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
        mask = plan.valid.reshape(plan.valid.shape + (1,) * (field.ndim - 2))
        return jnp.where(mask, field, fill)

    return (
        gather(analysis.direct_play_lanes),
        gather(analysis.save.valid),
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
    return guards.at[
        batch[:, None],
        group,
        jnp.clip(focus_slot, 0, guards.shape[2] - 1)[:, None],
    ].set(filters)


def _semantic_partitions(
    pre: hsm_types.PreAction,
    analysis: clue_analysis.ClueAnalysis,
    follows: jax.Array,
) -> tuple[jax.Array, ...]:
    """Group focus identities that give the clue the same meaning.

    Choose the first representative of each distinct meaning and combine the
    identities that match it. When the following clue focuses the outer
    observer's own card, keep separate group restrictions for that slot.
    Otherwise, leave the focus unrestricted and use only the first group when a
    recognized meaning exists.

    Args:
        pre: Selected-action facts for N flattened observer rows.
        analysis: Unconditioned clue evidence aligned with pre.
        follows: Boolean [N] rows enabled for focus partitioning; active clue
            geometry and focus ownership are checked separately.

    Returns:
        A tuple of packed hand guards [N, L, H], boolean group validity [N, L],
        packed focus filters [N, L], and represented meaning masks [N, L].
        Receiver-owned focus rows get one group per distinct meaning. Other rows
        with recognized support retain a single unrestricted filter rather than
        splitting the outer observer's hand. Ignore invalid group entries.
    """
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
    identity_bits = jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32))
    group_masks = jnp.bitwise_or.reduce(
        jnp.where(members, identity_bits[:, None, :], jnp.uint32(0)), axis=2
    )
    card_owner, card_slot = route_state.card_owner_and_slot(
        pre.view.hand_card_ids
    )
    batch = jnp.arange(pre.active.shape[0], dtype=jnp.int32)
    safe_focus = jnp.clip(pre.focus_card_id, 0, hsm_types.MAX_CARDS - 1)
    focus_owner = card_owner[batch, safe_focus]
    focus_slot = card_slot[batch, safe_focus]
    group_count = jnp.sum(group_valid, axis=1)
    needs_split = (
        follows
        & pre.active
        & (pre.action_kind >= 2)
        & (focus_owner == pre.view.outer_observer)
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
    return guards, valid, filters, meanings


def _literal_hand_restriction(
    pre: hsm_types.PreAction, owner: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Read a hand and the identities allowed by the literal clue.

    Gather the selected owner's Stable Card IDs and their touched flags. Build
    the clue's color or rank identity mask, use it for touched cards, and use
    its complement for untouched cards.

    Args:
        pre: Selected clue facts for N rows, including touched Stable Card IDs.
        owner: Int hand-owner seats [N]. Valid recipients are expected; inactive
            sentinels are clipped for safe indexing.

    Returns:
        A tuple of Stable Card IDs [N, H] and packed restrictions [N, H].
        Touched slots allow the clue's color/rank identities; untouched slots
        allow their complement. The caller handles empty slots and clue
        applicability.
    """
    batch = jnp.arange(pre.active.shape[0], dtype=jnp.int32)
    safe_owner = jnp.clip(
        owner.astype(jnp.int32), 0, pre.view.hand_card_ids.shape[1] - 1
    )
    cards = pre.view.hand_card_ids[batch, safe_owner]
    safe_cards = jnp.clip(cards, 0, hsm_types.MAX_CARDS - 1)
    touched = pre.touched_card_mask[batch[:, None], safe_cards]
    matches = identity_masks.clue_membership(pre.clue_is_color, pre.clue_value)
    clue_mask = identity_masks.pack_membership(matches)
    restriction = jnp.where(
        touched,
        clue_mask[:, None],
        hsm_types.FULL_IDENTITY_MASK ^ clue_mask[:, None],
    )
    return cards, restriction


def _literal_observer_guards(
    pre: hsm_types.PreAction,
    grounding: hsm_types.GroundingContext,
    recipient: copy_grounding.GroundedDomains,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return the outer observer's hand restrictions after the clue.

    Use the repaired recipient's first hand-sized block as the new guard when an
    active clue targets the outer observer, and use that assignment's
    feasibility. Return unrestricted guards and the existing observer
    feasibility for other rows, still requiring an active row.

    Args:
        pre: Selected-action and observer facts for N rows.
        grounding: Original observer and recipient witnesses before the clue.
        recipient: Joint recipient witness after complete literal conditioning.

    Returns:
        A tuple of packed observer guards [N, H], boolean literal feasibility
        [N], and boolean observer applicability [N]. Active receiver-observer
        rows use the conditioned first half of the joint witness. Other rows get
        unrestricted guards and retain original observer feasibility; inactive
        rows are infeasible.
    """
    applies = (
        pre.active
        & (pre.action_kind >= int(hsm_types.ActionKind.REVEAL_COLOR))
        & (pre.target_player == pre.view.outer_observer)
    )
    hand_size = pre.view.hand_card_ids.shape[-1]
    # Equal owners share the same witness; a clue to another owner leaves the
    # observer-only frame unchanged.
    guards = jnp.where(
        applies[:, None],
        recipient.identity_masks[..., :hand_size],
        hsm_types.FULL_IDENTITY_MASK,
    )
    feasible = pre.active & jnp.where(
        applies, recipient.feasible, grounding.observer_feasible
    )
    return guards, feasible, applies


def _literal_recipient_grounding(
    pre: hsm_types.PreAction,
    grounding: hsm_types.GroundingContext,
    accepted: jax.Array,
) -> tuple[copy_grounding.GroundedDomains, jax.Array]:
    """Apply the literal clue to the recipient's card assignment.

    Find the recipient's touched and untouched card restrictions and apply them
    to the appropriate half of the joint hand array for accepted active clues.
    Repair the assignment under its existing copy and useful-card limits, then
    read the recipient's resulting hand possibilities.

    Args:
        pre: Selected-action facts for N flattened observer rows.
        grounding: Original joint recipient domains, matching, and copy/promise
            constraints with C = 2 * H assignment slots.
        accepted: Boolean [N] rows permitted to apply new literal clue facts.

    Returns:
        A tuple containing repaired GroundedDomains for the joint [N, C] frame
        and packed recipient-hand support [N, H]. Active accepted clues restrict
        the recipient half, or the first half when recipient equals observer;
        other actions add no literal restriction. Inactive rows are infeasible.
    """
    target = jnp.clip(
        pre.target_player.astype(jnp.int32),
        0,
        pre.view.hand_card_ids.shape[1] - 1,
    )
    cards, restriction = _literal_hand_restriction(pre, target)
    hand_size = cards.shape[-1]
    same = pre.target_player == pre.view.outer_observer
    applies = (
        accepted
        & pre.active
        & (pre.action_kind >= int(hsm_types.ActionKind.REVEAL_COLOR))
    )
    domains = grounding.recipient_domains
    first = domains[..., :hand_size] & jnp.where(
        (applies & same)[:, None], restriction, hsm_types.FULL_IDENTITY_MASK
    )
    second = domains[..., hand_size:] & jnp.where(
        (applies & ~same)[:, None], restriction, hsm_types.FULL_IDENTITY_MASK
    )
    domains = jnp.concatenate((first, second), axis=-1)
    repaired = copy_grounding.repair_grounding(
        domains,
        grounding.recipient_valid,
        grounding.recipient_capacities,
        pre.active & grounding.recipient_feasible,
        grounding.recipient_matching,
        max_repairs=hand_size,
        promised=grounding.recipient_promised,
        promise_capacities=grounding.recipient_promise_capacities,
        promise_minimums=grounding.recipient_promise_minimums,
    )
    recipient = jnp.where(
        same[:, None],
        repaired.identity_masks[..., :hand_size],
        repaired.identity_masks[..., hand_size:],
    )
    return repaired, recipient


def _connection_promises(
    analysis: clue_analysis.ClueAnalysis, identity_filters: jax.Array
) -> tuple[jax.Array, ...]:
    """Read the first matching connection plan for each meaning group.

    Find valid plans whose focus identities overlap the group's filter and
    choose the first matching plan. Read its prerequisite cards, identities,
    kinds, and candidate counts, and mark only the required stage positions as
    valid.

    Args:
        analysis: Clue evidence with compact ConnectionPlan lanes for N rows.
        identity_filters: Packed focus identity filters [N, G]. Identities
            within a split group must share the same prerequisite behavior.

    Returns:
        A tuple of candidate Stable Card IDs [N, G, K, S], required identity
        masks [N, G, K], RouteKind values [N, G, K], candidate counts [N, G, K],
        and boolean stage validity [N, G, K]. The first matching valid
        connection supplies the prescription; groups without one have no valid
        stages.
    """
    plan = analysis.connection_plan
    belongs = plan.valid[:, None] & (
        (plan.identity_mask[:, None] & identity_filters[..., None]) != 0
    )
    lane = jnp.argmax(belongs, axis=2)
    row = jnp.arange(identity_filters.shape[0], dtype=jnp.int32)[:, None]
    cards = plan.candidate_card_ids[row, lane]
    masks = plan.prerequisite_masks[row, lane]
    kinds = plan.prerequisite_kinds[row, lane]
    positions = jnp.arange(masks.shape[2], dtype=jnp.int8)
    counts = plan.prerequisite_count[row, lane]
    valid = jnp.any(belongs, axis=2)[..., None] & (
        positions < counts[..., None]
    )
    return cards, masks, kinds, plan.candidate_counts[row, lane], valid


def _recipient_frame_cards(
    pre: hsm_types.PreAction, valid: jax.Array, groups: int
) -> jax.Array:
    """List the outer observer's and recipient's cards for each group.

    Read both hands and join them with the outer observer's hand first. Set
    invalid card positions to -1, then repeat the combined card list for every
    proposed meaning group.

    Args:
        pre: Selected-action facts for N rows with outer and recipient hands.
        valid: Boolean [N, C] slot validity from recipient grounding.
        groups: Static number G of prospective meaning groups.

    Returns:
        Int Stable Card IDs [N, G, C], outer hand first and recipient hand
        second, repeated across groups. Invalid slots are -1, including the
        duplicate recipient half when both owners are the same.
    """
    batch = jnp.arange(pre.active.shape[0], dtype=jnp.int32)
    max_player = pre.view.hand_card_ids.shape[1] - 1
    outer = jnp.clip(pre.view.outer_observer.astype(jnp.int32), 0, max_player)
    target = jnp.clip(pre.target_player.astype(jnp.int32), 0, max_player)
    cards = jnp.concatenate(
        (
            pre.view.hand_card_ids[batch, outer],
            pre.view.hand_card_ids[batch, target],
        ),
        axis=1,
    )
    cards = jnp.where(valid, cards, jnp.int8(-1))
    return jnp.broadcast_to(
        cards[:, None], (cards.shape[0], groups, cards.shape[1])
    )


class _ConnectionEvidence(NamedTuple):
    """Store candidate visibility, matching identities, and existing promises.

    Keep one flag per candidate for validity, membership in the two checked
    hands, visibility outside them, and an exact match to the required identity.
    Also keep whether the card already has a useful-copy promise. Read these
    flags only where valid is true; all fields use [N, G, K, S].

    Attributes:
        valid: Boolean candidates retained by stage validity and candidate
            count.
        in_frame: Boolean candidates appearing in the joint recipient frame.
        visible: Boolean valid candidates outside that assignment frame.
        visible_match: Boolean visible candidates with exact subject support
            matching the prerequisite identity mask.
        already_promised: Boolean candidates already consuming useful-copy
            capacity in the original Stable Card promise registry.
    """

    valid: jax.Array
    in_frame: jax.Array
    visible: jax.Array
    visible_match: jax.Array
    already_promised: jax.Array


def _connection_evidence(
    pre: hsm_types.PreAction,
    cards: jax.Array,
    masks: jax.Array,
    counts: jax.Array,
    valid: jax.Array,
    frame_cards: jax.Array,
    existing_promised: jax.Array,
) -> _ConnectionEvidence:
    """Check where each connection candidate is and what is known about it.

    Read the candidates' identities from the subject view and check whether
    their IDs appear in the two-hand card list. Mark retained candidates outside
    that list as visible, check exact visible matches to the required identity,
    and read their existing useful-card promise flags.

    Args:
        pre: Selected-action facts with subject identity support for N rows.
        cards: Int candidate Stable Card IDs [N, G, K, S].
        masks: Packed required identities [N, G, K].
        counts: Int retained candidate counts [N, G, K].
        valid: Boolean enabled prerequisite stages [N, G, K].
        frame_cards: Int joint assignment Stable Card IDs [N, G, C], with -1 in
            invalid slots.
        existing_promised: Boolean [N, MAX_CARDS] original useful promises.

    Returns:
        Connection evidence with boolean fields [N, G, K, S]. Visibility means
        outside the joint frame; a visible match additionally requires singleton
        subject support. This projection does not add or consume any promises.
    """
    rows, groups, stage_count, candidate_count = cards.shape
    row = jnp.arange(rows, dtype=jnp.int32)[:, None, None, None]
    safe_cards = jnp.clip(cards, 0, hsm_types.MAX_CARDS - 1)
    domains = pre.view.subject_identity_masks[row, safe_cards]
    in_frame = jnp.any(
        frame_cards[..., None, :, None] == cards[..., None, :], axis=3
    )
    candidate_axis = jnp.arange(candidate_count, dtype=jnp.int8)
    candidate_valid = valid[..., None] & (candidate_axis < counts[..., None])
    visible = candidate_valid & ~in_frame
    exact = (domains != 0) & (domains & (domains - jnp.uint32(1)) == 0)
    visible_match = visible & exact & ((domains & masks[..., None]) != 0)
    stable_promised = jnp.broadcast_to(
        existing_promised[:, None, None],
        (rows, groups, stage_count, hsm_types.MAX_CARDS),
    )
    already = jnp.take_along_axis(stable_promised, safe_cards, axis=3)
    return _ConnectionEvidence(
        candidate_valid, in_frame, visible, visible_match, already
    )


def _visible_stage_promises(
    evidence: _ConnectionEvidence,
    position: int,
    required: jax.Array,
    finesse: jax.Array,
    supplier_mask: jax.Array,
    minimums: jax.Array,
    previous_minimums: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Account for visible cards that satisfy a connection stage.

    Check whether a visible Finesse card matches and whether a supplier group
    has a candidate inside the checked hands or a matching visible card. When a
    visible supplier meets the requirement, restore the previous minimum inside
    the hands. Count only newly promised visible copies.

    Args:
        evidence: Candidate evidence for N rows, G groups, and K stages.
        position: Scalar stage index in [0, K), possibly a JAX loop index.
        required: Packed required identities [N, G] for this stage.
        finesse: Boolean [N, G] active Finesse stages.
        supplier_mask: Boolean [N, G] active supplier-group obligations.
        minimums: Int useful-copy lower bounds [N, G, 25] after adding this
            stage.
        previous_minimums: Int lower bounds [N, G, 25] before adding this stage.

    Returns:
        A tuple of adjusted minimums [N, G, 25], new visible-copy loads of the
        same shape, and boolean visible-stage feasibility [N, G]. A matching
        visible supplier restores this stage's hidden-copy lower bound; an
        already-promised supplier adds no load. Hidden assignment feasibility is
        checked separately.
    """
    visible = evidence.visible[:, :, position]
    matches = evidence.visible_match[:, :, position]
    already = evidence.already_promised[:, :, position]
    finesse_visible = finesse & visible[..., 0]
    finesse_ok = matches[..., 0]
    supplier_match = supplier_mask & jnp.any(matches, axis=2)
    has_frame = jnp.any(
        evidence.valid[:, :, position] & evidence.in_frame[:, :, position],
        axis=2,
    )
    feasible = (~finesse_visible | finesse_ok) & (
        ~supplier_mask | has_frame | supplier_match
    )
    restore = supplier_match[..., None] & (
        (required[..., None] & hsm_types.IDENTITY_BITS) != 0
    )
    minimums = jnp.where(restore, previous_minimums, minimums)
    finesse_new = finesse_visible & finesse_ok & ~already[..., 0]
    supplier_old = jnp.any(matches & already, axis=2)
    supplier_new = supplier_match & ~supplier_old
    load_mask = jnp.where(finesse_new | supplier_new, required, jnp.uint32(0))
    loads = ((load_mask[..., None] & hsm_types.IDENTITY_BITS) != 0).astype(
        jnp.int8
    )
    return minimums, loads, feasible


def _condition_finesse(
    local: jax.Array,
    promised: jax.Array,
    frame_cards: jax.Array,
    first_candidate: jax.Array,
    required: jax.Array,
    finesse: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Apply a Finesse requirement to its candidate inside the checked hands.

    Match the first candidate's ID against the combined hand cards. For an
    active Finesse, narrow matching cards to the required identity mask and mark
    them as promised useful cards; leave the other positions unchanged.

    Args:
        local: Packed prospective assignment restrictions [N, G, C].
        promised: Boolean useful-copy obligations [N, G, C].
        frame_cards: Int Stable Card IDs [N, G, C] for the joint assignment.
        first_candidate: Int designated Finesse Stable Card IDs [N, G].
        required: Packed prerequisite identities [N, G].
        finesse: Boolean [N, G] stages requiring Finesse.

    Returns:
        A tuple of updated local restrictions and promised flags, both [N, G,
        C]. Only the designated candidate's frame slot changes when finesse is
        true; candidates outside the frame are handled by visible-stage
        accounting.
    """
    finesse_match = frame_cards == first_candidate[..., None]
    finesse_applies = finesse[..., None] & finesse_match
    local &= jnp.where(
        finesse_applies, required[..., None], hsm_types.FULL_IDENTITY_MASK
    )
    promised |= finesse_applies
    return local, promised


def _apply_connection_stage(
    position: int,
    carry: tuple[jax.Array, ...],
    cards: jax.Array,
    masks: jax.Array,
    kinds: jax.Array,
    valid: jax.Array,
    frame_cards: jax.Array,
    evidence: _ConnectionEvidence,
) -> tuple[jax.Array, ...]:
    """Apply one connection stage to the carried card requirements.

    Read the stage's required identity and kind, then apply any Finesse card
    restriction and the shared supplier-group rule. Check visible candidates,
    update the required counts and visible loads, and combine the stage's
    feasibility with the earlier stages.

    Args:
        position: Scalar stage index in [0, K), possibly a JAX loop index.
        carry: Tuple (local, promised, eligible, minimums, loads, feasible).
            Local and eligible are packed [N, G, C] masks; promised is boolean
            [N, G, C]; minimums and loads are int [N, G, 25]; feasible is
            boolean [N, G]. These contain constraints accumulated before this
            stage.
        cards: Int candidate Stable Card IDs [N, G, K, S].
        masks: Packed prerequisite identities [N, G, K].
        kinds: RouteKind values [N, G, K].
        valid: Boolean enabled stages [N, G, K].
        frame_cards: Int joint assignment Stable Card IDs [N, G, C].
        evidence: Candidate visibility and prior promises for the same stages.

    Returns:
        A carry tuple in the same order and shapes, including this stage's
        candidate restrictions, supplier lower bounds, visible-copy loads, and
        feasibility. Copy-capacity and exact matching checks occur after all
        stages have been accumulated.
    """
    local, promised, eligible, previous_minimums, loads, feasible = carry
    required = masks[:, :, position]
    kind = kinds[:, :, position]
    active = valid[:, :, position]
    finesse = active & (kind == int(hsm_types.RouteKind.FINESSE))
    first_candidate = cards[:, :, position, 0]
    local, promised = _condition_finesse(
        local, promised, frame_cards, first_candidate, required, finesse
    )
    promised, eligible, minimums, supplier_mask = (
        promise_constraints.apply_supplier_group(
            promised,
            eligible,
            previous_minimums,
            frame_cards,
            cards[:, :, position],
            evidence.valid[:, :, position],
            required,
            active,
            kinds=kind,
            candidate_promised=evidence.already_promised[:, :, position],
        )
    )
    minimums, stage_loads, stage_feasible = _visible_stage_promises(
        evidence,
        position,
        required,
        finesse,
        supplier_mask,
        minimums,
        previous_minimums,
    )
    return (
        local,
        promised,
        eligible,
        minimums,
        loads + stage_loads,
        feasible & stage_feasible,
    )


def _add_connection_promises(
    pre: hsm_types.PreAction,
    cards: jax.Array,
    masks: jax.Array,
    kinds: jax.Array,
    counts: jax.Array,
    valid: jax.Array,
    frame_cards: jax.Array,
    local: jax.Array,
    promised: jax.Array,
    eligible: jax.Array,
    minimums: jax.Array,
    promise_capacities: jax.Array,
    existing_promised: jax.Array,
) -> tuple[jax.Array, ...]:
    """Add every connection stage and count its new visible promises.

    Check candidate visibility once, then apply each prerequisite stage in
    order. Compare the added visible useful-copy counts with the available
    limits and subtract them. Restrict promised cards to eligible identities and
    return the updated requirements and feasibility flags.

    Args:
        pre: Safe selected-action facts for N rows.
        cards: Int candidate Stable Card IDs [N, G, K, S].
        masks: Packed prerequisite identities [N, G, K].
        kinds: RouteKind values [N, G, K].
        counts: Int retained candidate counts [N, G, K].
        valid: Boolean enabled prerequisite stages [N, G, K].
        frame_cards: Int joint assignment Stable Card IDs [N, G, C].
        local: Packed assignment restrictions [N, G, C] from focus and touches.
        promised: Boolean existing and prospective useful obligations [N, G, C].
        eligible: Packed supplier-eligibility masks [N, G, C].
        minimums: Int useful-copy lower bounds [N, G, 25].
        promise_capacities: Int remaining useful-copy capacities [N, G, 25].
        existing_promised: Boolean original Stable Card promises [N, MAX_CARDS].

    Returns:
        A tuple of local masks [N, G, C], promised flags [N, G, C], remaining
        useful capacities [N, G, 25], minimums [N, G, 25], and boolean
        feasibility [N, G]. A fixed K-stage JAX loop accumulates obligations,
        avoids charging existing visible promises twice, and applies supplier
        eligibility to promised slots. Final exact assignment repair is left to
        the caller.
    """
    evidence = _connection_evidence(
        pre, cards, masks, counts, valid, frame_cards, existing_promised
    )
    shape = cards.shape[:2]
    loads = jnp.zeros(shape + (hsm_types.NUM_IDENTITIES,), dtype=jnp.int8)
    feasible = jnp.ones(shape, dtype=jnp.bool_)

    def apply(position: int, carry: tuple[jax.Array, ...]):
        """Apply the current prerequisite stage to the loop's arrays.

        Call the shared stage helper with the candidate data and visibility
        facts captured by the enclosing function. Return its updated identity
        restrictions, promise flags, counts, and feasibility for the next stage.

        Args:
            position: Scalar JAX stage index in [0, K).
            carry: Tuple (local, promised, eligible, minimums, loads, feasible)
                with the shapes and meanings documented by
                _apply_connection_stage.

        Returns:
            The same carry structure after adding the selected prerequisite
            stage.
        """
        return _apply_connection_stage(
            position, carry, cards, masks, kinds, valid, frame_cards, evidence
        )

    carry = (local, promised, eligible, minimums, loads, feasible)
    local, promised, eligible, minimums, loads, feasible = jax.lax.fori_loop(
        0, cards.shape[2], apply, carry
    )
    feasible &= jnp.all(loads <= promise_capacities, axis=2)
    capacities = jnp.maximum(promise_capacities - loads, jnp.int8(0))
    local &= jnp.where(promised, eligible, hsm_types.FULL_IDENTITY_MASK)
    return local, promised, capacities, minimums, feasible


def _touch_identity_masks(
    pre: hsm_types.PreAction,
    analysis: clue_analysis.ClueAnalysis,
    recipient_masks: jax.Array,
    identity_filters: jax.Array,
    good_touch_trusted: jax.Array,
) -> jax.Array:
    """Find useful identities promised by each new clue touch.

    Intersect the recipient's Good Touch possibilities with its repaired literal
    hand support. Keep only newly touched cards when the giver's Good Touch
    result is trusted. At the focus, also apply each group's identity filter; a
    zero filter leaves the focus unrestricted.

    Args:
        pre: Safe selected-action facts for N rows.
        analysis: Unconditioned Good Touch evidence aligned with pre.
        recipient_masks: Packed literal recipient-hand support [N, H].
        identity_filters: Packed focus restrictions [N, G]. A zero filter
            denotes the additional independent Good Touch check, without a focus
            meaning.
        good_touch_trusted: Boolean [N] original giver-established Good Touch.

    Returns:
        Packed promise masks [N, G, H], restricted to newly touched cards whose
        useful identities survive literal recipient support and giver trust.
        Focus cards additionally obey nonzero group filters. Zero means that no
        useful-touch promise is created for that slot.
    """
    geometry = good_touch_semantics.selected_clue_geometry(pre.view, pre)
    useful = analysis.good_touch.useful_identity_masks[:, 0] & recipient_masks
    accepted = geometry.newly_touched & good_touch_trusted[:, None]
    # The zero-filter lane checks Good Touch without imposing a focus meaning.
    focus_filters = jnp.where(
        identity_filters != 0, identity_filters, hsm_types.FULL_IDENTITY_MASK
    )
    focus = geometry.card_ids[:, None] == pre.focus_card_id[:, None, None]
    restrictions = jnp.where(
        focus, focus_filters[..., None], hsm_types.FULL_IDENTITY_MASK
    )
    return jnp.where(
        accepted[:, None], useful[:, None] & restrictions, jnp.uint32(0)
    )


def _target_promise_masks(
    pre: hsm_types.PreAction,
    touch_identity_masks: jax.Array,
    identity_filters: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Build the recipient's useful-card flags and identity restrictions.

    Find the focus in the recipient's hand. Mark cards with useful-touch masks
    as promised, and also mark the focus when the group has a meaning. Apply the
    touch masks and focus filter while leaving other card identities
    unrestricted.

    Args:
        pre: Selected-action facts identifying recipient hands and focus cards.
        touch_identity_masks: Packed prospective useful-touch masks [N, G, H].
        identity_filters: Packed focus filters [N, G]; zero means no independent
            focus obligation for that group.

    Returns:
        A tuple of local identity restrictions and boolean promised flags, both
        [N, G, H]. Unpromised slots remain unrestricted. Focus slots with a
        nonzero filter become promised and intersect any useful-touch
        restriction.
    """
    rows = touch_identity_masks.shape[0]
    batch = jnp.arange(rows, dtype=jnp.int32)
    target = jnp.clip(
        pre.target_player.astype(jnp.int32),
        0,
        pre.view.hand_card_ids.shape[1] - 1,
    )
    cards = pre.view.hand_card_ids[batch, target]
    touch_promised = touch_identity_masks != 0
    focus = cards == pre.focus_card_id[:, None]
    has_meaning = identity_filters != 0
    promised = touch_promised | (focus[:, None] & has_meaning[..., None])
    local = jnp.where(
        touch_promised, touch_identity_masks, hsm_types.FULL_IDENTITY_MASK
    )
    local &= jnp.where(
        focus[:, None] & has_meaning[..., None],
        identity_filters[..., None],
        hsm_types.FULL_IDENTITY_MASK,
    )
    return local, promised


def _recipient_promise_frame(
    pre: hsm_types.PreAction,
    grounding: hsm_types.GroundingContext,
    target_local: jax.Array,
    target_promised: jax.Array,
) -> tuple[jax.Array, ...]:
    """Place new recipient requirements into the joint two-hand arrays.

    Repeat the existing promise flags and copy bounds for every meaning group.
    Put the new recipient restrictions in the first half when the recipient is
    the outer observer, or the second half otherwise. Combine new promise flags
    with existing ones and leave other local identities unrestricted.

    Args:
        pre: Selected-action facts for N rows, including outer and recipient
            seats.
        grounding: Original joint recipient witness and useful-copy constraints.
        target_local: Packed recipient-hand restrictions [N, G, H].
        target_promised: Boolean new recipient obligations [N, G, H].

    Returns:
        A tuple (local, promised, eligible, minimums, capacities). The first
        three have shape [N, G, C]: packed restrictions, boolean useful
        promises, and initially unrestricted packed supplier eligibility. The
        final two are int useful-copy bounds [N, G, 25] inherited from
        grounding. Recipient restrictions occupy the first half for equal owners
        and the second otherwise; existing promises are retained throughout the
        frame.
    """
    rows, groups, hand_size = target_local.shape
    frame_shape = (rows, groups, 2 * hand_size)
    local = jnp.full(
        frame_shape, hsm_types.FULL_IDENTITY_MASK, dtype=jnp.uint32
    )
    promised = jnp.broadcast_to(
        grounding.recipient_promised[:, None], frame_shape
    )
    same = pre.target_player == pre.view.outer_observer
    slots = jnp.arange(hand_size, dtype=jnp.int32)[None] + jnp.where(
        same[:, None], 0, hand_size
    )
    group = jnp.arange(groups, dtype=jnp.int32)[None, :, None]
    row = jnp.arange(rows, dtype=jnp.int32)[:, None, None]
    frame_slots = slots[:, None, :]
    local = local.at[row, group, frame_slots].set(target_local)
    promised = promised.at[row, group, frame_slots].set(
        promised[row, group, frame_slots] | target_promised
    )
    eligible = jnp.full(
        frame_shape, hsm_types.FULL_IDENTITY_MASK, dtype=jnp.uint32
    )
    minimums = jnp.broadcast_to(
        grounding.recipient_promise_minimums[:, None],
        (rows, groups, hsm_types.NUM_IDENTITIES),
    )
    capacities = jnp.broadcast_to(
        grounding.recipient_promise_capacities[:, None],
        (rows, groups, hsm_types.NUM_IDENTITIES),
    )
    return local, promised, eligible, minimums, capacities


def _repair_prospective_promises(
    grounding: hsm_types.GroundingContext,
    recipient: copy_grounding.GroundedDomains,
    local: jax.Array,
    promised: jax.Array,
    promise_capacities: jax.Array,
    minimums: jax.Array,
) -> jax.Array:
    """Check whether the proposed promises allow a complete card assignment.

    Intersect each group's restrictions with the repaired literal possibilities.
    Repeat the saved card-validity flags, physical-copy counts, and starting
    assignment for every group, then repair under the proposed useful-card
    limits and return which groups remain feasible.

    Args:
        grounding: Original joint recipient validity and physical copy
            capacities.
        recipient: Literal-conditioned witness with domains and matching [N, C].
        local: Packed prospective restrictions [N, G, C].
        promised: Boolean useful-copy obligations [N, G, C].
        promise_capacities: Int remaining useful-copy capacities [N, G, 25].
        minimums: Int useful-copy lower bounds [N, G, 25].

    Returns:
        Boolean [N, G] exact assignment feasibility after intersecting literal
        support with each group's restrictions. Existing matching witnesses are
        reused for repair; inputs and persistent state remain unchanged.
    """
    rows, groups, card_count = local.shape
    domains = recipient.identity_masks[:, None] & local
    valid = jnp.broadcast_to(grounding.recipient_valid[:, None], local.shape)
    capacities = jnp.broadcast_to(
        grounding.recipient_capacities[:, None],
        (rows, groups, hsm_types.NUM_IDENTITIES),
    )
    repaired = copy_grounding.repair_grounding(
        domains,
        valid,
        capacities,
        jnp.broadcast_to(recipient.feasible[:, None], (rows, groups)),
        jnp.broadcast_to(recipient.matching[:, None], local.shape),
        max_repairs=card_count,
        promised=promised,
        promise_capacities=promise_capacities,
        promise_minimums=minimums,
    )
    return repaired.feasible


def _prospective_promise_validity(
    pre: hsm_types.PreAction,
    analysis: clue_analysis.ClueAnalysis,
    grounding: hsm_types.GroundingContext,
    recipient: copy_grounding.GroundedDomains,
    touch_identity_masks: jax.Array,
    identity_filters: jax.Array,
) -> jax.Array:
    """Check the new useful-touch and connection requirements together.

    Build the recipient's new useful-card flags and identity restrictions, place
    them in the two-hand arrays, and add matching connection requirements.
    Repair the resulting card assignments and require both the connection checks
    and the repair to succeed.

    Args:
        pre: Selected-action facts for N flattened observer rows.
        analysis: Unconditioned clue evidence containing connection
            prescriptions.
        grounding: Original observer-relative joint recipient constraints.
        recipient: Joint recipient witness after literal clue conditioning.
        touch_identity_masks: Packed new useful-touch promises [N, G, H].
        identity_filters: Packed focus filters [N, G], optionally including a
            zero-filter group for independent Good Touch feasibility.

    Returns:
        Boolean [N, G] requiring compatible visible connection suppliers and an
        exact joint assignment satisfying all prospective useful-copy promises.
        The caller separately applies semantic-group and literal-observer masks.
    """
    target_local, target_promised = _target_promise_masks(
        pre, touch_identity_masks, identity_filters
    )
    local, promised, eligible, minimums, capacities = _recipient_promise_frame(
        pre, grounding, target_local, target_promised
    )
    connection = _connection_promises(analysis, identity_filters)
    frame_cards = _recipient_frame_cards(
        pre, grounding.recipient_valid, identity_filters.shape[1]
    )
    local, promised, capacities, minimums, connection_feasible = (
        _add_connection_promises(
            pre,
            *connection,
            frame_cards,
            local,
            promised,
            eligible,
            minimums,
            capacities,
            grounding.stable_promised,
        )
    )
    feasible = _repair_prospective_promises(
        grounding, recipient, local, promised, capacities, minimums
    )
    return connection_feasible & feasible


def project_clue_promises(
    pre: hsm_types.PreAction,
    analysis: clue_analysis.ClueAnalysis,
    grounding: hsm_types.GroundingContext,
    good_touch_trusted: jax.Array,
    *,
    semantic_group_limit: int = MAX_SEMANTIC_GROUPS,
) -> hsm_types.CluePromiseProjection:
    """Check literal clue knowledge and the proposed meaning groups.

    Group focus identities, apply the literal clue, and narrow the proposed hand
    guards. Build the useful-touch promises and check them together with each
    group's connections. Also check Good Touch alone using an extra group
    without a focus meaning, then return the valid groups and their card
    support.

    Args:
        pre: Safe selected-action facts for N flattened observer rows; active
            indicates legal, enabled rows. Non-clue rows may be present.
        analysis: Canonical clue analysis before prospective promise
            conditioning.
        grounding: Existing observer and joint recipient matching witnesses for
            the same boundary, with C = 2 * H recipient-frame slots.
        good_touch_trusted: Boolean [N] original Good Touch acceptance
            established across giver variants and broadcast to the receiving
            observer rows.
        semantic_group_limit: Static retained group count G, normally
            MAX_SEMANTIC_GROUPS. One is sufficient for actor-only classification
            when active observers cannot be recipients; receiver interpretation
            requires all groups.

    Returns:
        CluePromiseProjection containing guarded meaning groups [N, G, H], their
        validity and focus filters [N, G], literal observer/recipient support
        [N, H], and new useful-touch masks [N, G, H]. Per-row boolean fields
        report literal feasibility, observer applicability, recipient
        feasibility, original giver trust, and independent Good Touch
        feasibility. That last check imposes useful touches without requiring
        any focus meaning. No Routes, promises, or observer variants are
        installed in state.
    """
    guards, valid, filters, _ = _semantic_partitions(pre, analysis, pre.active)
    guards = guards[:, :semantic_group_limit]
    valid = valid[:, :semantic_group_limit]
    filters = filters[:, :semantic_group_limit]
    recipient, recipient_masks = _literal_recipient_grounding(
        pre, grounding, pre.active
    )
    literal_guards, literal_feasible, observer_applies = (
        _literal_observer_guards(pre, grounding, recipient)
    )
    guards &= literal_guards[:, None]
    valid &= literal_feasible[:, None]
    promise_filters = jnp.concatenate(
        (filters, jnp.zeros((filters.shape[0], 1), dtype=jnp.uint32)), axis=1
    )
    touch_identity_masks = _touch_identity_masks(
        pre, analysis, recipient_masks, promise_filters, good_touch_trusted
    )
    promise_feasible = _prospective_promise_validity(
        pre,
        analysis,
        grounding,
        recipient,
        touch_identity_masks,
        promise_filters,
    )
    valid &= promise_feasible[:, :semantic_group_limit]
    valid &= recipient.feasible[:, None]
    return hsm_types.CluePromiseProjection(
        guards,
        valid,
        filters,
        literal_guards,
        literal_feasible,
        observer_applies,
        recipient_masks,
        recipient.feasible,
        touch_identity_masks[:, :semantic_group_limit],
        good_touch_trusted,
        promise_feasible[:, -1] & recipient.feasible,
    )


def condition_clue_analysis(
    analysis: clue_analysis.ClueAnalysis,
    projection: hsm_types.CluePromiseProjection,
) -> clue_analysis.ClueAnalysis:
    """Remove clue meanings that have no valid card assignment.

    Combine the focus filters of valid groups and use that identity set to
    narrow direct Plays, connections, and Save fields. Keep Good Touch following
    only when its promise check succeeds, and add a violation when an earlier
    following result fails that check.

    Args:
        analysis: Unconditioned clue evidence with N flattened rows.
        projection: Prospective promise results for those same rows and
            meanings.

    Returns:
        New ClueAnalysis restricted to identities in valid projection groups.
        Direct Play, connections, and every Save class lose unsupported lanes;
        original focus support remains for classification. Independent Good
        Touch infeasibility removes its Follow and adds a Violation when it
        previously followed. The original analysis and capacity evidence are
        unchanged.
    """
    supported = jnp.bitwise_or.reduce(
        jnp.where(projection.valid, projection.identity_filters, jnp.uint32(0)),
        axis=1,
    )
    allowed = (supported[:, None] & hsm_types.IDENTITY_BITS) != 0
    plan = analysis.connection_plan
    plan = plan.replace(
        valid=plan.valid & ((plan.identity_mask & supported[:, None]) != 0)
    )
    save = analysis.save.replace(
        valid=analysis.save.valid & allowed,
        protective=analysis.save.protective & allowed,
        five_class=analysis.save.five_class & allowed,
        two_class=analysis.save.two_class & allowed,
        critical_class=analysis.save.critical_class & allowed,
        five_save=analysis.save.five_save & allowed,
        two_save=analysis.save.two_save & allowed,
        critical_save=analysis.save.critical_save & allowed,
    )
    good_touch_failed = (
        analysis.good_touch_follow & ~projection.good_touch_feasible
    )
    return analysis.replace(
        direct_play_lanes=analysis.direct_play_lanes & allowed,
        connection_plan=plan,
        connection_lanes=analysis.connection_lanes & allowed,
        save=save,
        good_touch_follow=(
            analysis.good_touch_follow & projection.good_touch_feasible
        ),
        good_touch_violation=(
            analysis.good_touch_violation | good_touch_failed
        ),
    )

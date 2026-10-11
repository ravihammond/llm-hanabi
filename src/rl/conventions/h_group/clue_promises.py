# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check whether proposed clue meanings can fit the available cards.

Call project_clue_promises with prepared literal support to group focus identities
with the same meaning, and check their positive information, useful-copy
guarantees, and connections together. Use condition_clue_analysis to remove
meanings with no valid card assignment. Neither call adds stored records.
Shapes use N action/observer rows,
H hand slots, L=5 focus choices, G meaning groups, K prerequisite stages, and S
candidates per stage. The C=2*H card positions hold the outer observer first and
the recipient second; only the first half is used when they are the same player.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from rl.conventions.h_group import clue_analysis
from rl.conventions.h_group import clue_completion
from rl.conventions.h_group import clue_meaning_groups
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import grounding_batches
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import prospective_groups
from rl.conventions.h_group import query_frames
from rl.conventions.h_group import recipient_grounding
from rl.conventions.h_group import semantic_queries
from rl.conventions.h_group import trash_semantics

MAX_SEMANTIC_GROUPS = clue_meaning_groups.MAX_SEMANTIC_GROUPS


def _touch_identity_masks(
    pre: hsm_types.PreAction,
    analysis: clue_analysis.ClueAnalysis,
    recipient_masks: jax.Array,
    identity_filters: jax.Array,
    good_touch_trusted: jax.Array,
) -> jax.Array:
    """Keep supported positive identities for each proposed new clue touch.

    Clean clues retain their existing useful-copy evidence. A bad side touch
    instead preserves recipient-compatible positive identities, including
    duplicates, without promising a distinct useful copy. Final acceptance
    controls insertion after these prospective meanings have been checked.

    Args:
        pre: Safe selected-action facts for N rows.
        analysis: Unconditioned Good Touch evidence aligned with pre.
        recipient_masks: Packed literal recipient-hand support [N, H].
        identity_filters: Packed focus restrictions [N, G]. A zero filter
            denotes the additional independent Good Touch check, without a focus
            meaning.
        good_touch_trusted: Boolean [N] original giver-established Good Touch.

    Returns:
        Packed positive masks [N, G, H], restricted to newly touched cards and
        repaired literal support. Focus cards obey nonzero group filters.
        Weak touches contribute positive evidence only when every supported
        identity remains publicly useful; a public-Trash possibility prevents it.
    """
    geometry = pre.clue_evidence.geometry
    touched = geometry.newly_touched & geometry.valid[:, None]
    # The zero-filter lane checks Good Touch without imposing a focus meaning.
    focus_filters = jnp.where(
        identity_filters != 0, identity_filters, hsm_types.FULL_IDENTITY_MASK
    )
    useful = clue_completion.touch_masks(pre, analysis, focus_filters)
    # Independent touch queries retain the original, unconditioned side facts.
    useful = jnp.where(identity_filters[..., None] == 0,
                       analysis.good_touch.useful_identity_masks[:, None, 0], useful)

    # An accepted exception cannot exclude public Trash from an ambiguous side.
    # Check the recipient's complete support without using giver-private identities.
    unreachable = trash_semantics.unreachable_identity_mask(
        pre.view.public_fireworks, pre.view.public_discards
    )
    positive = geometry.recipient_identity_masks & recipient_masks
    focus = geometry.card_ids == pre.focus_card_id[:, None]
    positive = positive[:, None] & jnp.where(
        focus[:, None], focus_filters[..., None], hsm_types.FULL_IDENTITY_MASK
    )
    positive = jnp.where((positive & unreachable[:, None, None]) == 0, positive, 0)
    supported = jnp.where(good_touch_trusted[:, None, None], useful, positive)
    return jnp.where(
        touched[:, None], supported & recipient_masks[:, None], jnp.uint32(0)
    )


def _target_promise_masks(
    pre: hsm_types.PreAction,
    touch_identity_masks: jax.Array,
    identity_filters: jax.Array,
    requires_useful_copy: jax.Array | bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Build the recipient's useful-card flags and identity restrictions.

    Find the focus in the recipient's hand. Apply every positive touch mask,
    but promise useful copies only for strong touches and a focus with a
    meaning. Leave unrelated card identities unrestricted.

    Args:
        pre: Selected-action facts identifying recipient hands and focus cards.
        touch_identity_masks: Packed prospective positive touch masks [N, G, H].
        identity_filters: Packed focus filters [N, G]; zero means no independent
            focus obligation for that group.
        requires_useful_copy: Touch guarantees [N, G, H], strong by default.

    Returns:
        A tuple of local identity restrictions and boolean promised flags, both
        [N, G, H]. Weak positive slots remain restricted without a useful-copy
        commitment. Focus slots with a nonzero filter become promised and
        intersect any positive touch restriction.
    """

    # Find the focus in the recipient's hand.
    rows = touch_identity_masks.shape[0]
    batch = jnp.arange(rows, dtype=jnp.int32)
    target = jnp.clip(
        pre.target_player.astype(jnp.int32),
        0,
        pre.view.hand_card_ids.shape[1] - 1,
    )
    cards = pre.view.hand_card_ids[batch, target]
    positive = touch_identity_masks != 0
    touch_promised = positive & requires_useful_copy
    focus = cards == pre.focus_card_id[:, None]
    has_meaning = identity_filters != 0
    promised = touch_promised | (focus[:, None] & has_meaning[..., None])
    local = jnp.where(
        positive, touch_identity_masks, hsm_types.FULL_IDENTITY_MASK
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

    # Repeat the existing promise flags and copy bounds for every meaning group.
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
) -> copy_grounding.GroundedDomains:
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
        Exact GroundedDomains for each proposed group, including identity
        support and feasibility. Existing matching witnesses seed the repair;
        inputs and persistent state remain unchanged.
    """

    # Intersect each group's restrictions with the repaired literal possibilities.
    rows, groups, card_count = local.shape
    domains = recipient.identity_masks[:, None] & local
    valid = jnp.broadcast_to(grounding.recipient_valid[:, None], local.shape)
    capacities = jnp.broadcast_to(
        grounding.recipient_capacities[:, None],
        (rows, groups, hsm_types.NUM_IDENTITIES),
    )
    problem = copy_grounding.GroundingProblem(
        domains, valid, capacities, promised, promise_capacities, minimums,
        query_frames.publicly_useful_bits(
            grounding.program, grounding.query_coordinates
        )[:, None],
    )
    # An empty second hand needs only the first hand's numerical coordinates.
    return copy_grounding.repair_hand_frames(
        problem, jnp.broadcast_to(recipient.feasible[:, None], (rows, groups)),
        jnp.broadcast_to(recipient.matching[:, None], local.shape),
        self_frames=~jnp.any(valid[..., card_count // 2:], axis=-1),
    )


def _ordinary_meaning_support(
    pre, grounding, recipient, touches, unconditional, requires_useful_copy=True,
):
    """Check new ordinary promises, reusing feasibility when no promise is added.

    Args:
        pre: Flattened focus and recipient geometry.
        grounding: Shared original constraints and matching geometry.
        recipient: Exact literal recipient support and its existing witness.
        touches: Proposed positive touch masks shaped [N, H].
        unconditional: Packed immediate Play and Save meanings shaped [N].
        requires_useful_copy: Touch guarantees [N, H], strong by default.

    Returns:
        Supported unconditional identities and independent touch feasibility.
    """

    # Conditional clues replace both baseline answers; keep their exact input
    # witness intact in the caller and disable only this unused ordinary work.
    applies = pre.active & (pre.action_kind >= 2) & (pre.target_player >= 0)
    recipient = recipient._replace(feasible=semantic_queries.ordinary_query_feasibility(
        grounding, applies, recipient.feasible
    ))

    def repair():
        """Repair the unconditional union and the independent positive touches.

        Returns:
            Supported focus identities and feasibility from the two exact groups.
        """
        # Keep focus protection separate from the independent Good Touch proof.
        filters = jnp.stack((unconditional, jnp.zeros_like(unconditional)), axis=1)
        touch_groups = jnp.broadcast_to(
            touches[:, None], (touches.shape[0], 2, touches.shape[1])
        )
        target_local, target_promised = _target_promise_masks(
            pre, touch_groups, filters,
            jnp.broadcast_to(requires_useful_copy, touches.shape)[:, None],
        )
        local, promised, _, minimums, capacities = _recipient_promise_frame(
            pre, grounding, target_local, target_promised
        )
        repaired = _repair_prospective_promises(
            grounding, recipient, local, promised, capacities, minimums
        )
        rows = jnp.arange(pre.active.size)
        owners = jnp.clip(pre.target_player, 0, pre.view.hand_card_ids.shape[1] - 1)
        cards = pre.view.hand_card_ids[rows, owners]
        slots = jnp.argmax(cards == pre.focus_card_id[:, None], axis=-1)
        slots += jnp.where(owners == pre.view.outer_observer, 0, cards.shape[-1])
        supported = repaired.identity_masks[rows, 0, slots] & unconditional
        return (
            jnp.where(repaired.feasible[:, 0], supported, 0), repaired.feasible[:, 1]
        )

    # With no added obligation, even positive minima retain the proven feasibility.
    # Actual touches decide this guard; retained trust can outlive action activity.
    changed = jnp.any(recipient.feasible & (unconditional != 0)) | jnp.any(
        recipient.feasible[:, None] & (touches != 0)
    )
    return grounding_batches.run_if_needed(
        changed, repair, (jnp.zeros_like(unconditional), recipient.feasible)
    )


def _accepted_meanings(pre, analysis, grounding, recipient, touches, filters, strengths):
    """Validate each meaning with its own complete assignment support.

    Args:
        pre: Flattened selected-action facts.
        analysis: Incoming immediate, Save, and connected meanings.
        grounding: Shared original constraints and matching geometry.
        recipient: Prepared literal recipient witness.
        touches: Group positive masks followed by independent touches [N, G+1, H].
        filters: Proposed focus meaning groups [N, G].
        strengths: Useful-copy guarantees matching the touch masks [N, G+1, H].

    Returns:
        Unconditional masks, connection masks, touch feasibility, and overflow.
    """
    # Ordinary and conditional meanings keep their own complete support checks.
    lanes = (analysis.direct_play_lanes | analysis.save.five_save
             | analysis.save.two_save | analysis.save.critical_save)
    unconditional = mask_reductions.union(
        jnp.where(lanes, hsm_types.IDENTITY_BITS, 0), axis=-1
    )
    baseline = _ordinary_meaning_support(
        pre, grounding, recipient, touches[:, -1], unconditional, strengths[:, -1]
    )
    return prospective_groups.accepted_meanings(
        pre, analysis, grounding, recipient, touches, filters, unconditional, baseline,
        strengths,
    )


def project_clue_promises(
    pre: hsm_types.PreAction,
    analysis: clue_analysis.ClueAnalysis,
    grounding: hsm_types.GroundingContext,
    good_touch_trusted: jax.Array,
    *,
    literal_recipient: copy_grounding.GroundedDomains,
    literal_recipient_masks: jax.Array,
    literal_overflow: jax.Array,
    semantic_group_limit: int = MAX_SEMANTIC_GROUPS,
) -> hsm_types.CluePromiseProjection:
    """Check literal clue knowledge and the proposed meaning groups.

    Group focus identities, reuse literal support, and narrow the proposed hand
    guards. Build positive touch masks and their useful-copy guarantees, then
    check them with each group's connections. Also check touches in an extra group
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
        literal_recipient: Recipient witness prepared before meaning analysis.
        literal_recipient_masks: Complete recipient hand support [N, H] from
            that same preparation, including positive and negative clue facts.
        literal_overflow: Explicit incomplete retained-group traversal [N].
        semantic_group_limit: Static retained group count G, normally
            MAX_SEMANTIC_GROUPS. One is sufficient for actor-only classification
            when active observers cannot be recipients; receiver interpretation
            requires all groups.

    Returns:
        CluePromiseProjection containing guarded meaning groups [N, G, H], their
        validity and focus filters [N, G], literal observer/recipient support
        [N, H], and new positive touch masks [N, G, H]. Per-row boolean fields
        report literal feasibility, observer applicability, recipient
        feasibility, original giver trust, and independent Good Touch
        feasibility. That last check applies positive touches and their strength
        without requiring a focus meaning. No Routes, promises, or observer
        variants are installed in state.
    """
    # Use the prepared witness unchanged while checking the proposed meanings.
    recipient, recipient_masks = literal_recipient, literal_recipient_masks
    guards, valid, filters, _ = clue_meaning_groups.semantic_partitions(
        pre, analysis, pre.active
    )
    literal_guards, literal_feasible, observer_applies = (
        recipient_grounding.literal_observer_guards(pre, grounding, recipient)
    )
    guards &= literal_guards[:, None]
    valid &= literal_feasible[:, None]
    promise_filters = jnp.concatenate(
        (filters, jnp.zeros((filters.shape[0], 1), dtype=jnp.uint32)), axis=1
    )
    touch_identity_masks = _touch_identity_masks(
        pre, analysis, recipient_masks, promise_filters, good_touch_trusted
    )
    # Only the original clean clue guarantees useful copies; an accepted exception
    # retains its positive information with the same weak strength in every path.
    touch_strengths = jnp.broadcast_to(
        good_touch_trusted[:, None, None], touch_identity_masks.shape
    )
    unconditional, connections, touch_feasible, overflow = _accepted_meanings(
        pre, analysis, grounding, recipient, touch_identity_masks,
        jnp.where(valid, filters, 0), touch_strengths,
    )
    supported = unconditional | mask_reductions.union(connections, axis=-1)
    filters &= supported[:, None]
    valid &= (filters != 0) & recipient.feasible[:, None] & ~overflow[:, None]
    return hsm_types.CluePromiseProjection(
        guards[:, :semantic_group_limit],
        valid[:, :semantic_group_limit],
        filters[:, :semantic_group_limit],
        literal_guards, literal_feasible, observer_applies,
        recipient_masks, recipient.feasible,
        touch_identity_masks[:, :semantic_group_limit],
        touch_strengths[:, :semantic_group_limit],
        good_touch_trusted,
        touch_feasible & recipient.feasible,
        literal_overflow | overflow,
        unconditional, connections,
    )


def _reject_unsafe_connections(
    analysis: clue_analysis.ClueAnalysis,
) -> clue_analysis.ClueAnalysis:
    """Report unsafe connectors after independent meanings have been checked.

    Args:
        analysis: Conditioned meanings retaining original focus possibilities
            and connection rejection evidence.

    Returns:
        Analysis with a Good Touch violation when no safe meaning rescues an
        originally supported identity rejected for its new connector.
    """
    # A genuinely feasible independent meaning may still justify the clue.
    recognized = clue_analysis.giver_recognized_lanes(analysis)
    rejected = (
        analysis.connection_bad_touch_mask[:, None] & hsm_types.IDENTITY_BITS
    ) != 0

    # Original support keeps removed connections visible to the final verdict.
    connection_bad = jnp.any(
        rejected & analysis.supported_focus_lanes & ~recognized, axis=-1
    )
    return analysis.replace(
        good_touch_follow=analysis.good_touch_follow & ~connection_bad,
        unexcused_good_touch_violation=(
            analysis.unexcused_good_touch_violation | connection_bad
        ),
    )


def condition_clue_analysis(
    analysis: clue_analysis.ClueAnalysis,
    projection: hsm_types.CluePromiseProjection,
    pre: hsm_types.PreAction,
) -> clue_analysis.ClueAnalysis:
    """Remove clue meanings that have no valid card assignment.

    Narrow immediate Plays and named Saves by their unconditional support, and
    each connection by its complete assignment support. Preserve chop protection
    from either accepted kind of meaning. Keep Good Touch following only when
    its independent promise check succeeds.

    Args:
        analysis: Unconditioned clue evidence with N flattened rows.
        projection: Prospective promise results for those same rows and
            meanings.
        pre: Original clue geometry used to apply only validated completion facts.

    Returns:
        New ClueAnalysis restricted to identities in valid projection groups.
        Direct Play, connections, and every Save class lose unsupported lanes;
        aggregate protection retains accepted connected Plays. Original focus
        support remains for classification. Independent Good
        Touch infeasibility removes its Follow and adds a Violation when it
        previously followed. The original analysis and capacity evidence are
        unchanged.
    """

    # Keep each meaning's support separate before combining chop protection.
    supported = mask_reductions.union(
        jnp.where(projection.valid, projection.identity_filters, 0), axis=-1
    )
    unconditional = projection.unconditional_masks & supported
    allowed = (unconditional[:, None] & hsm_types.IDENTITY_BITS) != 0
    plan = analysis.connection_plan
    masks = plan.identity_mask & projection.connection_masks & supported[:, None]
    plan = plan.replace(valid=plan.valid & (masks != 0), identity_mask=masks)
    connected = mask_reductions.union(jnp.where(plan.valid, masks, 0), axis=-1)
    completion = analysis.completion_focus_mask & connected
    good_touch = clue_completion.project_good_touch(
        pre.view, pre, analysis.good_touch, completion
    )
    # A connected play protects chop without becoming an unconditional Save.
    connected_lanes = (connected[:, None] & hsm_types.IDENTITY_BITS) != 0
    protected_lanes = allowed | connected_lanes
    save = analysis.save.replace(
        valid=analysis.save.valid & protected_lanes,
        protective=analysis.save.protective & protected_lanes,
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
    conditioned = analysis.replace(
        capacity_ok=analysis.capacity_ok & ~projection.capacity_overflow,
        direct_play_lanes=analysis.direct_play_lanes & allowed,
        connection_plan=plan,
        connection_lanes=connected_lanes,
        completion_focus_mask=completion,
        good_touch=good_touch,
        save=save,
        good_touch_follow=(
            good_touch.follow & projection.good_touch_feasible
        ),
    )
    # Only protection that survives assignment validation can excuse side touches.
    conditioned = clue_analysis.apply_save_exception(conditioned, good_touch_failed)
    return _reject_unsafe_connections(conditioned)

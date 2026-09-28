# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Account for side cards within a complete connected focus explanation."""

import jax.numpy as jnp

from rl.conventions.h_group import good_touch_semantics
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import trash_semantics


def side_masks(pre, analysis, filters):
    """Read side promises for comparing meanings without comparing their focuses.

    Args:
        pre: Selected clue coordinates.
        analysis: Safe connected and ordinary focus meanings.
        filters: Packed focus alternatives for each proposed group [N, G].

    Returns:
        Useful side masks [N, G, H], with the focus slot cleared.
    """
    # Distinct focus identities can share one group when their sides mean the same.
    geometry = good_touch_semantics.selected_clue_geometry(pre.view, pre)
    sides = geometry.card_ids != pre.focus_card_id[:, None]
    return jnp.where(sides[:, None], touch_masks(pre, analysis, filters), 0)


def touch_masks(pre, analysis, filters):
    """Keep the useful side identities left by each complete focus explanation.

    Args:
        pre: Selected clue coordinates.
        analysis: Safe connected and ordinary focus meanings.
        filters: Packed focus alternatives in each proposed group [N, G].

    Returns:
        Useful recipient masks [N, G, H], before giver trust and new-touch gates.
    """
    # A group can reserve only identities supplied in every one of its meanings.
    # Different resulting side promises will therefore require separate groups.
    plan = analysis.connection_plan
    identities = plan.identity.astype(jnp.uint32)
    bits = jnp.uint32(1) << identities
    connected = mask_reductions.union(jnp.where(plan.valid, plan.identity_mask, 0), -1)
    recognized = mask_reductions.union(jnp.where(
        analysis.direct_play_lanes | analysis.connection_lanes | analysis.save.valid,
        hsm_types.IDENTITY_BITS, 0,
    ), -1)
    reserved = ((jnp.uint32(1) << (identities % 5 + 1)) - 1) << (identities // 5 * 5)
    reserved = jnp.where((connected[:, None] & bits) != 0, reserved, bits)
    members = ((filters[..., None] & bits[:, None]) != 0) & (
        (recognized[:, None, None] & bits[:, None]) != 0
    )
    shared = jnp.bitwise_and.reduce(jnp.where(
        members, reserved[:, None], hsm_types.FULL_IDENTITY_MASK
    ), axis=-1)
    # Ordinary connected clues keep their existing shared side promises. Only
    # a possible stack completion creates the linked completion/fallback pair.
    shared = jnp.where(
        jnp.any(members, axis=-1) & (analysis.completion_focus_mask != 0)[:, None],
        shared, 0,
    )
    geometry = good_touch_semantics.selected_clue_geometry(pre.view, pre)
    focus = geometry.card_ids == pre.focus_card_id[:, None]
    restrictions = jnp.where(focus[:, None], filters[..., None], ~shared[..., None])
    return analysis.good_touch.useful_identity_masks[:, None, 0] & restrictions


def completed_focus_masks(view, pre, plan, geometry, context):
    """Find connected focus identities that account for every useful side identity.

    Args:
        view: Original observer-safe card and Trash facts.
        pre: Selected clue and focus coordinates.
        plan: Complete connection prescriptions before assignment validation.
        geometry: The clue's literal recipient and side-card geometry.
        context: Remaining useful identities from the unchanged original boundary.

    Returns:
        Packed focus identities supported by a complete stack explanation.
    """
    # A valid connection supplies the ranks below its focus. A lower conditional
    # fallback supplies only through that lower rank, never its possible successor.
    identities = plan.identity.astype(jnp.uint32)
    bits = jnp.uint32(1) << identities
    reserved = ((jnp.uint32(1) << (identities % 5 + 1)) - 1) << (
        identities // 5 * 5
    )
    connected = mask_reductions.union(
        jnp.where(plan.valid & plan.giver_valid, plan.identity_mask, 0), axis=-1
    )
    valid = (connected[:, None] & bits) != 0
    color = jnp.uint32(31) << (identities // 5 * 5)
    valid &= (context.remaining_useful_mask[:, None] & color & ~reserved) == 0
    focus = geometry.card_ids == pre.focus_card_id[:, None]
    sides = geometry.touched & ~focus
    trash = trash_semantics.trash_identity_mask(view, geometry.card_ids)
    remaining = geometry.recipient_identity_masks & ~trash
    covered = (remaining[:, None] & ~reserved[..., None]) == 0
    complete = valid & jnp.all(~sides[:, None] | covered, axis=-1)
    complete &= geometry.valid[:, None] & jnp.any(sides, axis=-1)[:, None]
    return mask_reductions.union(jnp.where(complete, bits, 0), axis=-1)


def project_good_touch(view, pre, good_touch, complete):
    """Excuse redundant sides when a complete connection supplies their stack.

    Args:
        view: Original observer-safe card facts.
        pre: Selected clue facts and giver-supported focus identities.
        good_touch: Independent literal Good Touch evidence.
        complete: Supported connected focus identities completing their useful stack.

    Returns:
        Good Touch evidence accounting for each connected focus explanation.
    """
    # Prove completion from the focus and its prerequisites, before adding any
    # promise for a side card. Thus a side cannot justify its own exemption.
    geometry = good_touch_semantics.selected_clue_geometry(view, pre)
    supported = pre.focus_visible_identity_mask
    accepted = (supported & complete) != 0
    accepted &= (supported & ~complete) == 0
    sides = geometry.touched & (geometry.card_ids != pre.focus_card_id[:, None])
    side_bad = good_touch.side_bad_by_card & ~(accepted[:, None] & sides)
    violation = good_touch.focus_bad | jnp.any(side_bad, axis=-1)

    # Only a receiver with no remaining useful side possibility drops that
    # promise outright. Ambiguous meanings are kept for prospective grouping.
    receiver_focus = mask_reductions.union(jnp.where(
        ~sides & geometry.touched, good_touch.useful_identity_masks[:, 0], 0
    ), axis=-1)
    receiver_complete = (receiver_focus != 0) & ((receiver_focus & ~complete) == 0)
    redundant = jnp.stack((receiver_complete, accepted), axis=1)[..., None] & sides[:, None]
    useful = jnp.where(redundant, 0, good_touch.useful_identity_masks)
    follow = good_touch.follow | (accepted & good_touch.focus_good & ~violation)
    return good_touch.replace(
        follow=follow, violation=violation, side_bad_by_card=side_bad,
        useful_identity_masks=useful, giver_accepted=follow,
        known_trash_by_card=good_touch.known_trash_by_card | (
            receiver_complete[:, None] & sides
        ),
    )

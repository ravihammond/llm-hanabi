# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Find Play, Save, and Good Touch meanings for a clue.

Call analyze_clue with the cards and clues visible to an observer. It checks the
proposed clue and the other color-or-rank clue on the same focus, then returns
their meanings and storage needs without changing state. Shapes use N
action/observer rows, H hand slots, and 25 identities; uint32 masks store sets
of identities.
"""

from __future__ import annotations

import functools

from flax import struct
import jax
import jax.numpy as jnp

from rl.conventions.h_group import connection_good_touch
from rl.conventions.h_group import connection_semantics
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import good_touch_semantics
from rl.conventions.h_group import hand_geometry
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_masks
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import play_semantics
from rl.conventions.h_group import prospective_groups
from rl.conventions.h_group import route_state
from rl.conventions.h_group import save_semantics


@struct.dataclass
class ClueAnalysis:
    """Store Play, Save, Good Touch, and storage results for a clue.

    Keep the possible focus identities, connection steps, Save reasons, Good
    Touch result, and required storage together. Let later checks remove
    meanings that cannot share the available card copies. Use this immutable
    Flax JAX pytree to pass the results without changing existing values.

    Attributes:
        direct_play_lanes: Boolean [N, 25] immediately playable focus
            identities.
        supported_focus_lanes: Boolean [N, 25] focus identities in the safe
            view.
        connection_plan: Compact ordered prerequisites and suppliers for each
            candidate focus identity, with leading axis N.
        connection_lanes: Boolean [N, 25] focus identities with complete Play
            connections.
        connection_bad_touch_mask: Packed uint32 [N] giver-supported focus
            identities rejected for unsafe new connection promises.
        good_touch: Selected-clue Good Touch evidence for giver and recipient.
        save: Save Principle evidence by row and focus identity.
        side_bad_save_override: Boolean [N] Save exceptions for bad side
            touches.
        good_touch_follow: Boolean [N] Good Touch Follow, further conditioned by
            prospective promise validation when that projection is applied.
        good_touch_violation: Boolean [N] Good Touch Violation after the Save
            exception and any prospective promise validation.
        capacity_ok: Boolean [N] indicating that proposed Routes and Good Touch
            facts fit the remaining bounded storage.
    """

    direct_play_lanes: jax.Array
    supported_focus_lanes: jax.Array
    connection_plan: connection_semantics.ConnectionPlan
    connection_lanes: jax.Array
    connection_bad_touch_mask: jax.Array
    good_touch: good_touch_semantics.GoodTouchProjection
    save: save_semantics.SaveProjection
    side_bad_save_override: jax.Array
    good_touch_follow: jax.Array
    good_touch_violation: jax.Array
    capacity_ok: jax.Array


def giver_recognized_lanes(analysis: ClueAnalysis) -> jax.Array:
    """Read meanings justified by the giver without erasing recipient choices.

    Args:
        analysis: Accepted recipient meanings and original prerequisite proofs.

    Returns:
        Focus identity lanes that can justify giver classification. Conditional
        supplier possibilities remain in analysis for interpretation and notes.
    """
    # A possible hidden supplier cannot certify its own required identity.
    plan = analysis.connection_plan
    connections = connection_semantics.expand_connection_lanes(
        plan.replace(valid=plan.valid & plan.giver_valid)
    )
    return (
        analysis.direct_play_lanes | connections | analysis.save.five_save
        | analysis.save.two_save | analysis.save.critical_save
    )


def direct_clue_routes(
    view: hsm_types.SafeProjection, pre: hsm_types.PreAction
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Find focus identities that can be played immediately.

    Read the possible focus identities and compare each rank with its color's
    firework height. Keep playable identities only for a clue with a valid
    touched focus. Also report whether every possible focus identity is
    playable, requiring at least one possibility.

    Args:
        view: Safe pre-action projection with N flattened rows.
        pre: Selected-action facts aligned with view, including focus support.

    Returns:
        A tuple of boolean arrays: direct Play lanes [N, 25], recognition [N]
        requiring every supported focus identity to be playable, and unfiltered
        focus support [N, 25]. The first two are false for non-clues or invalid
        focus geometry; support is returned independently of action validity.
    """
    # Compare the supported focus ranks with the next public playable ranks.
    supported = (
        pre.focus_visible_identity_mask[:, None] & hsm_types.IDENTITY_BITS
    ) != 0
    playable = (
        view.public_fireworks[:, hsm_types.IDENTITY_COLORS]
        == hsm_types.IDENTITY_RANKS
    )
    is_clue = pre.action_kind >= int(hsm_types.ActionKind.REVEAL_COLOR)
    focus_valid = (
        (pre.focus_card_id >= 0)
        & jnp.any(pre.touched_card_mask, axis=1)
        & (pre.target_player >= 0)
    )
    route_valid = (
        is_clue[:, None] & focus_valid[:, None] & supported & playable
    )
    recognized = jnp.any(supported, axis=1) & jnp.all(
        ~supported | playable, axis=1
    )
    return route_valid, recognized & is_clue & focus_valid, supported


def _good_touch_fact_count(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    good_touch: good_touch_semantics.GoodTouchProjection,
) -> jax.Array:
    """Count newly touched cards that need a Good Touch record.

    Find the recipient's occupied cards, remove cards that already count as
    clued, and check which remaining touches have useful identities in the
    recipient's view. Count those cards once each to estimate the required fact
    slots.

    Args:
        view: Safe pre-action projection with N rows and current gotten cards.
        pre: Selected-action facts with recipient and touched Stable Card IDs.
        good_touch: Selected-clue evidence whose first view is the recipient's.

    Returns:
        An int8 array [N] counting newly touched recipient cards with nonempty
        useful identity support in the recipient's view. Existing facts are
        excluded.
    """
    # Count only new useful touches that require retained fact storage.
    batch = jnp.arange(view.hand_card_ids.shape[0], dtype=jnp.int32)
    target = jnp.clip(
        pre.target_player.astype(jnp.int32),
        0,
        view.hand_card_ids.shape[1] - 1,
    )
    cards = view.hand_card_ids[batch, target]
    safe_cards = jnp.clip(cards, 0, hsm_types.MAX_CARDS - 1)
    newly_touched = (
        (cards >= 0)
        & pre.touched_card_mask[batch[:, None], safe_cards]
        & ~view.gotten[batch[:, None], safe_cards]
    )
    useful = good_touch.useful_identity_masks[:, 0] != 0
    return jnp.sum(newly_touched & useful, axis=1, dtype=jnp.int8)


def _canonical_focus(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    touched_cards: jax.Array,
) -> jax.Array:
    """Find the focus card for a supplied set of clue touches.

    Read the recipient's cards and match the supplied touched IDs to their hand
    slots. Pass those touches, existing clue marks, and Chop to the shared focus
    selector. Convert the selected slot back to its Stable Card ID.

    Args:
        view: Safe pre-action projection with N rows, gotten cards, and chop
            slots.
        pre: Selected-action facts supplying each clue's recipient.
        touched_cards: Boolean [N, MAX_CARDS] touches indexed by Stable Card ID.

    Returns:
        Int8 Stable Card IDs [N] selected by the focus rule, or -1 for no focus.
    """
    # Apply the same focus geometry to the alternative clue's touches.
    batch = jnp.arange(view.early_game.shape[0], dtype=jnp.int32)
    hand_size = view.hand_card_ids.shape[2]
    target = jnp.clip(
        pre.target_player.astype(jnp.int32),
        0,
        view.hand_card_ids.shape[1] - 1,
    )
    hands = view.hand_card_ids[batch, target]
    safe_cards = jnp.clip(hands, 0, hsm_types.MAX_CARDS - 1)
    touched = (hands >= 0) & touched_cards[batch[:, None], safe_cards]
    gotten = view.gotten[batch[:, None], safe_cards]
    focus_slot = hand_geometry.select_focus_slots(
        touched, gotten, view.chop_slots[batch, target]
    )
    focus = jnp.take_along_axis(
        hands, jnp.clip(focus_slot, 0, hand_size - 1)[:, None], axis=1
    )[:, 0]
    return jnp.where(focus_slot >= 0, focus, -1).astype(jnp.int8)


def _sibling_clue_pre(
    view: hsm_types.SafeProjection, pre: hsm_types.PreAction
) -> tuple[hsm_types.PreAction, jax.Array]:
    """Build the other color-or-rank clue for the same focus identity.

    Choose the first possible focus identity, switch the clue from color to rank
    or rank to color, and find the cards that could match it. Recalculate the
    focus and return the new clue together with a flag saying whether the
    original focus identity was exact.

    Args:
        view: Safe pre-action projection with N rows and subject identity
            support.
        pre: Selected clue facts, including its recipient and focus identity
            mask.

    Returns:
        A tuple containing the sibling PreAction, with recomputed touches and
        focus, and a boolean [N] indicating singleton original focus support.
        Other PreAction fields are inherited from pre.
    """
    # Build the opposite clue while preserving the same observer information.
    identity = jnp.argmax(
        (
            (
                pre.focus_visible_identity_mask[:, None]
                & hsm_types.IDENTITY_BITS
            )
            != 0
        ).astype(jnp.int8),
        axis=1,
    )
    sibling_is_color = ~pre.clue_is_color
    sibling_value = jnp.where(sibling_is_color, identity // 5, identity % 5)
    matches = identity_masks.pack_membership(
        identity_masks.clue_membership(sibling_is_color, sibling_value)
    )
    target = jnp.clip(
        pre.target_player.astype(jnp.int32),
        0,
        view.hand_card_ids.shape[1] - 1,
    )
    card_owner, _ = route_state.card_owner_and_slot(view.hand_card_ids)
    target_card = card_owner == target[:, None]
    touched = target_card & ((view.subject_identity_masks & matches[:, None]) != 0)
    focus = _canonical_focus(view, pre, touched)
    batch = jnp.arange(view.early_game.shape[0], dtype=jnp.int32)
    safe_focus = jnp.clip(focus.astype(jnp.int32), 0, hsm_types.MAX_CARDS - 1)
    focus_mask = view.subject_identity_masks[batch, safe_focus]
    action_kind = jnp.where(
        sibling_is_color,
        int(hsm_types.ActionKind.REVEAL_COLOR),
        int(hsm_types.ActionKind.REVEAL_RANK),
    ).astype(pre.action_kind.dtype)
    sibling = pre.replace(
        action_kind=action_kind,
        clue_value=sibling_value.astype(jnp.int8),
        clue_is_color=sibling_is_color,
        touched_card_mask=touched,
        focus_card_id=focus,
        focus_visible_identity_mask=focus_mask,
    )
    exact_focus = (pre.focus_visible_identity_mask != 0) & (
        pre.focus_visible_identity_mask
        & (pre.focus_visible_identity_mask - jnp.uint32(1))
        == 0
    )
    return sibling, exact_focus


def _stack_geometry(
    selected: good_touch_semantics.GoodTouchClueGeometry,
    sibling: good_touch_semantics.GoodTouchClueGeometry,
) -> good_touch_semantics.GoodTouchClueGeometry:
    """Put the selected clue and its alternative on one query axis.

    Stack matching array fields from the two clues along axis 1. This keeps the
    selected clue first and its alternative second so both can use one Good
    Touch calculation.

    Args:
        selected: Selected-clue geometry with leaves shaped [N, ...].
        sibling: Opposite color/rank clue geometry with matching leaf shapes.

    Returns:
        Geometry whose leaves have shape [N, 2, ...], with the selected clue at
        candidate 0 and the sibling at candidate 1.
    """
    # Keep the selected clue and its alternative together for shared checks.
    return jax.tree.map(
        lambda left, right: jnp.stack((left, right), axis=1),
        selected,
        sibling,
    )


def _projection_at(
    projection: good_touch_semantics.GoodTouchProjection, candidate: int
) -> good_touch_semantics.GoodTouchProjection:
    """Read one clue from a combined Good Touch result.

    Select the supplied query index on axis 1 of every array field. The
    resulting object keeps the same fields and all remaining axes, so it can be
    used as the result for that clue alone.

    Args:
        projection: Good Touch evidence with leaves shaped [N, candidates, ...].
        candidate: Valid index on the candidate axis; 0 selects the original
            clue and 1 its sibling in the paired-clue path.

    Returns:
        Good Touch evidence with that candidate axis removed from every leaf.
    """
    # Read one clue's result from the shared paired calculation.
    return jax.tree.map(lambda value: value[:, candidate], projection)


def _safe_connections(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    plan: connection_semantics.ConnectionPlan,
    context: good_touch_semantics.GoodTouchContext,
    good_touch: good_touch_semantics.GoodTouchProjection,
) -> tuple[connection_semantics.ConnectionPlan, jax.Array]:
    """Keep safe connection identities and remember rejected giver meanings.

    Args:
        view: Original observer-safe information before the clue.
        pre: Proposed clue facts aligned with the view.
        plan: Complete candidate connections before prospective conditioning.
        context: Existing useful promises and public trash information.
        good_touch: Literal-touch evidence for this proposed clue.

    Returns:
        The filtered plan and packed rejected giver-supported focus identities.
    """
    # A proposed promise cannot narrow away the uncertainty that makes it unsafe.
    safe_masks = connection_good_touch.safe_focus_masks(
        view, pre, plan, context, good_touch
    )
    rejected = mask_reductions.union(
        jnp.where(
            plan.valid & plan.giver_valid,
            plan.identity_mask & ~safe_masks,
            jnp.uint32(0),
        ),
        axis=-1,
    )

    # Keep safe alternatives without forgetting why the other meanings failed.
    masks = plan.identity_mask & safe_masks
    return plan.replace(
        identity_mask=masks,
        valid=plan.valid & (masks != 0),
        giver_valid=plan.giver_valid & (masks != 0),
    ), rejected


@functools.partial(jax.jit, static_argnames=("topology",))
def _clue_meanings(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    topology: game_topology.Topology,
    context: good_touch_semantics.GoodTouchContext,
    good_touch: good_touch_semantics.GoodTouchProjection,
    delayed_play_lanes: jax.Array,
    recipient_pre: hsm_types.PreAction,
) -> tuple[
    jax.Array,
    jax.Array,
    connection_semantics.ConnectionPlan,
    jax.Array,
    jax.Array,
    save_semantics.SaveProjection,
]:
    """Calculate direct Plays, connections, and Saves for one clue.

    Find immediately playable focus identities, build the possible connection
    steps, and check the Save rules using both kinds of Play support. Return
    these results together with the focus identities that were possible before
    the checks.

    Args:
        view: Safe pre-action projection with N flattened rows.
        pre: Selected clue facts aligned with view.
        topology: Static player order and action geometry for this game size.
        context: Shared Good Touch and copy-availability context for view.
        good_touch: Good Touch evidence for this clue.
        delayed_play_lanes: Boolean [N, 25] established delayed Two Play
            support.
        recipient_pre: Prepared complete recipient view for direct Play and Save.

    Returns:
        A tuple containing direct Play lanes [N, 25], safe focus support [N,
        25], the compact ConnectionPlan, connected Play lanes [N, 25], rejected
        connection identity masks [N], and the SaveProjection.
    """
    # Meaning follows recipient knowledge; classification retains giver evidence.
    direct, _, _ = direct_clue_routes(recipient_pre.view, recipient_pre)
    supported = (pre.focus_visible_identity_mask[:, None] & hsm_types.IDENTITY_BITS) != 0
    plan = connection_semantics.connection_plan(
        view, pre, topology, context, recipient_pre
    )
    plan, connection_bad_touch = _safe_connections(
        view, pre, plan, context, good_touch
    )
    connections = connection_semantics.expand_connection_lanes(plan)
    # The lower focus shares its conditional connection instead of a ready Play.
    direct &= ~connections
    save = save_semantics.save_principle_lanes(
        recipient_pre.view, recipient_pre, direct | connections, good_touch,
        delayed_play_lanes,
    )
    return direct, supported, plan, connections, connection_bad_touch, save


def _side_save_override_eligible(exact_focus, save, good_touch):
    """Identify clues whose bad side touches may need the Save exception.

    Args:
        exact_focus: Rows whose original focus identity is known exactly.
        save: Accepted original protective meanings.
        good_touch: Original focus and side-touch evidence.

    Returns:
        Eligibility before comparing the alternative clue's protection.
    """
    # Only an urgent Save with a useful focus can excuse a bad neighboring touch.
    return (
        exact_focus & jnp.any(save.valid, axis=1)
        & jnp.any(good_touch.side_bad_by_card, axis=1) & ~good_touch.focus_bad
    )


def _paired_clue_meanings(
    view, pre, sibling_pre, topology, context, good_touch, sibling_good_touch,
    delayed_play_lanes, recipient_pre, exact_focus,
):
    """Share one meaning calculation between the selected and alternative clues.

    Args:
        view: Original observer-safe information for both clues.
        pre: Original clue facts.
        sibling_pre: Alternative color-or-rank clue facts.
        topology: Static player and action geometry.
        context: Shared boundary usefulness and copy-availability evidence.
        good_touch: Original clue's Good Touch projection.
        sibling_good_touch: Alternative clue's Good Touch projection.
        delayed_play_lanes: Established delayed Two Play support.
        recipient_pre: Complete recipient interpretation of the original clue.
        exact_focus: Whether each original focus identity is exact.

    Returns:
        Complete original meanings and only the alternative's protective lanes.
        Alternative lanes remain empty when no Save exception can use them.
        Batches with no active clue retain empty meanings throughout.
    """
    # Abstract shapes allocate the original result without executing a third query.
    calculate = functools.partial(
        _clue_meanings, view, topology=topology, context=context,
        delayed_play_lanes=delayed_play_lanes,
    )
    template = jax.eval_shape(
        calculate, pre=pre, good_touch=good_touch, recipient_pre=recipient_pre
    )
    empty = jax.tree.map(lambda value: jnp.zeros(value.shape, value.dtype), template)
    active_clue = jnp.any(
        pre.active & (pre.action_kind >= int(hsm_types.ActionKind.REVEAL_COLOR))
    )

    def pending(carry):
        """Visit the alternative only when its protection can change the result.

        Args:
            carry: Current index, original meanings, and alternative protection.

        Returns:
            Whether the original or necessary alternative calculation remains.
        """
        # Card actions add no clue meanings; an active clue's Save decides continuation.
        index, selected, _ = carry
        needed = _side_save_override_eligible(exact_focus, selected[-1], good_touch)
        return active_clue & (index < 2) & ((index == 0) | jnp.any(needed))

    def visit(carry):
        """Consume one clue's meanings without retaining a second connection bank.

        Args:
            carry: Current index, original meanings, and alternative protection.

        Returns:
            The original meanings plus only alternative lanes needed by the exception.
        """
        # Select the matching recipient interpretation before the shared callsite.
        index, selected, sibling_valid = carry
        first = index == 0
        current_pre, current_touch, current_recipient = jax.lax.cond(
            first,
            lambda: (pre, good_touch, recipient_pre),
            lambda: (sibling_pre, sibling_good_touch, sibling_pre),
        )
        result = calculate(
            pre=current_pre, good_touch=current_touch, recipient_pre=current_recipient
        )
        selected = jax.tree.map(
            lambda old, new: jnp.where(first, new, old), selected, result
        )
        return index + 1, selected, jnp.where(first, sibling_valid, result[-1].valid)

    _, selected, sibling_valid = jax.lax.while_loop(
        pending, visit, (jnp.int32(0), empty, jnp.zeros_like(empty[-1].valid))
    )
    return selected, sibling_valid


def _clue_capacity_available(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    direct: jax.Array,
    plan: connection_semantics.ConnectionPlan,
    good_touch: good_touch_semantics.GoodTouchProjection,
    save: save_semantics.SaveProjection,
    grounding: hsm_types.GroundingContext,
) -> jax.Array:
    """Check whether the proposed clue records fit in storage.

    Count one slot for any direct Play, the distinct connection records, and
    each accepted Save reason. Also count the newly touched useful cards.
    Compare both totals with the free Route and Good Touch slots.

    Args:
        view: Safe projection with remaining Route and Good Touch capacities.
        pre: Selected-action facts for N flattened rows.
        direct: Boolean [N, 25] direct Play focus lanes.
        plan: Compact connections used to count distinct new Routes.
        good_touch: Selected-clue evidence used to count newly useful touches.
        save: Five, Two, and Critical Save support for these rows.
        grounding: Original shared records used to account for reclaimed slots.

    Returns:
        Boolean [N] requiring enough slots for one direct Route when applicable,
        every distinct connection, each supported Save class, and touch facts.
    """
    # Account for every required meaning before accepting bounded storage.
    save_slots = (
        jnp.any(save.five_save, axis=1).astype(jnp.int8)
        + jnp.any(save.two_save, axis=1).astype(jnp.int8)
        + jnp.any(save.critical_save, axis=1).astype(jnp.int8)
    )
    required_slots = (
        jnp.any(direct, axis=1).astype(jnp.int8)
        + connection_semantics.unique_connection_count(plan)
        + save_slots
    )
    required_facts = _good_touch_fact_count(view, pre, good_touch)
    routes_fit = prospective_groups.replacement_capacity(
        pre, grounding, direct, plan, save, required_slots <= view.route_slots_available
    )
    return routes_fit & (
        required_facts <= view.good_touch_slots_available
    )


def _side_bad_save_override(
    pre: hsm_types.PreAction,
    sibling_pre: hsm_types.PreAction,
    exact_focus: jax.Array,
    save: save_semantics.SaveProjection,
    sibling_save_lanes: jax.Array,
    good_touch: good_touch_semantics.GoodTouchProjection,
    sibling_good_touch: good_touch_semantics.GoodTouchProjection,
) -> jax.Array:
    """Check whether a Save excuses bad touches beside the focus.

    Require an exact focus identity, an accepted Save, and a bad side touch
    without a bad focus touch. Then reject the exception if the other clue keeps
    the same focus and protection while satisfying Good Touch.

    Args:
        pre: Original selected clue facts for N rows.
        sibling_pre: Opposite color/rank clue facts through the same identity.
        exact_focus: Boolean [N] confirming singleton original focus support.
        save: Original clue's Save support by focus identity.
        sibling_save_lanes: Sibling clue's protective support by focus identity.
        good_touch: Original clue's Good Touch evidence.
        sibling_good_touch: Sibling clue's Good Touch evidence.

    Returns:
        Boolean [N] allowing an exception only for an urgent Save with exact,
        non-bad focus, bad side touches, and no clean sibling that protects the
        same focus under a shared Save identity.
    """
    # Compare protective meanings before forgiving an otherwise bad side touch.
    same_protection = jnp.any(save.valid & sibling_save_lanes, axis=1)
    clean_sibling = (
        (sibling_pre.focus_card_id == pre.focus_card_id)
        & same_protection
        & sibling_good_touch.follow
    )
    return _side_save_override_eligible(exact_focus, save, good_touch) & ~clean_sibling


def _paired_good_touch(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    sibling_pre: hsm_types.PreAction,
    context: good_touch_semantics.GoodTouchContext,
) -> tuple[
    good_touch_semantics.GoodTouchProjection,
    good_touch_semantics.GoodTouchProjection,
]:
    """Check Good Touch for a clue and its color-or-rank alternative.

    Build the hand and touch information for both clues, stack it into one
    query, and run the shared Good Touch check. Read the selected clue and
    alternative back out as two separate results.

    Args:
        view: Safe pre-action projection with N flattened rows.
        pre: Original selected clue facts.
        sibling_pre: Derived opposite color/rank clue facts for the same rows.
        context: Shared boundary context for both clues.

    Returns:
        A tuple containing the original clue's GoodTouchProjection followed by
        the sibling's, each with its original N leading rows and no candidate
        axis. Both projections retain their giver/recipient view axis.
    """
    # Prepare both clue geometries once for their common usefulness check.
    geometry = _stack_geometry(
        good_touch_semantics.selected_clue_geometry(view, pre),
        good_touch_semantics.selected_clue_geometry(view, sibling_pre),
    )
    paired_good_touch = good_touch_semantics.project_good_touch(
        view, geometry, context
    )
    good_touch = _projection_at(paired_good_touch, 0)
    sibling_good_touch = _projection_at(paired_good_touch, 1)
    return good_touch, sibling_good_touch


def analyze_clue(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    topology: game_topology.Topology,
    context: good_touch_semantics.GoodTouchContext,
    recipient_pre: hsm_types.PreAction,
    grounding: hsm_types.GroundingContext,
) -> ClueAnalysis:
    """Calculate the meanings and storage needs of a clue.

    Build the alternative color-or-rank clue and check Good Touch for both.
    Calculate Play, connection, and Save meanings, check whether a Save excuses
    bad side touches, and count the required storage. Return all results without
    adding any records to state.

    Args:
        view: Safe projection with N flattened action/observer rows.
        pre: Selected-action facts aligned with view. Non-clue rows may be
            present; callers must retain the action's applicability mask.
        topology: Static player order and action geometry matching view.
        context: Good Touch and copy-availability context prepared from view.
        recipient_pre: Prepared complete recipient view of the selected clue.
        grounding: Original shared records and candidate matching coordinates.

    Returns:
        ClueAnalysis with N rows, including supported focus identities, Routes,
        Save exceptions, and available storage. This is the unconditioned
        analysis; prospective promise feasibility is applied separately by
        clue_promises.condition_clue_analysis. Inputs remain unchanged.
    """
    # Combine connection, protection, and usefulness evidence for this clue.
    sibling_pre, exact_focus = _sibling_clue_pre(view, pre)
    good_touch, sibling_good_touch = _paired_good_touch(
        view, pre, sibling_pre, context
    )
    # Only clue meanings consume the established-play proof for a possible Two Save.
    delayed_play_lanes = jax.lax.cond(
        jnp.any(
            pre.active & (pre.action_kind >= int(hsm_types.ActionKind.REVEAL_COLOR))
        ),
        lambda: play_semantics.established_two_play_lanes(
            view, pre, context, recipient_pre.view
        ),
        lambda: jnp.zeros((pre.active.size, hsm_types.NUM_IDENTITIES), jnp.bool_),
    )
    selected, sibling_save_lanes = _paired_clue_meanings(
        view, pre, sibling_pre, topology, context, good_touch, sibling_good_touch,
        delayed_play_lanes, recipient_pre, exact_focus,
    )
    direct, supported, plan, connections, connection_bad_touch, save = selected
    side_override = _side_bad_save_override(
        pre, sibling_pre, exact_focus, save, sibling_save_lanes,
        good_touch, sibling_good_touch,
    )
    capacity_ok = _clue_capacity_available(
        view, pre, direct, plan, good_touch, save, grounding
    ) & ~context.capacity_overflow
    return ClueAnalysis(
        direct_play_lanes=direct,
        supported_focus_lanes=supported,
        connection_plan=plan,
        connection_lanes=connections,
        connection_bad_touch_mask=connection_bad_touch,
        good_touch=good_touch,
        save=save,
        side_bad_save_override=side_override,
        good_touch_follow=good_touch.follow,
        good_touch_violation=good_touch.violation & ~side_override,
        capacity_ok=capacity_ok,
    )

# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Find Play, Save, and Good Touch meanings for a clue.

Call analyze_clue with the cards and clues visible to an observer. It checks the
proposed clue and returns its meanings and storage needs without changing
state. Shapes use N
action/observer rows, H hand slots, and 25 identities; uint32 masks store sets
of identities.
"""

from __future__ import annotations

import functools

from flax import struct
import jax
import jax.numpy as jnp

from rl.conventions.h_group import connection_good_touch
from rl.conventions.h_group import clue_completion
from rl.conventions.h_group import clue_knowledge
from rl.conventions.h_group import connection_semantics
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import good_touch_semantics
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_masks
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import play_semantics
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
        completion_focus_mask: Connected focus identities that complete their
            useful stack, before prospective assignment validation.
        save: Save Principle evidence by row and focus identity.
        side_bad_save_override: Boolean [N] Save exceptions for bad side
            touches.
        good_touch_follow: Boolean [N] Good Touch Follow, further conditioned by
            prospective promise validation when that projection is applied.
        unexcused_good_touch_violation: Boolean [N] Good Touch failures that
            still block acceptance after protection and promise validation.
        capacity_ok: Boolean [N] indicating that proposed Routes and Good Touch
            facts fit the remaining bounded storage.
    """

    direct_play_lanes: jax.Array
    supported_focus_lanes: jax.Array
    connection_plan: connection_semantics.ConnectionPlan
    connection_lanes: jax.Array
    connection_bad_touch_mask: jax.Array
    good_touch: good_touch_semantics.GoodTouchProjection
    completion_focus_mask: jax.Array
    save: save_semantics.SaveProjection
    side_bad_save_override: jax.Array
    good_touch_follow: jax.Array
    unexcused_good_touch_violation: jax.Array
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
    playable = identity_masks.playable_membership(view.public_fireworks)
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
    # The active-clue branch also owns the established-play proof for Two Saves.
    giver_view = clue_knowledge.recipient_with_giver_knowledge(
        recipient_pre.view, view, pre.actor
    )
    delayed_play_lanes = play_semantics.established_two_play_lanes(
        view, pre, context, giver_view
    )
    # The giver can see duplicate recipient cards that recipient grounding hides.
    save = save_semantics.save_principle_lanes(
        recipient_pre.view, recipient_pre, direct | connections, good_touch,
        delayed_play_lanes, save_semantics.unique_visible_focus_lanes(view, pre),
        save_semantics.two_save_duplicate_lanes(giver_view, pre),
    )
    # A higher Save keeps the original response window alive alongside its Play.
    surviving = mask_reductions.union(
        jnp.where(
            direct | connections | save.five_save | save.two_save | save.critical_save,
            hsm_types.IDENTITY_BITS, jnp.uint32(0),
        ), axis=-1,
    )
    plan = connection_semantics.resolve_self_supply_fallbacks(
        plan, pre.focus_card_id, surviving
    )
    connections = connection_semantics.expand_connection_lanes(plan)
    # Only a complete clue explanation can release the lower focus to play now.
    direct &= ~connections
    return direct, supported, plan, connections, connection_bad_touch, save


def _active_clue_meanings(
    view, pre, topology, context, good_touch, recipient_pre,
):
    """Evaluate the selected clue while skipping batches with no active clue.

    Args:
        view: Safe current facts for the action rows.
        pre: Selected clue geometry and focus identities.
        topology: Static player order and action geometry.
        context: Shared usefulness and copy-availability facts.
        good_touch: Selected clue's independent touch evidence.
        recipient_pre: Complete recipient interpretation of this clue.

    Returns:
        The selected clue's meanings, or empty results for a card-only batch.
    """
    # Keep the existing inactive fast path without evaluating an alternative clue.
    calculate = functools.partial(
        _clue_meanings, view, pre, topology, context, good_touch, recipient_pre,
    )
    shapes = jax.eval_shape(calculate)
    active = jnp.any(
        pre.active & (pre.action_kind >= int(hsm_types.ActionKind.REVEAL_COLOR))
    )
    return jax.lax.cond(
        active, calculate,
        lambda: jax.tree.map(lambda value: jnp.zeros(value.shape, value.dtype), shapes),
    )


def save_principle_follow(analysis: ClueAnalysis) -> jax.Array:
    """Recognize protection supported by the giver's useful chop focus.

    Args:
        analysis: Current recipient meanings and independent giver evidence.

    Returns:
        One Boolean per row establishing Save Principle before response priority.
    """
    # A recipient's hypothetical play cannot protect a different, invalid focus.
    supported = analysis.save.valid & analysis.supported_focus_lanes
    return (
        jnp.any(supported & giver_recognized_lanes(analysis), axis=1)
        & ~analysis.good_touch.focus_bad
    )


def apply_save_exception(analysis: ClueAnalysis, promise_failed=False) -> ClueAnalysis:
    """Excuse only side Bad Touch using the independent protection fact.

    Args:
        analysis: Current clue meanings and unmodified Good Touch evidence.
        promise_failed: Rows whose independent useful promises cannot be assigned.

    Returns:
        The same meanings with protection and the remaining acceptance blockers.
    """
    # Use the same supported protection fact as the final action classifier.
    override = save_principle_follow(analysis) & jnp.any(
        analysis.good_touch.side_bad_by_card, axis=1
    )
    return analysis.replace(
        side_bad_save_override=override,
        unexcused_good_touch_violation=(
            analysis.good_touch.violation & ~override
        ) | promise_failed,
    )


def analyze_clue(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    topology: game_topology.Topology,
    context: good_touch_semantics.GoodTouchContext,
    recipient_pre: hsm_types.PreAction,
) -> ClueAnalysis:
    """Calculate the supported meanings and independent touch facts of a clue.

    Check Good Touch and calculate Play, connection, and Save meanings for
    the selected clue. Preserve incomplete proof flags for the later storage
    admission, without adding any records to state.

    Args:
        view: Safe projection with N flattened action/observer rows.
        pre: Selected-action facts aligned with view. Non-clue rows may be
            present; callers must retain the action's applicability mask.
        topology: Static player order and action geometry matching view.
        context: Good Touch and copy-availability context prepared from view.
        recipient_pre: Prepared complete recipient view of the selected clue.

    Returns:
        ClueAnalysis with N rows, including supported focus identities, Routes,
        protective meanings, and proof completeness. This is the unconditioned
        analysis; promise feasibility and the side exception are applied by
        clue_promises.condition_clue_analysis. Inputs remain unchanged.
    """
    # Combine connection, protection, and usefulness evidence for this clue.
    geometry = pre.clue_evidence.geometry
    good_touch = good_touch_semantics.project_good_touch(view, geometry, context)
    selected = _active_clue_meanings(
        view, pre, topology, context, good_touch, recipient_pre
    )
    direct, supported, plan, connections, connection_bad_touch, save = selected
    completion = clue_completion.completed_focus_masks(view, pre, plan, geometry, context)
    completed_touch = clue_completion.project_good_touch(view, pre, good_touch, completion)
    return ClueAnalysis(
        direct_play_lanes=direct,
        supported_focus_lanes=supported,
        connection_plan=plan,
        connection_lanes=connections,
        connection_bad_touch_mask=connection_bad_touch,
        good_touch=good_touch.replace(giver_accepted=completed_touch.follow),
        completion_focus_mask=completion,
        save=save,
        side_bad_save_override=jnp.zeros_like(pre.active),
        good_touch_follow=completed_touch.follow,
        unexcused_good_touch_violation=completed_touch.violation,
        capacity_ok=~context.capacity_overflow,
    )

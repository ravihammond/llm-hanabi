# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Prepare shared player views for checking several actions.

Repeat current game facts across candidate actions, find each clue's focus, and
select the recipient's saved card assignment. Use build_pre to make the action
rows, condition_action_clues to check their promises, and boundary_context to
prepare Good Touch facts that all actions can reuse.

Use B games, A actions, V observer variants, P players, and H hand slots to read
the array shapes. Start player views with [B, V] and flatten [B, A, V] into N =
B * A * V rows for rule inputs. Return new values without changing input arrays.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import authority
from rl.conventions.h_group import clue_analysis
from rl.conventions.h_group import clue_knowledge
from rl.conventions.h_group import clue_promises
from rl.conventions.h_group import clue_storage
from rl.conventions.h_group import clue_update
from rl.conventions.h_group import conditional_finesse
from rl.conventions.h_group import early_game_semantics
from rl.conventions.h_group import good_touch_semantics
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group import grouped_query_cache
from rl.conventions.h_group import grounding_batches
from rl.conventions.h_group import hand_geometry
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_masks
from rl.conventions.h_group import play_semantics
from rl.conventions.h_group import recipient_grounding
from rl.conventions.h_group import response_resolution
from rl.conventions.h_group import response_storage
from rl.conventions.h_group import route_state
from rl.conventions.h_group import rule_hierarchy


class ClueContext(NamedTuple):
    """Share compact resolved responses and Good Touch facts between clue queries.

    Attributes:
        responses: Existing conditions settled by passing the actor's opportunity.
        good_touch: Good Touch facts calculated with those resolved connections.
        clue_views: Repaired clue knowledge including settled conditional responses.
    """

    responses: conditional_finesse.ClueResponses
    good_touch: good_touch_semantics.GoodTouchContext
    clue_views: hsm_types.SafeProjection | None = None


class ClueEvaluation(NamedTuple):
    """Keep completed clue evidence and its immutable insertion description.

    Attributes:
        pre: Original action facts and the observer cohorts actually proved.
        analysis: Complete conditioned meanings, with admission when requested.
        projection: Exact recipient promises on the same original coordinates.
        minimum_value: Actor agreement on the clue's independent minimum value.
        insertion: Validated meanings shared by admission and real advancement.
    """

    pre: hsm_types.PreAction
    analysis: clue_analysis.ClueAnalysis
    projection: hsm_types.CluePromiseProjection
    minimum_value: jax.Array
    insertion: clue_update.ClueInsertion


def apply_clue_responses(views, responses):
    """Apply settled connections without changing current response readiness.

    Args:
        views: Original boundary views with their shared assignment bank.
        responses: Compact response identities and remaining conditional masks.

    Returns:
        Clue-only views with consistent Finesse and gotten meanings. Canonical
        condition records stay untouched; the clue context carries their masks.
    """
    # A resolved connection protects its original card through slot movement.
    finesse = int(hsm_types.CardNoteKind.FINESSE)
    notes = views.card_notes.replace(lanes=tuple(
        mask | responses.finesse_masks if lane == finesse else mask
        for lane, mask in enumerate(views.card_notes.lanes)
    ))
    gotten = route_state._mark_gotten(
        views.gotten, views.hand_card_ids, responses.finesse_masks != 0
    )
    return views.replace(card_notes=notes, gotten=gotten)


def action_views(views, context, action_kind, action_width):
    """Restore shared boundary references with clue-only response consequences.

    Args:
        views: Original unflattened boundary views.
        context: Compact shared clue context.
        action_kind: Action kinds in flattened game/action/variant order.
        action_width: Number of requested action columns.

    Returns:
        Flattened views preserving original play and discard knowledge.
    """
    # Every clue field comes from the same repaired bank and matching witnesses.
    base = _flatten_views(views, action_width)
    planned = _clue_boundary_views(views, context)
    clues = _flatten_views(planned, action_width)
    is_clue = action_kind >= int(hsm_types.ActionKind.REVEAL_COLOR)

    def select(original, planned):
        """Select clue facts while preserving each non-clue row's original facts.

        Args:
            original: Original field in flattened action order.
            planned: Field after resolving the actor's response opportunity.

        Returns:
            One field aligned with the requested actions.
        """
        # Extend only the row selector across this field's trailing coordinates.
        selector = is_clue.reshape(is_clue.shape + (1,) * (original.ndim - 1))
        return jnp.where(selector, planned, original)

    # Mixed batches retain the original boundary for every non-clue action.
    return jax.tree.map(select, base, clues)


def _clue_boundary_views(views, context):
    """Reuse the already settled clue boundary for every clue consumer.

    Args:
        views: Original boundary, used by callers without prepared clue views.
        context: Shared responses and optional already-settled clue projection.

    Returns:
        Clue-only projection with conditional responses applied exactly once.
    """
    # Production context prepares this once; standalone callers share its fallback.
    if context.clue_views is not None:
        return context.clue_views
    return apply_clue_responses(views, context.responses)


def build_clue_pre(views, context, actions, legal_mask, actor_only, check_capacity=True):
    """Prepare clue focus while keeping non-clue rows on the original boundary.

    Args:
        views: Original boundary with its shared assignment bank.
        context: Resolved response and Good Touch facts for that boundary.
        actions: Decoded action facts with game and action axes.
        legal_mask: Authority legality and request enablement.
        actor_only: Whether only acting-observer interpretations are requested.
        check_capacity: Whether admission needs every observer's storage facts.

    Returns:
        Action facts whose focus and views share the same clue consequences.
    """
    # Focus must see protected connections before choosing a newly touched card.
    clue_views = _clue_boundary_views(views, context)
    pre = build_pre(clue_views, actions, legal_mask)
    pre = pre.replace(view=action_views(
        views, context, pre.action_kind, legal_mask.shape[1]
    ))
    # Passing a response can remove clue variants without disabling ordinary plays.
    active = jnp.broadcast_to(legal_mask[..., None], legal_mask.shape + (
        views.variant_active.shape[1],
    )).reshape(-1) & pre.view.variant_active
    giver = pre.view.outer_observer == pre.view.subject_player
    tight = check_capacity & clue_storage.needs_full_views(views.grounding.program.state)
    tight = jnp.repeat(tight, legal_mask.shape[1] * views.variant_active.shape[1])
    pre = pre.replace(active=active & (~jnp.asarray(actor_only) | giver | tight))
    return clue_knowledge.prepare_clue_evidence(pre)


def _empty_last_axis(value: jax.Array) -> jax.Array:
    """Return the array with no entries on its final axis.

    Slice the last axis from zero to zero. Keep every earlier axis and the
    original data type so callers can remove unused data without changing the
    surrounding array layout.

    Args:
        value: Array with at least one axis.

    Returns:
        An array with value.shape[:-1] followed by a zero-length final axis.
    """
    # Drop unused payload while preserving the surrounding array layout.
    return value[..., :0]


def without_report_details(views: hsm_types.SafeProjection) -> hsm_types.SafeProjection:
    """Keep semantic notes without the comparisons used only for reporting.

    Args:
        views: Full boundary views or an already reduced semantic projection.

    Returns:
        Views retaining derived Trash notes and all action interpretation facts.
    """
    # Reports read the original boundary; action queries need only its conclusions.
    return views.replace(
        card_notes=views.card_notes.replace(
            redundancy_possible_masks=None, redundancy_useful_masks=None
        ),
        observation_masks=None,
    )


def _without_matching_buffers(
    views: hsm_types.SafeProjection,
) -> hsm_types.SafeProjection:
    """Remove saved assignments that action expansion does not need.

    Set the owner assignment table to None and empty the final axis of
    assignment and Route-index arrays. Keep feasibility flags and card notes so
    repeating views across actions does not also repeat the larger unused
    arrays.

    Args:
        views: Original SafeProjection with [B, V] leading axes.

    Returns:
        A new projection with the saved assignments for every owner set to None,
        matching domains and related stored assignment arrays sliced to empty
        final axes, and effective Route indices emptied. Feasibility and
        semantic notes remain. Keep the original views for action_grounding
        and report-only comparison details.
    """
    # Keep reusable facts while removing assignments that actions never read.
    views = without_report_details(views)
    grounding = views.grounding

    return views.replace(
        grounding=grounding.replace(
            owners=None,
            program=None,
            query_coordinates=None,
            subject_domains=_empty_last_axis(grounding.subject_domains),
            subject_valid=_empty_last_axis(grounding.subject_valid),
            subject_capacities=_empty_last_axis(grounding.subject_capacities),
            subject_matching=_empty_last_axis(grounding.subject_matching),
            subject_promised=_empty_last_axis(grounding.subject_promised),
            subject_promise_capacities=_empty_last_axis(
                grounding.subject_promise_capacities
            ),
            subject_promise_minimums=_empty_last_axis(
                grounding.subject_promise_minimums
            ),
            observer_domains=_empty_last_axis(grounding.observer_domains),
            observer_valid=_empty_last_axis(grounding.observer_valid),
            observer_capacities=_empty_last_axis(grounding.observer_capacities),
            observer_matching=_empty_last_axis(grounding.observer_matching),
            observer_promised=_empty_last_axis(grounding.observer_promised),
            observer_promise_capacities=_empty_last_axis(
                grounding.observer_promise_capacities
            ),
            observer_promise_minimums=_empty_last_axis(
                grounding.observer_promise_minimums
            ),
            recipient_domains=_empty_last_axis(grounding.recipient_domains),
            recipient_valid=_empty_last_axis(grounding.recipient_valid),
            recipient_capacities=_empty_last_axis(grounding.recipient_capacities),
            recipient_matching=_empty_last_axis(grounding.recipient_matching),
            recipient_promised=_empty_last_axis(grounding.recipient_promised),
            recipient_promise_capacities=_empty_last_axis(
                grounding.recipient_promise_capacities
            ),
            recipient_promise_minimums=_empty_last_axis(
                grounding.recipient_promise_minimums
            ),
            stable_promised=_empty_last_axis(grounding.stable_promised),
        ),
        effective_route_indices=_empty_last_axis(views.effective_route_indices),
    )


def _flatten_views(
    views: hsm_types.SafeProjection, action_width: int
) -> hsm_types.SafeProjection:
    """Repeat player views for each action and flatten their rows.

    Remove the assignment arrays that are not needed in action rows. Repeat each
    remaining array across the requested actions and combine its game, action,
    and variant axes into one row axis.

    Args:
        views: Original SafeProjection with leading axes [B, V].
        action_width: Number A of requested actions per game.

    Returns:
        A SafeProjection with leading dimension N=B*A*V in game/action/variant
        order. Unused saved assignment arrays and the saved owner assignments
        are removed first; remaining trailing axes are preserved.
    """
    # Trim unused buffers before repeating views across candidate actions.
    views = _without_matching_buffers(views)
    batch_size, variant_count = views.variant_active.shape

    def flatten(value: jax.Array) -> jax.Array:
        """Repeat one player-view array for each requested action.

        Insert the action axis between games and variants and repeat the
        existing values along it. Flatten those three axes while leaving all
        later axes in the same order.

        Args:
            value: Array shaped [B, V, ...], matching the enclosing original
                views.

        Returns:
            An array shaped [B*A*V, ...] in game/action/variant order.
        """
        # Broadcast the saved view without allocating new convention state.
        expanded = jnp.broadcast_to(
            value[:, None], (batch_size, action_width) + value.shape[1:]
        )
        return expanded.reshape(
            (batch_size * action_width * variant_count,) + value.shape[2:]
        )

    return jax.tree.map(flatten, views)


def _focus_identity_mask(
    views: hsm_types.SafeProjection,
    actions: authority.ActionFacts,
    focus_card: jax.Array,
) -> jax.Array:
    """Keep focus identities that match the literal clue.

    Read each focus card's possible identities from the subject's view. Build
    the color or rank mask for the requested action and intersect it with those
    identities.

    Args:
        views: Original views with subject identity masks shaped [B, V,
            MAX_CARDS].
        actions: Public action facts with leading axes [B, A].
        focus_card: Stable focus IDs shaped [B, A, V]; negative IDs are clipped
            for gathering and must be masked by the caller.

    Returns:
        uint32 masks shaped [B, A, V], intersecting each gathered focus domain
        with the action's color or rank clue. No focus-validity mask is applied.
    """
    # Restrict the focus to identities consistent with the literal clue.
    batch_size, action_width = actions.actor.shape
    variants = views.variant_active.shape[1]
    identity = jnp.broadcast_to(
        views.subject_identity_masks[:, None],
        (batch_size, action_width, variants, hsm_types.MAX_CARDS),
    )
    focus_mask = jnp.take_along_axis(
        identity,
        jnp.clip(focus_card, 0, hsm_types.MAX_CARDS - 1)[..., None],
        axis=3, mode="clip",
    )[..., 0]
    clue_mask = identity_masks.pack_membership(
        identity_masks.clue_membership(actions.clue_is_color, actions.clue_value)
    )
    focus_mask &= clue_mask[:, :, None]
    return focus_mask


def _action_variant_arrays(
    views: hsm_types.SafeProjection, actions: authority.ActionFacts
) -> tuple[jax.Array, ...]:
    """Find each clue's focus in every observer variant.

    Read the recipient's touched cards, existing clue protection, and chop slot.
    Apply the focus rule separately for each variant, then restrict the chosen
    card's possible identities to the clue's color or rank.

    Args:
        views: Original [B, V] views with clue protection, chops, and actor
            support.
        actions: Public action facts with leading axes [B, A] and target hands.

    Returns:
        A tuple (focus_card, focus_mask, focus_slot), each shaped [B, A, V].
        Focus selection uses touched occupied slots, variant-specific effective
        clues, and positional chop. Missing focuses have card and slot -1 and
        identity mask zero; valid masks are conditioned on the literal clue.
    """
    # Apply the focus rule using each interpretation's retained card meanings.
    batch_size, action_width = actions.actor.shape
    variants = views.variant_active.shape[1]
    target_cards = jnp.broadcast_to(
        actions.target_card_ids[:, :, None, :],
        (
            batch_size,
            action_width,
            variants,
            actions.target_card_ids.shape[-1],
        ),
    )
    safe_cards = jnp.clip(target_cards, 0, hsm_types.MAX_CARDS - 1)
    gotten = jnp.broadcast_to(
        views.gotten[:, None],
        (batch_size, action_width, variants, hsm_types.MAX_CARDS),
    )
    hand_gotten = jnp.take_along_axis(gotten, safe_cards, axis=3, mode="clip")
    touched = jnp.broadcast_to(actions.touched_slots[:, :, None, :], target_cards.shape)
    valid = target_cards >= 0
    batch = jnp.arange(batch_size)[:, None, None]
    variant = jnp.arange(variants)[None, None, :]
    target = jnp.clip(actions.target_player, 0, views.chop_slots.shape[-1] - 1)
    chop = views.chop_slots[batch, variant, target[..., None]]
    focus_slot = hand_geometry.select_focus_slots(touched & valid, hand_gotten, chop)
    focus_card = jnp.take_along_axis(
        target_cards,
        jnp.clip(focus_slot, 0, target_cards.shape[-1] - 1)[..., None],
        axis=3, mode="clip",
    )[..., 0]
    focus_card = jnp.where(focus_slot >= 0, focus_card, -1).astype(jnp.int8)
    focus_mask = _focus_identity_mask(views, actions, focus_card)
    return focus_card, jnp.where(focus_card >= 0, focus_mask, 0), focus_slot


def build_pre(
    views: hsm_types.SafeProjection,
    actions: authority.ActionFacts,
    legal_mask: jax.Array,
) -> hsm_types.PreAction:
    """Build the facts needed to check every action and variant.

    Repeat the safe views and public action facts, find each variant's clue
    focus, and combine action legality with variant feasibility. Put those
    values in a PreAction with one row for each game, action, and variant.

    Args:
        views: Original SafeProjection with leading axes [B, V].
        actions: Public ActionFacts with leading axes [B, A], aligned with
            views.
        legal_mask: Boolean legality supplied by the game engine shaped [B, A].

    Returns:
        PreAction with leading dimension N=B*A*V in game/action/variant order.
        active combines legality with observer-and-subject feasibility. Public
        facts repeat across variants, while focus selection uses each variant's
        clues and chop. Saved assignment arrays are removed from the embedded
        view; retain original views for card assignment reuse.
    """
    # Align public action facts with the same safe observer interpretations.
    batch_size, action_width = legal_mask.shape
    variants = views.variant_active.shape[1]
    flat_view = _flatten_views(views, action_width)
    focus_card, focus_mask, _ = _action_variant_arrays(views, actions)

    def expand(value: jax.Array) -> jax.Array:
        """Repeat one public action fact across all observer variants.

        Insert a variant axis after the game and action axes and repeat the
        action's value. Flatten those axes in game, action, then variant order,
        keeping any remaining card or hand axes.

        Args:
            value: Action-fact array shaped [B, A, ...].

        Returns:
            An array shaped [B*A*V, ...] in game/action/variant order.
        """
        # Broadcast saved facts in the same game/action/variant order.
        shaped = jnp.broadcast_to(
            value[:, :, None], value.shape[:2] + (variants,) + value.shape[2:]
        )
        return shaped.reshape((batch_size * action_width * variants,) + value.shape[2:])

    touched = jnp.broadcast_to(
        actions.touched_card_mask[:, :, None, :],
        (batch_size, action_width, variants, hsm_types.MAX_CARDS),
    ).reshape(-1, hsm_types.MAX_CARDS)
    return hsm_types.PreAction(
        flat_view,
        (legal_mask[:, :, None] & views.variant_active[:, None, :]).reshape(-1),
        expand(actions.actor),
        expand(actions.action_kind),
        expand(actions.card_id),
        expand(actions.target_player),
        expand(actions.clue_value),
        expand(actions.clue_is_color),
        touched,
        focus_card.reshape(-1),
        focus_mask.reshape(-1),
    )


def _boundary_pre(
    view: hsm_types.SafeProjection, actor: jax.Array
) -> hsm_types.PreAction:
    """Put shared game facts into a PreAction without an action.

    Keep the supplied player views, actors, and active flags. Fill unused
    action, card, recipient, and focus fields with -1 or empty masks so shared
    Good Touch calculations can use the usual PreAction structure.

    Args:
        view: SafeProjection already flattened to B*V boundary rows.
        actor: Acting subject seats shaped [B*V].

    Returns:
        PreAction with B*V rows for shared across actions semantic reduction.
        Activity comes from view; action, card, target, clue, and focus indices
        are -1, with false touches and zero focus masks.
    """
    # Supply only boundary facts for the shared Good Touch calculation.
    batch_size = view.variant_active.shape[0]
    return hsm_types.PreAction(
        view,
        view.variant_active,
        actor,
        jnp.full((batch_size,), -1, dtype=jnp.int8),
        jnp.full((batch_size,), -1, dtype=jnp.int8),
        jnp.full((batch_size,), -1, dtype=jnp.int8),
        jnp.full((batch_size,), -1, dtype=jnp.int8),
        jnp.zeros((batch_size,), dtype=jnp.bool_),
        jnp.zeros((batch_size, hsm_types.MAX_CARDS), dtype=jnp.bool_),
        jnp.full((batch_size,), -1, dtype=jnp.int8),
        jnp.zeros((batch_size,), dtype=jnp.uint32),
    )


def flatten_boundary_views(
    views: hsm_types.SafeProjection,
) -> hsm_types.SafeProjection:
    """Combine the game and variant axes of player views.

    Remove the table of assignments for all modeled owners. Reshape each
    remaining array from separate game and variant axes into one row axis,
    keeping its later axes and the selected assignments.

    Args:
        views: Original SafeProjection with leading axes [B, V].

    Returns:
        A projection with leading dimension B*V in game/variant order,
        preserving stored assignment arrays and trailing axes but dropping the
        saved assignments for every owner. The input projection is unchanged.
    """
    # Keep selected assignments while removing the unneeded full owner table.
    batch_size, variants = views.variant_active.shape
    program = views.grounding.program
    views = views.replace(grounding=views.grounding.replace(owners=None, program=None))
    flattened = jax.tree.map(
        lambda value: value.reshape((batch_size * variants,) + value.shape[2:]),
        views,
    )
    return flattened.replace(grounding=flattened.grounding.replace(program=program))


def condition_action_clues(
    views,
    pre,
    analysis,
    action_shape,
    *,
    grounding,
    literal_recipient,
    literal_recipient_masks,
    literal_overflow,
    semantic_group_limit=clue_promises.MAX_SEMANTIC_GROUPS,
    original_giver_trust=None,
    establish_giver_trust=True,
):
    """Condition meanings with newly established or preserved giver trust.

    Args:
        views: Original boundary projections retaining every owner witness.
        pre: Flattened action facts and active observer rows.
        analysis: Raw clue meanings before promise conditioning.
        action_shape: Static game and action dimensions.
        grounding: Saved assignments selected for this action.
        literal_recipient: Exact literal recipient witness.
        literal_recipient_masks: Complete literal recipient hand support.
        literal_overflow: Incomplete literal or required-identity proofs.
        semantic_group_limit: Static group width; actor queries may use one.
        original_giver_trust: Optional original trust for restricted queries.
        establish_giver_trust: Whether this request establishes the decision.

    Returns:
        Conditioned clue analysis and the exact prospective promise projection.
    """
    # Establish agreement before restrictions can influence recipient meanings.
    shape = action_shape + (views.variant_active.shape[1],)
    giver = pre.active & (pre.view.outer_observer == pre.view.subject_player)
    giver = giver.reshape(shape)
    accepted = analysis.good_touch.giver_accepted.reshape(shape)
    trusted = jnp.all(~giver | accepted, axis=2) & jnp.any(giver, axis=2)
    trusted = jnp.broadcast_to(trusted[..., None], shape).reshape(-1)
    if original_giver_trust is not None:
        trusted = jnp.where(establish_giver_trust, trusted, original_giver_trust)
    projection = clue_promises.project_clue_promises(
        pre,
        analysis,
        grounding,
        trusted,
        literal_recipient=literal_recipient,
        literal_recipient_masks=literal_recipient_masks,
        literal_overflow=literal_overflow,
        semantic_group_limit=semantic_group_limit,
    )
    return clue_promises.condition_clue_analysis(analysis, projection, pre), projection


def action_grounding(
    views: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    action_shape: tuple[int, int],
) -> hsm_types.GroundingContext:
    """Select saved recipient assignments for the requested actions.

    Repeat the subject and observer assignments across actions. Read each
    action's recipient from the saved owner table, using the actor for
    non-clues, and return those selected assignments in flattened action-row
    order.

    Args:
        views: Original [B, V] views retaining owners with leading axes [B, V,
            P].
        pre: Flattened [N] action inputs identifying recipient and actor seats.
        action_shape: Tuple (B, A) matching pre and views.

    Returns:
        GroundingContext with N=B*A*V rows in game/action/variant order. Subject
        and observer card assignments repeat across actions; recipient fields
        come from each action's target owner, falling back to the actor for
        non-clues. The returned saved owner assignments is None.

    Raises:
        ValueError: The saved assignments for every owner has already been
            discarded.
    """
    # Reuse the saved owner assignments instead of solving each action again.
    variants = views.variant_active.shape[1]
    rows = action_shape[0] * action_shape[1] * variants

    def expand(value: jax.Array) -> jax.Array:
        """Repeat one saved assignment array across requested actions.

        Insert an action axis between the array's game and variant axes and
        repeat its values. Flatten those axes into the captured row count
        without solving a new card assignment.

        Args:
            value: Original card assignment array shaped [B, V, ...].

        Returns:
            An array shaped [N, ...] in game/action/variant order, using the
            enclosing action_shape and variant count.
        """
        # Broadcast saved facts in the same game/action/variant order.
        expanded = jnp.broadcast_to(value[:, None], action_shape + value.shape[1:])
        return expanded.reshape((rows,) + value.shape[2:])

    grounding = jax.tree.map(expand, views.grounding.replace(owners=None, program=None))
    owners = views.grounding.owners
    if owners is None:
        raise ValueError("Action grounding requires the native owner witness bank")
    target = jnp.where(pre.target_player >= 0, pre.target_player, pre.actor)
    target = target.reshape(action_shape + (variants,))
    batch = jnp.arange(action_shape[0])[:, None, None]
    variant = jnp.arange(variants)[None, None, :]
    selected = {
        (name if name == "stable_promised" else f"recipient_{name}"): value[
            batch, variant, target
        ].reshape((rows,) + value.shape[3:])
        for name, value in zip(owners._fields, owners)
    }
    return grounding.replace(**selected, program=views.grounding.program)


def _split_boundary_conditions(views):
    """Keep native shared Route masks out of the next projection's workspace.

    Args:
        views: Complete native projection produced by the boundary projector.

    Returns:
        Private views without conditions and a lossless local condition payload.
    """
    # Native conditional records retain one arbitrary stage mask per Route;
    # owner support changes only presence, never that mask's identity set.
    conditions = views.conditional_finesses
    shared = jax.lax.reduce(
        conditions.identity_masks, jnp.zeros((), conditions.identity_masks.dtype),
        jax.lax.bitwise_or, dimensions=(1, 2),
    )[:, None, None, :]
    window, _, _, _ = conditional_finesse.retained_window(views.grounding.program.state)
    payload = response_storage.WindowResponses(
        response_storage.condition_codes(window, conditions), window, shared
    )
    return views.replace(conditional_finesses=None), payload


def _restore_boundary_conditions(views, payload):
    """Restore the complete public condition shape before exposing any views.

    Args:
        views: Private native projection with its condition field removed.
        payload: Original window positions, candidate cards, and shared Route masks.

    Returns:
        Complete SafeProjection with ordinary public conditional records.
    """
    # Decode the same original window, preserving every paired ID and sentinel.
    return views.replace(conditional_finesses=payload.conditional)


def _project_response_boundary_one_game(
    state, prepared, *, all_outer=True,
    variant_limit=hsm_types.MAX_OBSERVER_VARIANTS, query_cache=None,
    project_observer_finesses=False,
):
    """Project one game's original and prospective facts inside its outer map.

    Args:
        state: Original convention bank before any response is interpreted.
        prepared: Shared literal action preparation for this boundary.
        all_outer: Whether every observer is enabled for this caller.
        variant_limit: Number of stored observer rows to project.
        query_cache: Reusable complete owner queries at this literal boundary.
        project_observer_finesses: Whether the original report needs observations.

    Returns:
        Latest exact cache and (original views, prospective views, action facts).
    """
    # Preserve the real pre-response facts directly, without copying every
    # projection leaf through a two-phase loop and its empty initial buffers.
    query_cache = grouped_query_cache.compatible_cache(
        query_cache, project_observer_finesses
    )
    project = functools.partial(
        authority._project_prepared_actions_one_game_with_cache, prepared=prepared,
        all_outer=all_outer | clue_storage.needs_full_views(state)[:, None],
        variant_limit=variant_limit,
        project_observer_finesses=project_observer_finesses,
    )
    cache, (original, _) = project(state, query_cache=query_cache)
    required = play_semantics.response_priority(original, original.subject_player[:, 0])
    retained = response_resolution.passed_clue_state(state, original, required)
    changed = jnp.any(retained.route_variant_bits != state.route_variant_bits)
    changed |= jnp.any(retained.variant_outer != state.variant_outer)
    original, conditions = _split_boundary_conditions(original)

    def project_passed():
        """Project the passed-response state using the exact original cache.

        Returns:
            Updated cache, stripped prospective views, and their condition payload.
        """
        # This terminal projection does not pass another response opportunity.
        updated, (views, _) = project(retained, query_cache=cache)
        return updated, *_split_boundary_conditions(views)

    cache, planned, planned_conditions = grounding_batches.run_if_needed(
        changed, project_passed, (cache, original, conditions),
    )
    # Both branches retain compact conditions until the planned facts finish.
    # Neither public mask expansion can occupy the second repair workspace.
    active, conditions, planned_conditions = grouped_grounding.optimization_barrier(
        (planned.variant_active, conditions, planned_conditions)
    )
    planned = planned.replace(variant_active=active)
    planned = _restore_boundary_conditions(planned, planned_conditions)
    original = _restore_boundary_conditions(original, conditions)
    return cache, (original, planned, prepared.actions)


def boundary_context(
    views: hsm_types.SafeProjection,
    active: jax.Array | None = None,
    *, clue_views=None, original_play_permissions=None, establish_permissions=True,
) -> ClueContext:
    """Calculate resolved responses and Good Touch facts shared by all clues.

    Flatten the current game and variant axes and wrap them in a PreAction with
    no selected action. Use that input to calculate the Good Touch context once
    for the current player views.

    Args:
        views: Original boundary projection with leading game/variant axes [B,
            V] and its retained subject and observer card assignments.
        active: Optional enabled context rows [B, V]. This overrides query
            activity without changing which observer alternatives remain live.
        clue_views: Exact prospective projection after passing a response, or
            None when the caller uses the original boundary for both purposes.
        original_play_permissions: Optional original supplier permissions aligned
            to these exact interpretation rows, reused during refinement.
        establish_permissions: Whether this is the original permission decision.

    Returns:
        Compact response masks on original boundary axes, and GoodTouchContext
        with B*V rows. The original boundary and assignment bank remain intact.
    """
    # Resolve passable conditions before either focus or Good Touch reads gotten.
    required = play_semantics.response_priority(views, views.subject_player[:, 0])
    planned = views if clue_views is None else clue_views
    responses = conditional_finesse.resolved_clue_responses(
        planned, required.required_finesse_card_ids
    )
    planned = apply_clue_responses(planned, responses)
    boundary = flatten_boundary_views(planned)
    pre = _boundary_pre(boundary, views.subject_player.reshape(-1))
    # Refined selected queries can be disabled without deleting observer alternatives.
    if active is not None:
        pre = pre.replace(active=active.reshape(-1) & pre.active)
    good_touch = good_touch_semantics.good_touch_context(
        boundary, pre, variant_count=views.variant_active.shape[1]
    )
    # A refined query inherits original permission instead of proving it again.
    calculate = functools.partial(
        play_semantics.established_play_permissions, boundary, views.variant_active.shape[1]
    )
    if original_play_permissions is None:
        permissions = calculate()
    else:
        permissions = jax.lax.cond(
            establish_permissions, calculate,
            lambda: original_play_permissions.reshape(-1),
        )
    good_touch = good_touch.replace(established_play_cards=permissions)
    # Carry hand-sized pending masks instead of copying the full condition bank.
    pending = responses.unresolved_masks.reshape(boundary.hand_card_ids.shape)
    good_touch = good_touch.replace(unresolved_response_masks=pending)
    # Every candidate clue shares these giver guarantees at this exact boundary.
    good_touch = good_touch.replace(actor_play_proof_masks=(
        play_semantics.agreed_actor_play_masks(boundary, pre, good_touch)
    ))
    return ClueContext(
        responses, good_touch, without_report_details(planned),
    )


def expand_action_context(
    context: good_touch_semantics.GoodTouchContext,
    variant_shape: tuple[int, int],
    action_width: int,
) -> good_touch_semantics.GoodTouchContext:
    """Repeat shared Good Touch facts for every requested action.

    Restore separate game and variant axes on each context array. Insert and
    repeat the action axis, then flatten all three axes in the order used by
    action classification.

    Args:
        context: GoodTouchContext whose array leaves have leading dimension B*V.
        variant_shape: Tuple (B, V) describing the original boundary axes.
        action_width: Number A of requested actions per game.

    Returns:
        GoodTouchContext with N=B*A*V rows in game/action/variant order and the
        same trailing axes. Existing context values are broadcast without
        rerunning semantic analysis.
    """
    # Reuse the boundary context by broadcasting it across the action axis.
    batch_size, variants = variant_shape

    def expand(value: jax.Array) -> jax.Array:
        """Repeat one Good Touch context array for the action query.

        Use the captured game and variant sizes to restore the array's original
        shape. Repeat it for each requested action and return the flattened
        game, action, and variant rows.

        Args:
            value: Context array shaped [B*V, ...], aligned with variant_shape.

        Returns:
            An array shaped [B*A*V, ...] in game/action/variant order.
        """
        # Broadcast saved facts in the same game/action/variant order.
        native = value.reshape(variant_shape + value.shape[1:])
        expanded = jnp.broadcast_to(
            native[:, None], (batch_size, action_width) + native.shape[1:]
        )
        return expanded.reshape(
            (batch_size * action_width * variants,) + value.shape[1:]
        )

    return jax.tree.map(expand, context)


@functools.partial(
    jax.jit, static_argnames=("action_shape", "topology", "semantic_group_limit"),
)
def _prove_clue_rows(
    views, pre, action_shape, topology, context, *, semantic_group_limit,
    original_giver_trust=None, establish_giver_trust=True, include_context_overflow=False,
):
    """Prove enabled observer cohorts against one unchanged action boundary.

    Args:
        views: Original complete player views with saved owner witnesses.
        pre: Action facts enabling whole cohorts of the observers being proved.
        action_shape: Original game and action dimensions.
        topology: Static physical game geometry.
        context: Original response and Good Touch facts shared by all stages.
        semantic_group_limit: Static number of possible recipient meaning groups.
        original_giver_trust: Completed giver agreement, when already established.
        establish_giver_trust: Whether these rows establish the original decision.
        include_context_overflow: Whether context proof failures belong to this query.

    Returns:
        Conditioned meanings, prospective promises and immutable insertion facts.
    """
    # Giver agreement is the only evidence transferred between observer cohorts.
    # Every cohort otherwise keeps its original hidden hands and relationships.
    clue_views = _clue_boundary_views(views, context)
    context = expand_action_context(context.good_touch, views.variant_active.shape, action_shape[1])
    grounding = action_grounding(clue_views, pre, action_shape)
    recipient, masks, overflow = recipient_grounding.prepare_literal_recipient(pre, grounding)
    analysis = clue_analysis.analyze_clue(
        pre.view, pre, topology, context,
        recipient_grounding.interpretation_pre(pre, recipient, masks),
    )
    analysis, projection = condition_action_clues(
        clue_views, pre, analysis, action_shape, grounding=grounding,
        literal_recipient=recipient, literal_recipient_masks=masks,
        literal_overflow=overflow | (include_context_overflow & context.capacity_overflow),
        semantic_group_limit=semantic_group_limit,
        original_giver_trust=original_giver_trust,
        establish_giver_trust=establish_giver_trust,
    )
    return analysis, projection, clue_update.prepare_insertion(pre, analysis, projection)


@functools.partial(jax.jit, static_argnames=("topology", "semantic_group_limit"))
def complete_action_admission(
    views, actions, legal_mask, topology, context, actor_only, proof, *,
    semantic_group_limit, include_context_overflow=False,
):
    """Add missing observer proofs and exact admission to completed actor evidence.

    Args:
        views: The unchanged views used to establish the supplied proof.
        actions: The same decoded actions, before any transition or restriction.
        legal_mask: Enabled games and actions that still need final admission.
        topology: Static game geometry.
        context: The unchanged shared response and Good Touch facts.
        actor_only: Whether admission alone decides if other observers are needed.
        proof: Complete actor evidence and insertion facts without storage admission.
        semantic_group_limit: Static recipient group width, identical to the proof.
        include_context_overflow: Whether context failures belong to this query.

    Returns:
        Complete action evidence with missing cohorts added and storage checked.
        This turn-local reuse is valid only for the same boundary and action.
    """
    # Keep whole observer cohorts together: their alternatives must agree before
    # a proof can be reused. No completed actor reasoning is recalculated here.
    previous, analysis, projection, _, insertion = proof
    pre = build_clue_pre(views, context, actions, legal_mask, actor_only)
    missing = pre.active & ~previous.active
    requested = clue_knowledge.prepare_clue_evidence(pre.replace(active=missing))
    calculate = functools.partial(
        _prove_clue_rows, views, requested, legal_mask.shape, topology, context,
        semantic_group_limit=semantic_group_limit,
        original_giver_trust=projection.good_touch_trusted, establish_giver_trust=False,
        include_context_overflow=include_context_overflow,
    )
    existing = (analysis, projection, insertion)
    additional = grounding_batches.run_if_needed(jnp.any(missing), calculate, existing)

    def combine(completed, fresh):
        """Keep prior rows and add only the newly requested observer evidence.

        Args:
            completed: One complete field on original observer coordinates.
            fresh: The same field with the missing cohorts now established.

        Returns:
            Evidence on the unchanged original action and observer coordinates.
        """
        # The selector is a row mask, never a union of incompatible explanations.
        select = missing.reshape(missing.shape + (1,) * (fresh.ndim - 1))
        return jnp.where(select, fresh, completed)

    analysis, projection, insertion = jax.tree.map(combine, existing, additional)
    analysis = clue_storage.condition_capacity(
        _clue_boundary_views(views, context).grounding.program.state,
        pre, analysis, projection, insertion, legal_mask.shape,
    )
    shape = legal_mask.shape + (views.variant_active.shape[1],)
    value = rule_hierarchy.all_actor_variants(
        early_game_semantics.minimum_clue_value(pre, analysis, projection), pre, shape,
    )
    return ClueEvaluation(pre, analysis, projection, value, insertion)


@functools.partial(jax.jit, static_argnames=("topology", "semantic_group_limit"))
def prepare_action_clues(
    views,
    actions,
    legal_mask,
    topology,
    context,
    actor_only,
    *,
    semantic_group_limit,
    original_giver_trust=None,
    establish_giver_trust=True,
    include_context_overflow=False,
    check_capacity=True,
):
    """Prepare exact clue evidence for catalogue or scheduled action requests.

    Args:
        views: Current boundary views with their original owner witness bank.
        actions: Decoded public action facts with game and action axes.
        legal_mask: Authority legality and request enablement.
        topology: Static game geometry.
        context: Shared response and Good Touch facts for these exact views.
        actor_only: Static or dynamic request for acting-observer rows only.
        semantic_group_limit: Static retained group width for this caller.
        original_giver_trust: Optional original decision for restricted states.
        establish_giver_trust: Whether this request may establish new trust.
        include_context_overflow: Whether required-identity overflow belongs in
            the conditional projection instead of the original boundary views.
        check_capacity: Whether to finish storage admission for this candidate.

    Returns:
        Complete action evidence and immutable insertion facts. Each request
        uses its own recipient restrictions and witnesses.
    """
    # Keep unchanged boundary facts separate from the action's fresh proof.
    shape = legal_mask.shape + (views.variant_active.shape[1],)
    pre = build_clue_pre(views, context, actions, legal_mask, actor_only, check_capacity)
    analysis, projection, insertion = _prove_clue_rows(
        views, pre, legal_mask.shape, topology, context,
        semantic_group_limit=semantic_group_limit,
        original_giver_trust=original_giver_trust,
        establish_giver_trust=establish_giver_trust,
        include_context_overflow=include_context_overflow,
    )
    analysis = clue_storage.condition_capacity(
        _clue_boundary_views(views, context).grounding.program.state,
        pre, analysis, projection, insertion, legal_mask.shape,
        enabled=check_capacity)
    value = rule_hierarchy.all_actor_variants(
        early_game_semantics.minimum_clue_value(pre, analysis, projection), pre, shape
    )
    return ClueEvaluation(pre, analysis, projection, value, insertion)

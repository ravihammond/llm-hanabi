# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Evaluate selected and alternative clues with exact, bounded boundary reuse."""

from __future__ import annotations

import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import action_projection
from rl.conventions.h_group import authority as authority_lib
from rl.conventions.h_group import belief_projection
from rl.conventions.h_group import clue_promises
from rl.conventions.h_group import conditional_finesse
from rl.conventions.h_group import discard_semantics
from rl.conventions.h_group import early_game_semantics
from rl.conventions.h_group import good_touch_semantics
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import promise_frames
from rl.conventions.h_group import semantic_model
from rl.conventions.h_group import trash_semantics


class ClueEvidence(NamedTuple):
    """Keep fresh views, action facts, meanings, and prospective promises."""

    views: object
    pre: object
    analysis: object
    projection: object


class Evaluation(NamedTuple):
    """Keep exact evidence and the original decision's small rule inputs."""

    evidence: ClueEvidence
    minimum_value: object
    good_touch: object
    actions_available: object


class BoundaryCache(NamedTuple):
    """Retain original views and Good Touch context while scanning alternatives."""

    views: object
    context: object


@jax.jit
def prepare_boundary(state, prepared, legal, initial, actor_only):
    """Solve one exact query boundary and its Good Touch context.

    Args:
        state: Original or restricted convention state for this query.
        prepared: Shared literal and physical action boundary.
        legal: Enabled actions for each game.
        initial: Whether to establish context for the original decision.
        actor_only: Whether only giver rows participate in action analysis.

    Returns:
        Full views and the context computed for exactly these restrictions.
    """
    # This stable helper also supplies cache shapes without retracing its body.
    views, actions = authority_lib.project_prepared_actions(
        state, prepared, all_outer=True, prepared_promises=None
    )
    pre = action_projection.build_pre(views, actions, legal[:, None])
    pre = pre.replace(
        active=pre.active
        & (~actor_only | (pre.view.outer_observer == pre.view.subject_player))
    )
    grounding = action_projection.action_grounding(views, pre, legal[:, None].shape)
    context_pre = pre.replace(
        active=jnp.where(initial, views.variant_active.reshape(-1), pre.active)
    )
    context = good_touch_semantics.good_touch_context(
        pre.view.replace(grounding=grounding),
        context_pre,
        variant_count=views.variant_active.shape[1],
    )
    return BoundaryCache(views, context)


def compact_boundary(boundary):
    """Keep compact owner witnesses and hidden-card facts in cached views.

    Args:
        boundary: Original boundary views and their exact Good Touch context.

    Returns:
        Same record with reconstructible fields omitted and Boolean flags packed.
    """
    # All selected witnesses come from owners; the program belongs to the caller.
    views = boundary.views
    grounding = views.grounding
    owners = grounding.owners._replace(
        **{
            name: jnp.packbits(getattr(grounding.owners, name), axis=-1)
            for name in ("valid", "promised", "stable_promised")
        }
    )
    cleared = {
        field.name: None
        for field in dataclasses.fields(grounding)
        if field.name != "owners"
    }
    conditional = views.conditional_finesses.replace(identity_masks=None)
    # Owner witnesses and the Grounded note already retain these identity facts.
    return boundary._replace(
        views=views.replace(
            grounding=grounding.replace(**cleared, owners=owners),
            conditional_finesses=conditional,
            observer_identity_masks=None,
            subject_identity_masks=None,
            grounded_masks=None,
            gotten=jnp.packbits(views.gotten, axis=-1),
            literal_grounded_masks=views.literal_grounded_masks[:, :1],
            literal_trash_masks=views.literal_trash_masks[:, :1],
        )
    )


def restore_boundary(boundary, state, prepared):
    """Restore exact cached references using original state and owner selections.

    Args:
        boundary: Compact original-boundary cache.
        state: The unchanged original state; refined requests cannot use cache.
        prepared: Original physical/literal boundary, with current action facts.

    Returns:
        Complete original views and context without projecting or matching again.
    """
    # The three selected assignments are deterministic gathers of the same bank.
    views = boundary.views
    owners = views.grounding.owners._replace(
        **{
            name: jnp.unpackbits(
                getattr(views.grounding.owners, name), axis=-1, count=count
            ).astype(jnp.bool_)
            for name, count in (
                ("valid", views.grounding.owners.domains.shape[-1]),
                ("promised", views.grounding.owners.domains.shape[-1]),
                ("stable_promised", hsm_types.MAX_CARDS),
            )
        }
    )
    selections = (
        ("subject", prepared.subject),
        (
            "observer",
            jnp.clip(
                views.outer_observer.astype(jnp.int32), 0, owners.domains.shape[2] - 1
            ),
        ),
        ("recipient", prepared.recipient),
    )
    values = {
        f"{role}_{field}": promise_frames.gather_owner(getattr(owners, field), selected)
        for role, selected in selections
        for field in owners._fields[:-1]
    }
    program = hsm_types.GroundingProgram(
        state, prepared.physical, prepared.literal.unreachable
    )
    grounding = views.grounding.replace(
        **values,
        owners=owners,
        stable_promised=promise_frames.gather_owner(
            owners.stable_promised, prepared.recipient
        ),
        program=program,
        query_coordinates=jnp.stack(
            jnp.indices(views.outer_observer.shape, dtype=jnp.int32), axis=-1
        ),
    )
    return boundary._replace(
        views=_restore_card_facts(views, state, prepared, grounding)
    )


def _restore_card_facts(views, state, prepared, grounding):
    """Recover cached card facts from retained witnesses and shared literal facts.

    Args:
        views: Compact original views.
        state: Unchanged original state.
        prepared: Original physical boundary and the current subject.
        grounding: Restored owner witnesses and selected assignments.

    Returns:
        Complete views with exactly the original identity and response masks.
    """
    # Conditional responses carry only card pairs. Their identity requirement
    # is the retained obligation's requirement, even before it becomes playable.
    required = conditional_finesse.retained_window(state)[1]
    conditional = views.conditional_finesses
    conditional = conditional.replace(
        identity_masks=jnp.where(
            conditional.card_ids >= 0, required[:, None, None], jnp.uint32(0)
        )
    )
    # Rebuild observer visibility from the same witnesses as the original projection.
    observer_masks = belief_projection.stable_observer_masks(
        state, grounding.owners.domains, prepared.physical
    )
    subject_masks = belief_projection.stable_subject_masks(
        state, grounding.owners.domains, prepared.physical, prepared.subject
    )
    hand_shape = views.card_notes.masks.shape[:-1]
    return views.replace(
        grounding=grounding,
        conditional_finesses=conditional,
        grounded_masks=views.card_notes.masks[..., hsm_types.CardNoteKind.GROUNDED],
        gotten=jnp.unpackbits(views.gotten, axis=-1, count=hsm_types.MAX_CARDS).astype(
            jnp.bool_
        ),
        observer_identity_masks=jnp.where(
            views.variant_live[..., None], observer_masks, 0
        ),
        subject_identity_masks=jnp.where(
            views.variant_active[..., None], subject_masks, 0
        ),
        literal_grounded_masks=jnp.broadcast_to(
            views.literal_grounded_masks, hand_shape
        ),
        literal_trash_masks=jnp.broadcast_to(views.literal_trash_masks, hand_shape),
    )


@functools.partial(jax.jit, static_argnames=("topology",))
def evaluate_query(
    state,
    prepared,
    original_trust,
    legal,
    initial,
    actor_only,
    available,
    cached,
    use_cached,
    *,
    topology,
):
    """Evaluate one action or restriction through the shared clue calculation.

    Args:
        state: Exact state whose meanings are being tested.
        prepared: Original boundary with this request's action facts.
        original_trust: Original giver agreement retained during refinement.
        legal: Enabled actions for each game.
        initial: Whether to establish original trust and boundary overflow.
        actor_only: Whether this is an alternative-action availability query.
        available: Availability already established by the scheduler.
        cached: Compact original boundary; refined requests never reuse it.
        use_cached: Whether this request uses the unchanged original state.
        topology: Static geometry of the selected operation.

    Returns:
        Fresh action meanings and small inputs for completing ordinary rules.
    """
    # Reconstruct cached references cheaply; restrictions always project afresh.
    views, context = jax.lax.cond(
        use_cached,
        lambda: restore_boundary(cached, state, prepared),
        lambda: prepare_boundary(state, prepared, legal, initial, actor_only),
    )
    overflow = initial & context.capacity_overflow
    views = views.replace(
        capacity_overflow=(
            views.capacity_overflow | overflow.reshape(views.variant_active.shape)
        )
    )
    pre, analysis, projection, value = action_projection.prepare_action_clues(
        views,
        prepared.actions,
        legal[:, None],
        topology,
        context,
        actor_only,
        semantic_group_limit=clue_promises.MAX_SEMANTIC_GROUPS,
        original_giver_trust=original_trust,
        establish_giver_trust=initial,
        include_context_overflow=~initial,
    )
    return Evaluation(
        ClueEvidence(views, pre, analysis, projection), value, context, available
    )


def complete_ordinary(evaluation, action_ids, legal):
    """Complete ordinary rules without repeating any clue analysis.

    Args:
        evaluation: Evidence evaluated for these exact actions and restrictions.
        action_ids: Canonical action IDs shaped [B, 1].
        legal: Enabled requested actions shaped [B, 1].

    Returns:
        Original ClassificationWork before the Early Game discard gate.
    """
    # Catalogue and selected execution share the same rule completion helper.
    evidence = evaluation.evidence
    context = semantic_model._boundary_facts(evidence.views, evaluation.good_touch)
    return semantic_model._complete_action_classification(
        evidence.views,
        evidence.pre,
        evidence.analysis,
        evidence.projection,
        evaluation.minimum_value,
        action_ids,
        legal,
        context,
    )


def scan_needed(evaluation, action_ids, legal):
    """Check whether the selected non-trash chop needs an alternative search.

    Args:
        evaluation: Original selected evidence before any refinement.
        action_ids: Canonical selected IDs shaped [B, 1].
        legal: Original selected legality shaped [B, 1].

    Returns:
        Boolean flags for games requiring an Early Game availability search.
    """
    # Read the same discard trigger used by general action queries.
    views = evaluation.evidence.views
    known = trash_semantics.known_trash_for_subject(views)
    discard = discard_semantics.discard_facts(views, action_ids, legal, known)
    return semantic_model._needs_discard_alternatives(views, discard)


def complete_initial(evaluation, action_ids, legal):
    """Apply the original decision using the scheduler's completed availability.

    Args:
        evaluation: Original evidence with its completed alternative search.
        action_ids: Canonical selected IDs shaped [B, 1].
        legal: Original selected legality shaped [B, 1].

    Returns:
        Complete original classification, including the Early Game discard gate.
    """
    # Non-discard queries already contain all availability needed for their rules.
    work = complete_ordinary(evaluation, action_ids, legal)
    available = jnp.where(
        semantic_model._needs_discard_alternatives(work.views, work.discard),
        evaluation.actions_available,
        early_game_semantics.actions_available(work),
    )
    return semantic_model._apply_early_game_check(work, available)

# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Evaluate selected and alternative clues with exact, bounded boundary reuse."""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import action_projection
from rl.conventions.h_group import clue_evidence
from rl.conventions.h_group import clue_promises
from rl.conventions.h_group import discard_semantics
from rl.conventions.h_group import early_game_semantics
from rl.conventions.h_group import grounding_batches
from rl.conventions.h_group import batching
from rl.conventions.h_group import semantic_model
from rl.conventions.h_group import trash_semantics


class ClueEvidence(NamedTuple):
    """Keep fresh views, action facts, meanings, and prospective promises."""

    views: object
    pre: object
    analysis: object
    projection: object
    insertion: object


class Evaluation(NamedTuple):
    """Keep exact evidence and the original decision's small rule inputs."""

    evidence: ClueEvidence
    minimum_value: object
    clue_context: object
    actions_available: object
    query_cache: object


class BoundaryFacts(NamedTuple):
    """Share exact views and Good Touch context within one semantic query."""

    views: object
    context: object
    query_cache: object


def original_knowledge(evaluation, needed):
    """Extract compact clue evidence before hypothetical hand restrictions.

    Args:
        evaluation: Complete initial selected-action evidence and clue context.
        needed: Whether any selected clue needs hypothetical refinement.

    Returns:
        ParentKnowledge retaining giver uncertainty, focus facts, and supplier
        permissions for each original interpretation, or an empty unused record.
    """
    # Store only the premises refinement must not manufacture or erase.
    context = evaluation.clue_context
    evidence = evaluation.evidence
    shape = evidence.views.variant_active.shape
    calculate = functools.partial(
        clue_evidence.original_parent_knowledge, evidence.pre, context.good_touch, shape
    )
    return jax.lax.cond(
        needed, calculate,
        lambda: clue_evidence.empty_parent_knowledge(
            shape, evidence.views.hand_card_ids.shape[-2:]
        ),
    )


@jax.jit
def prepare_boundary(
    state, prepared, legal, initial, query_cache=None, *, original_play_permissions=None
):
    """Solve one exact query boundary and its Good Touch context.

    Args:
        state: Original or restricted convention state for this query.
        prepared: Shared literal and physical action boundary.
        legal: Enabled actions for each game.
        initial: Whether to establish context for the original decision.
        query_cache: Previous complete owner results at this physical boundary.
        original_play_permissions: Optional packed original supplier permissions,
            aligned to the exact parent rows of this restricted query.

    Returns:
        Full views and the context computed for exactly these restrictions.
    """
    # Original and refined requests use this same complete projection callsite.
    query_cache, (views, clue_views, _) = action_projection._project_response_boundary_one_game(
        state, prepared, query_cache=query_cache,
    )
    # Context needs the actor's boundary facts, independently of the selected target.
    context = action_projection.boundary_context(
        views, active=views.variant_active & (initial | legal[:, None]),
        clue_views=clue_views,
        original_play_permissions=original_play_permissions,
        establish_permissions=initial,
    )
    # Preserve original response evidence independently of the prospective clue.
    views = action_projection.without_report_details(views)
    return BoundaryFacts(views, context, query_cache)


class ActionQuery(NamedTuple):
    """Keep decoded facts, canonical IDs and enabled games for action columns."""

    facts: object
    ids: object
    legal: object


class ActionProgress(NamedTuple):
    """Visit alternatives before returning the original action's exact evidence."""

    cursor: object
    available: object
    done: object
    evidence: action_projection.ClueEvaluation


@functools.partial(jax.jit, static_argnames=("topology",))
def _evaluate_action(boundary, query, original_trust, initial, alternative, topology,
                     check_capacity=True):
    """Interpret one action against the unchanged projected boundary.

    Args:
        boundary: Complete views and context shared by this boundary's queries.
        query: Decoded action facts, canonical IDs and enabled games.
        original_trust: Giver agreement retained from the original decision.
        initial: Whether this boundary establishes the original action decision.
        alternative: Whether only actor interpretations decide availability.
        topology: Static game geometry.
        check_capacity: Whether this visit must prove complete storage admission.

    Returns:
        Action-local evidence without a second copy of its shared player views.
    """
    # Every alternative and original action reaches the same clue-analysis callsite.
    evidence = action_projection.prepare_action_clues(
        boundary.views, query.facts, query.legal, topology, boundary.context,
        alternative, semantic_group_limit=clue_promises.MAX_SEMANTIC_GROUPS,
        original_giver_trust=original_trust, establish_giver_trust=initial,
        include_context_overflow=~initial,
        check_capacity=check_capacity,
    )
    return evidence._replace(pre=evidence.pre.replace(view=None))


def _restore_evaluation(evidence, boundary, available):
    """Attach immutable boundary references to freshly calculated action evidence.

    Args:
        evidence: Action-local result with its player-view reference omitted.
        boundary: Complete views and context shared by this query.
        available: Alternative availability already established for each game.

    Returns:
        Complete evaluation for ordinary classification or selected-state updates.
    """
    # Reattach references instead of carrying owner witnesses through the action loop.
    pre = evidence.pre.replace(view=action_projection.action_views(
        boundary.views, boundary.context, evidence.pre.action_kind, 1
    ))
    return Evaluation(
        ClueEvidence(boundary.views, pre, evidence.analysis, evidence.projection, evidence.insertion),
        evidence.minimum_value, boundary.context, available, boundary.query_cache,
    )


def _admit_action(boundary, query, evidence, initial, topology):
    """Finish a promising alternative while keeping its completed actor proof.

    Args:
        boundary: Unchanged views and context shared with the actor proof.
        query: Same candidate with only still-promising games enabled.
        evidence: Complete actor evidence before storage admission.
        initial: Whether context overflow belongs to the original boundary.
        topology: Static game geometry.

    Returns:
        Complete action-local evidence after missing observers and admission.
    """
    # Reattach the same immutable view instead of recalculating its actor facts.
    pre = evidence.pre.replace(view=action_projection.action_views(
        boundary.views, boundary.context, evidence.pre.action_kind, 1,
    ))
    proof = evidence._replace(pre=pre)
    completed = action_projection.complete_action_admission(
        boundary.views, query.facts, query.legal, topology, boundary.context, True, proof,
        semantic_group_limit=clue_promises.MAX_SEMANTIC_GROUPS,
        include_context_overflow=~initial,
    )
    return completed._replace(pre=completed.pre.replace(view=None))


def _next_action(progress, original, candidates, enabled):
    """Choose the next useful alternative or the original action after scanning.

    Args:
        progress: Current candidate cursor and per-game availability.
        original: Selected action to evaluate after the availability search.
        candidates: Ordered play and clue alternatives with authority legality.
        enabled: Games whose original chop requires an availability search.

    Returns:
        Current action, its candidate position, and whether it is an alternative.
    """
    # Skip illegal columns and games already served by an earlier following action.
    outstanding = enabled & ~progress.available
    eligible = jnp.any(candidates.legal & outstanding[:, None], axis=0)
    positions = jnp.arange(eligible.size)
    cursor = jnp.min(jnp.where(
        eligible & (positions >= progress.cursor), positions, eligible.size
    ))
    alternative = cursor < eligible.size
    candidate = jax.tree.map(
        lambda value: jax.lax.dynamic_slice_in_dim(
            value, jnp.minimum(cursor, eligible.size - 1), 1, axis=1
        ), candidates,
    )
    query = jax.tree.map(
        lambda other, selected: jnp.where(alternative, other, selected),
        candidate, original,
    )
    legal = query.legal & jnp.where(alternative, outstanding[:, None], True)
    return query._replace(legal=legal), cursor, alternative


def _visit_action(progress, original, candidates, enabled, calculate, restore, admit):
    """Consume one alternative or finish with the original action's evidence.

    Args:
        progress: Current cursor, availability and last action-local result.
        original: Selected action awaiting its ordinary classification.
        candidates: Complete ordered alternative actions and legality.
        enabled: Games requiring an availability search.
        calculate: Shared action evaluator closing over the immutable boundary.
        restore: Reattach boundary facts for ordinary classification.
        admit: Add missing observers and storage checks to completed actor evidence.

    Returns:
        Updated search whose evidence is replaced by this action's result.
    """
    # The previous action's evidence is never read, so its buffers can be reused.
    query, cursor, alternative = _next_action(progress, original, candidates, enabled)
    evidence = calculate(query, alternative=alternative, check_capacity=~alternative)
    found = jax.lax.cond(
        alternative,
        lambda: early_game_semantics.actions_available(
            complete_ordinary(
                restore(evidence, available=progress.available), query.ids, query.legal
            )
        ),
        lambda: jnp.zeros_like(progress.available),
    )
    def finish():
        """Complete this candidate's proof without revisiting its search position.

        Returns:
            Admitted evidence and the games where this same action qualifies.
        """
        # Other observers may change admission, but cannot create new giver trust.
        candidate = query._replace(legal=query.legal & found[:, None])
        completed = admit(candidate, evidence)
        work = complete_ordinary(
            restore(completed, available=progress.available), candidate.ids, candidate.legal,
        )
        return completed, early_game_semantics.actions_available(work)

    evidence, found = grounding_batches.run_if_needed(
        alternative & jnp.any(found), finish, (evidence, jnp.zeros_like(found)),
    )
    return ActionProgress(cursor + 1, progress.available | found, ~alternative, evidence)


def _evaluate_actions(
    boundary, original, candidates, original_trust, initial, topology
):
    """Share one boundary while finding alternatives and interpreting the selection.

    Args:
        boundary: Complete projection used unchanged throughout this action loop.
        original: Selected action and its enabled games.
        candidates: Complete ordered legal alternatives.
        original_trust: Giver proof retained during later guard refinement.
        initial: Whether this query establishes the original selected decision.
        topology: Static game geometry.

    Returns:
        Exact original-action evaluation with completed alternative availability.
    """
    # Discard geometry alone decides whether alternatives must precede the selection.
    enabled = initial & scan_needed(boundary.views, original.ids, original.legal)
    calculate = functools.partial(
        _evaluate_action, boundary, original_trust=original_trust,
        initial=initial, topology=topology,
    )
    restore = functools.partial(
        _restore_evaluation, boundary=boundary,
    )
    admit = functools.partial(_admit_action, boundary, initial=initial, topology=topology)
    template = jax.eval_shape(calculate, original, alternative=jnp.bool_(False))
    empty = jax.tree.map(lambda value: jnp.zeros(value.shape, value.dtype), template)
    progress = ActionProgress(
        jnp.int32(0), jnp.zeros_like(enabled), jnp.bool_(False), empty,
    )
    progress = batching.local_loop_carry(progress, original.legal)
    completed = jax.lax.while_loop(
        lambda current: ~current.done,
        lambda current: _visit_action(
            current, original, candidates, enabled, calculate, restore, admit,
        ),
        progress,
    )
    return restore(completed.evidence, available=completed.available)


@functools.partial(jax.jit, static_argnames=("topology",))
def evaluate_query(
    state, prepared, original_trust, action_ids, legal, initial, candidates, *,
    topology, query_cache=None, original_parent_knowledge=None,
):
    """Project one semantic boundary and evaluate its selected action exactly once.

    Args:
        state: Exact original or refined state being evaluated.
        prepared: Literal and physical boundary with the original action facts.
        original_trust: Original giver agreement retained during refinement.
        action_ids: Original canonical IDs shaped [games, 1].
        legal: Enabled original actions shaped [games].
        initial: Whether to establish original trust and boundary overflow.
        candidates: Ordered alternative facts, IDs and legality for availability.
        topology: Static geometry of the selected operation.
        query_cache: Previous complete owner results at this physical boundary.
        original_parent_knowledge: Original giver, focus, and supplier facts for
            these exact parent interpretations.

    Returns:
        Fresh original-action meanings and completed alternative availability.
    """
    # The full boundary stays local to this request, including every alternative.
    permissions = (
        None if original_parent_knowledge is None
        else original_parent_knowledge.established_play_cards
    )
    boundary = prepare_boundary(
        state, prepared, legal, initial, query_cache,
        original_play_permissions=permissions,
    )
    if original_parent_knowledge is not None:
        # Preserve original visibility and knowledge while testing assignments.
        context = boundary.context
        boundary = boundary._replace(context=context._replace(
            good_touch=clue_evidence.preserve_parent_knowledge(
                boundary.views, context.good_touch, original_parent_knowledge, initial
            )
        ))
    overflow = initial & boundary.context.good_touch.capacity_overflow
    boundary = boundary._replace(views=boundary.views.replace(
        capacity_overflow=boundary.views.capacity_overflow
        | overflow.reshape(boundary.views.variant_active.shape)
    ))
    original = ActionQuery(prepared.actions, action_ids, legal[:, None])
    # Only the next boundary query reads cached solver results; action rules do not.
    evaluation = _evaluate_actions(
        boundary._replace(query_cache=None), original, candidates,
        original_trust, initial, topology,
    )
    return evaluation._replace(query_cache=boundary.query_cache)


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
    context = semantic_model._boundary_facts(evidence.views, evaluation.clue_context)
    return semantic_model._complete_action_classification(
        evidence.views,
        evidence.pre,
        evidence.analysis,
        evidence.projection,
        evaluation.minimum_value,
        evidence.insertion,
        action_ids,
        legal,
        context,
    )


def scan_needed(views, action_ids, legal):
    """Check whether the selected non-trash chop needs an alternative search.

    Args:
        views: Original projected boundary before any action interpretation.
        action_ids: Canonical selected IDs shaped [B, 1].
        legal: Original selected legality shaped [B, 1].

    Returns:
        Boolean flags for games requiring an Early Game availability search.
    """
    # Read the same discard trigger used by general action queries.
    known = trash_semantics.known_trash_for_subject(views)
    public = trash_semantics.known_trash_for_subject(views, public_only=True)
    discard = discard_semantics.discard_facts(views, action_ids, legal, known, public)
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

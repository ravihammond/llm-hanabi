# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Advance selected actions through one resumable clue-proof calculation.

Original classification, alternative inspection, and conditional refinement use
one evaluator callsite. Keep only bounded search progress between proofs, then
consume fresh meanings immediately through the shared state update.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import authority as authority_lib
from rl.conventions.h_group import batching
from rl.conventions.h_group import clue_partition_search
from rl.conventions.h_group import clue_partitions
from rl.conventions.h_group import early_game_semantics
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import selected_evaluation
from rl.conventions.h_group import selected_update
from rl.conventions.h_group import semantic_model

INITIAL, PHYSICAL, STREAMED, PACKED, FINAL, DONE = range(6)
PROBE, ALTERNATIVES, SELECTED = range(3)


class PlanningViews(NamedTuple):
    """Retain only original observer witnesses consumed by physical guard search."""

    grounding: object
    outer_observer: object
    variant_active: object


class PlanningProjection(NamedTuple):
    """Retain only original clue-group guards and validity needed by planning."""

    guards: object
    valid: object


class SelectedCarry(NamedTuple):
    """Keep bounded selected-planning state without rich evaluated evidence."""

    phase: object
    query_state: object
    inputs: object
    physical: object
    streamed: object
    packed: object
    changed: object
    memberships: object
    search: object
    request: object
    result: object
    response: object
    trust: object
    semantic: object
    lifecycle: object
    baseline_failed: object
    failed: object
    actor: object


def _planning_views(views):
    """Remove every boundary field not read by the existing physical planner.

    Args:
        views: Exact original full SafeProjection.

    Returns:
        Compact observer witnesses, original query bank, and row ownership.
    """
    # The physical helper reads observer fields and original query coordinates.
    grounding = views.grounding
    keep = {"program", "query_coordinates"}
    removed = {
        field.name: None
        for field in dataclasses.fields(grounding)
        if not field.name.startswith("observer_") and field.name not in keep
    }
    return PlanningViews(
        grounding.replace(**removed), views.outer_observer, views.variant_active
    )


def _search_inputs(inputs):
    """Present existing planning facts to the callback-free continuation.

    Args:
        inputs: Original partition inputs with compact views.

    Returns:
        Immutable search inputs containing no Python callback.
    """
    # The same witness and original row mapping serve both planning passes.
    return clue_partition_search.SearchInputs(
        inputs.state,
        inputs.views,
        inputs.predicates.identities,
        inputs.predicates.eligible,
    )


def _initialize_search(inputs, enabled):
    """Create an exact original-bank search and mark its request unprepared.

    Args:
        inputs: Original compact partition inputs.
        enabled: Original parent rows enabled for this planning pass.

    Returns:
        Search state and a shape-compatible request needing next_request.
    """
    # Forcing the first advance also installs the correct conditioned query state.
    source, current = clue_partition_search.initialize_search(
        inputs.state,
        inputs.views,
        inputs.predicates.identities,
        inputs.predicates.eligible,
        enabled,
        inputs.projection,
    )
    request = clue_partition_search._observe_visit(source, current)
    return current, request._replace(ready=jnp.bool_(False))


def _query_failed(evidence, result, accepted):
    """Apply the existing all-observer selected proof-overflow gate.

    Args:
        evidence: Fresh complete selected clue evidence.
        result: Original actor classification.
        accepted: Accepted non-reset action flags.

    Returns:
        Per-game inability to complete an accepted following clue proof.
    """
    # Retained interpretation proofs can fail outside the original giver rows.
    overflow = evidence.projection.capacity_overflow.reshape(
        evidence.views.variant_active.shape
    )
    return accepted & result.follows[:, 0] & jnp.any(overflow, axis=-1)


def _selected_work(evidence, result, response):
    """Present fresh meaning evidence to update helpers without unused rule data.

    Args:
        evidence: Fresh evidence for exactly the state being committed.
        result: Original classification, never re-decided during refinement.
        response: Original response-priority rows, retained without remapping.

    Returns:
        Ephemeral ClassificationWork containing only fields read by updates.
    """
    # Final update helpers never inspect rule arrays, discard facts, or value.
    batch, variants = evidence.views.variant_active.shape
    variant = semantic_model._VariantWork(
        evidence.pre, evidence.analysis, evidence.projection, None, None, None
    )
    return semantic_model.ClassificationWork(
        evidence.views,
        variant,
        (batch, 1, variants),
        result,
        None,
        None,
        None,
        response,
    )


def _planning_inputs(prepared, work, accepted):
    """Keep only original witnesses and predicates required by guard planning.

    Args:
        prepared: Literal clue state before guard allocation.
        work: Complete original classification and fresh evidence.
        accepted: Accepted public transition flags.

    Returns:
        Immutable partition inputs without rich meanings or rule arrays.
    """
    # The planner retains observer witnesses and original parent ownership only.
    predicates = clue_partitions._clue_predicates(
        work.views,
        work.variants.pre,
        work.variants.analysis,
        accepted & work.result.follows[:, 0],
    )
    views = _planning_views(work.views)
    selected = clue_partition_search.guard_refinement_parents(
        prepared, views, predicates.identities, predicates.eligible, predicates.enabled
    )
    projection = PlanningProjection(
        work.variants.clue_projection.guards, work.variants.clue_projection.valid
    )
    return clue_partitions._PartitionInputs(
        prepared, views, predicates, projection, selected
    )


@functools.partial(jax.jit, static_argnames=("topology",))
def _initialize_carry(
    evaluation, state, authority_before, action_ids, legal, transition, *, topology
):
    """Consume the initial decision into baseline results and compact planning.

    Args:
        evaluation: Shared evaluator result for the original selected boundary.
        state: Original convention state.
        authority_before: Matching engine boundary for availability checks.
        action_ids: Selected canonical IDs [B, 1].
        legal: Original selected legality [B, 1], including reset lanes.
        transition: Accepted public transition, excluding resets.
        topology: Static game topology.

    Returns:
        Complete same-shaped scheduler carry, ready for physical planning.
    """
    # Classification and giver trust are established once, before any restriction.
    work = selected_evaluation.complete_initial(evaluation, action_ids, legal)
    prepared = selected_update.prepare_selected_clue_state(
        state, work, transition.accepted
    )
    inputs = _planning_inputs(prepared, work, transition.accepted)
    selected = inputs.selected
    changed = jnp.any(selected, axis=-1)
    independent = clue_partitions._single_parent_outers(inputs)
    current, request = _initialize_search(inputs, selected & independent[:, None])
    physical = clue_partitions._ChildPlan(
        current.plan.guards, current.plan.valid, current.plan.overflow
    )
    lifecycle, selected_pre = selected_update.selected_lifecycle(
        state, work, transition
    )
    literal_failed = prepared.capacity_overflow & ~state.capacity_overflow
    baseline = batching.select_lanes(~literal_failed, prepared, state)
    actor = selected_pre.actor.astype(jnp.int32)
    baseline_failed = literal_failed | _query_failed(
        evaluation.evidence, work.result, transition.accepted
    )
    phase = jnp.where(jnp.any(changed), jnp.int32(PHYSICAL), jnp.int32(DONE))
    return SelectedCarry(
        phase,
        prepared,
        inputs,
        physical,
        physical,
        jnp.zeros_like(changed),
        changed,
        jnp.zeros_like(physical.valid, dtype=jnp.uint32),
        current,
        request,
        work.result,
        work.response,
        work.variants.clue_projection.good_touch_trusted,
        baseline,
        lifecycle,
        baseline_failed,
        baseline_failed,
        actor,
    )


def _finish_packed(carry, meaning, rollback_state):
    """Commit complete child plans and select whether a final proof is needed.

    Args:
        carry: Scheduler with complete physical and streamed plans.
        meaning: Packed-row validity and proof overflow.
        rollback_state: Original state used for atomic failed-game restoration.

    Returns:
        Scheduler ready for final evidence, or completed baseline/rollback state.
    """
    # Reuse the existing allocation, literal-only restoration, and rollback rules.
    refined, failed = clue_partitions._finish_packed_refinement(
        meaning,
        inputs=carry.inputs,
        physical=carry.physical,
        packed=carry.packed,
        memberships=carry.memberships,
        streamed=carry.streamed,
        rollback_state=rollback_state,
    )
    final = jnp.any(carry.changed & ~failed)
    return carry._replace(
        phase=jnp.where(final, jnp.int32(FINAL), jnp.int32(DONE)),
        query_state=refined,
        failed=jnp.where(final, failed, failed | carry.baseline_failed),
    )


def _finish_streamed(carry, rollback_state):
    """Save the exact streamed plan before preparing the packed query.

    Args:
        carry: Scheduler with an exhausted streamed search.
        rollback_state: Original state for failed-game restoration.

    Returns:
        A packed, final, or completed scheduler state.
    """
    # With no streamed games, preserve the original physical-plan fallback.
    guards, valid, _, failed = clue_partition_search.result(carry.search)
    streamed = clue_partitions._ChildPlan(guards, valid, failed)
    remaining = carry.inputs.selected & ~carry.packed[:, None]
    streamed = jax.lax.cond(
        jnp.any(remaining), lambda: streamed, lambda: carry.physical
    )
    scratch, memberships = clue_partitions._allocate_children(
        carry.inputs.state,
        carry.physical,
        carry.inputs.selected & carry.packed[:, None],
    )
    carry = carry._replace(
        phase=jnp.int32(PACKED),
        query_state=scratch,
        memberships=memberships,
        streamed=streamed,
    )
    empty = jnp.zeros_like(carry.inputs.selected)
    return jax.lax.cond(
        jnp.any(carry.packed),
        lambda: carry,
        lambda: _finish_packed(
            carry, hsm_types.ClueMeaningValidity(empty, empty), rollback_state
        ),
    )


def _finish_physical(carry):
    """Choose independent packed games and initialize the remaining search.

    Args:
        carry: Scheduler with an exhausted physical-only guard search.

    Returns:
        Scheduler prepared to seek its first streamed request.
    """
    # Match the old physical-plan eligibility before any semantic leaf is tested.
    guards, valid, _, failed = clue_partition_search.result(carry.search)
    physical = clue_partitions._ChildPlan(guards, valid, failed)
    independent = clue_partitions._single_parent_outers(carry.inputs)
    packed = independent & ~failed & carry.changed
    remaining = carry.inputs.selected & ~packed[:, None]
    current, request = _initialize_search(carry.inputs, remaining)
    return carry._replace(
        phase=jnp.int32(STREAMED),
        physical=physical,
        packed=packed,
        search=current,
        request=request,
    )


def _seek_query(carry, rollback_state):
    """Advance physical search until one proof request or final phase is ready.

    Args:
        carry: Scheduler after consuming a previous visit.
        rollback_state: Original state for failed-game restoration.

    Returns:
        Scheduler ready to evaluate one original, streamed, packed, or final state.
    """

    # Both planning modes enter one continuation callsite and share its matcher.
    def pending(current):
        """Check whether a planning visit still needs its next request.

        Args:
            current: Current selected-action planning state and pending semantic request.

        Returns:
            Whether the current planning phase still needs a request.
        """
        # Seek another request only while a planning phase remains unsuspended.
        return (
            (current.phase == PHYSICAL) | (current.phase == STREAMED)
        ) & ~current.request.ready

    def advance(current):
        """Find the next terminal or finish an exhausted planning phase.

        Args:
            current: Current selected-action planning state and physical-search cursor.

        Returns:
            Planning state with a ready semantic request or a completed phase.
        """
        # Use this visit's exact retained state and consume its evidence once.
        inputs = _search_inputs(current.inputs)
        progress, request = clue_partition_search.next_request(inputs, current.search)
        current = current._replace(search=progress, request=request)

        def ready():
            """Install exact original-bank guards only for a semantic request.

            Returns:
                Planning state carrying the query guards for the ready semantic request.
            """
            # Streamed proofs restrict the original bank; physical leaves keep its state.
            query = jax.lax.cond(
                current.phase == STREAMED,
                lambda: clue_partition_search.condition_request(inputs, request),
                lambda: current.query_state,
            )
            return current._replace(query_state=query)

        return jax.lax.cond(
            request.ready,
            ready,
            lambda: jax.lax.cond(
                current.phase == PHYSICAL,
                lambda: _finish_physical(current),
                lambda: _finish_streamed(current, rollback_state),
            ),
        )

    return jax.lax.while_loop(pending, advance, carry)


def _resume(carry, meaning):
    """Resume the exact suspended physical or semantic leaf visit.

    Args:
        carry: Scheduler with the original unconsumed terminal request.
        meaning: Terminal validity and overflow on [B, P] selected parents.

    Returns:
        Scheduler ready to seek the next terminal or complete the plan.
    """
    # Acceptance, overflow, branching, and parent advancement stay centralized.
    current = clue_partition_search.resume_search(
        _search_inputs(carry.inputs), carry.search, carry.request, meaning
    )
    return carry._replace(
        search=current, request=carry.request._replace(ready=jnp.bool_(False))
    )


def _consume_evaluation(
    carry, evaluation, state, authority_before, action_ids, legal, transition, topology
):
    """Consume a fresh proof according to its original scheduler request.

    Args:
        carry: Current scheduler request and compact original decision data.
        evaluation: Fresh evidence from the single shared evaluator callsite.
        state: Original convention state.
        authority_before: Original engine boundary.
        action_ids: Selected canonical action IDs [B, 1].
        legal: Original legality [B, 1].
        transition: Accepted public transition.
        topology: Static game topology.

    Returns:
        Scheduler after classifying, accepting a leaf, or applying final meanings.
    """
    # The physical-only phase never reaches this evaluator consumer.
    evidence = evaluation.evidence
    handlers = (
        lambda: _initialize_carry(
            evaluation,
            state,
            authority_before,
            action_ids,
            legal,
            transition,
            topology=topology,
        ),
        lambda: carry,
        lambda: _resume(
            carry,
            clue_partition_search.select_request_meaning(
                carry.request, clue_partitions.clue_meaning_validity(evidence)
            ),
        ),
        lambda: _finish_packed(
            carry, clue_partitions.clue_meaning_validity(evidence), state
        ),
        lambda: _finish_final(carry, evidence, state, transition, topology),
    )
    first, final = carry.phase == INITIAL, carry.phase == FINAL
    consumed = jax.lax.switch(carry.phase, handlers)
    return _advance_meanings_if_needed(
        consumed, evidence, transition, topology, first, final
    )


def _finish_final(carry, evidence, state, transition, topology):
    """Prepare final proof rollback before the one shared meaning-update call.

    Args:
        carry: Scheduler with exact committed query rows.
        evidence: Fresh proof for those rows.
        state: Original rollback state.
        transition: Accepted public transition.
        topology: Static topology retained for the common consumer interface.

    Returns:
        Completed-phase carry whose query state is ready for semantic insertion.
    """
    # Keep evidence unchanged even when its failed game's state rolls back.
    del topology
    failed = carry.failed | _query_failed(evidence, carry.result, transition.accepted)
    refined = batching.select_lanes(~failed, carry.query_state, state)
    return carry._replace(phase=jnp.int32(DONE), query_state=refined, failed=failed)


def _advance_meanings_if_needed(carry, evidence, transition, topology, first, final):
    """Consume initial or final evidence through one semantic insertion kernel.

    Args:
        carry: Phase-consumed compact state with original result and response.
        evidence: Current fresh evidence, never stored in the loop carry.
        transition: Accepted public transition.
        topology: Static game geometry.
        first: Whether this visit established the original classification.
        final: Whether this visit evaluated committed refined rows.

    Returns:
        Carry with baseline or final semantic output and exact failure flags.
    """
    # Initial updates matter only when at least one lane needs the baseline.
    enabled = final | (first & jnp.any(~carry.changed))

    def advance():
        """Apply matching original or committed proof to its prepared state.

        Returns:
            HSM state advanced with the matching prepared proof and transition.
        """
        # Use this visit's exact retained state and consume its evidence once.
        query = jax.lax.cond(first, lambda: carry.semantic, lambda: carry.query_state)
        work = _selected_work(evidence, carry.result, carry.response)
        return selected_update.advance_selected_meanings(
            query, work, transition, topology, work.shape[2]
        )

    semantic, actor, failed = jax.lax.cond(
        enabled,
        advance,
        lambda: (carry.semantic, carry.actor, jnp.zeros_like(carry.failed)),
    )
    return carry._replace(
        semantic=semantic,
        actor=actor,
        failed=carry.failed | failed,
        baseline_failed=carry.baseline_failed | (first & failed),
    )


class AvailabilityCarry(NamedTuple):
    """Retain the availability cursor and one compact original-boundary cache."""

    selected: SelectedCarry
    stage: object
    cursor: object
    enabled: object
    available: object
    cache: selected_evaluation.BoundaryCache
    cache_ready: object


class QueryInputs(NamedTuple):
    """Keep immutable selected geometry and the complete alternative catalogue."""

    state: object
    authority: object
    prepared: object
    actions: object
    legal: object
    transition: object
    candidates: object
    facts: object
    candidate_legal: object


def _advance_prelude(current, evaluation, action_ids, legal, width):
    """Inspect the original trigger or consume one alternative's ordinary rules.

    Args:
        current: Availability cursor and compact selected progress.
        evaluation: Fresh evidence for the current action query.
        action_ids: Canonical IDs for that query.
        legal: Enabled query mask with one entry per game.
        width: Complete number of play and clue alternatives.

    Returns:
        Updated progress and whether to consume the original selected decision.
    """

    # Finish alternatives before retaining the selected decision and its trust.
    def probe():
        """Enable scanning only for games whose chop needs alternatives.

        Returns:
            Updated planning state and whether all games can skip the alternative scan.
        """
        # Other games wait without changing their own original decision.
        enabled = selected_evaluation.scan_needed(
            evaluation, action_ids, legal[:, None]
        )
        stage = jnp.where(
            jnp.any(enabled), jnp.int32(ALTERNATIVES), jnp.int32(SELECTED)
        )
        return current._replace(stage=stage, enabled=enabled), ~jnp.any(enabled)

    def alternative():
        """Stop each game once an eligible play or clue has been found.

        Returns:
            Updated alternative-search state and a false loop-stop flag.
        """
        # Actor-only evidence preserves the original unsplit giver meaning.
        work = selected_evaluation.complete_ordinary(
            evaluation, action_ids, legal[:, None]
        )
        found = current.available | early_game_semantics.actions_available(work)
        cursor = current.cursor + 1
        finished = (cursor >= width) | ~jnp.any(current.enabled & ~found)
        return current._replace(
            stage=jnp.where(finished, jnp.int32(SELECTED), jnp.int32(ALTERNATIVES)),
            cursor=cursor,
            available=found,
        ), jnp.bool_(False)

    return jax.lax.cond(
        current.stage == PROBE,
        probe,
        lambda: jax.lax.cond(
            current.stage == ALTERNATIVES,
            alternative,
            lambda: (current, jnp.bool_(True)),
        ),
    )


def _empty_tree(template):
    """Allocate bounded zero storage from abstract array metadata.

    Args:
        template: Array shapes obtained without executing semantic calculations.

    Returns:
        The same tree with zero-filled array leaves and unchanged static fields.
    """
    # Shape tracing shares the same stable evaluator trace as the real loop.
    return jax.tree.map(lambda value: jnp.zeros(value.shape, value.dtype), template)


def _initial_schedule(inputs, topology):
    """Allocate only the compact carry required by the common evaluator loop.

    Args:
        inputs: Immutable selected action and complete alternative geometry.
        topology: Static game geometry for this selected operation.

    Returns:
        Initial availability stage with shaped, empty search and cache storage.
    """
    # Abstract templates establish shapes without executing an extra proof.
    trust = jnp.zeros((inputs.state.variant_outer.size,), dtype=jnp.bool_)
    available = jnp.zeros((inputs.actions.shape[0],), dtype=jnp.bool_)
    cache_shape = jax.eval_shape(
        _prepare_original_cache,
        inputs.state,
        inputs.prepared,
        inputs.legal,
    )
    cache = _empty_tree(cache_shape)
    abstract = jax.eval_shape(
        functools.partial(selected_evaluation.evaluate_query, topology=topology),
        inputs.state,
        inputs.prepared,
        trust,
        inputs.legal[:, 0],
        jnp.bool_(True),
        jnp.bool_(False),
        available,
        cache,
        jnp.bool_(False),
    )
    template = jax.eval_shape(
        functools.partial(_initialize_carry, topology=topology),
        abstract,
        inputs.state,
        inputs.authority,
        inputs.actions,
        inputs.legal,
        inputs.transition,
    )
    initial = _empty_tree(template)._replace(
        phase=jnp.int32(INITIAL), query_state=inputs.state, trust=trust
    )
    return AvailabilityCarry(
        initial,
        jnp.int32(PROBE),
        jnp.int32(0),
        available,
        available,
        cache,
        jnp.bool_(False),
    )


def _query_geometry(current, inputs):
    """Select alternative or original geometry without changing literal facts.

    Args:
        current: Current availability stage and candidate cursor.
        inputs: Original selected boundary and complete alternative facts.

    Returns:
        Prepared boundary, canonical IDs, enabled games, and query-mode flags.
    """
    # Preserve the original recipient witness even when an alternative targets
    # another seat; action preparation selects that recipient from the owner bank.
    alternative = current.stage == ALTERNATIVES
    first = (current.stage != SELECTED) | (current.selected.phase == INITIAL)
    width = inputs.candidates.shape[1]

    def choose(candidate, original):
        """Read one bounded candidate column or the original selected values.

        Args:
            candidate: Bounded array of alternative values to read by cursor.
            original: Previously selected values retained outside an alternative.

        Returns:
            The current alternative column or the original selected values.
        """
        # Clip the exhausted cursor because both conditional branches are traced.
        item = jax.lax.dynamic_slice_in_dim(
            candidate, jnp.minimum(current.cursor, width - 1), 1, axis=1
        )
        return jnp.where(alternative, item, original)

    facts = jax.tree.map(choose, inputs.facts, inputs.prepared.actions)
    action_ids = choose(inputs.candidates, inputs.actions)
    allowed = choose(inputs.candidate_legal, inputs.legal)[:, 0]
    allowed = jnp.where(
        alternative,
        allowed & current.enabled & ~current.available,
        jnp.where(first, inputs.legal[:, 0], inputs.transition.accepted),
    )
    return (
        inputs.prepared._replace(actions=facts),
        action_ids,
        allowed,
        first,
        alternative,
    )


def _evaluate_visit(current, inputs, topology):
    """Evaluate and immediately consume one exact semantic request.

    Args:
        current: Compact search, availability, and original-boundary cache.
        inputs: Original selected geometry and alternative facts.
        topology: Static game geometry.

    Returns:
        Updated progress with rich proof evidence already consumed.
    """
    # Every semantic phase reaches this one evaluator callsite.
    prepared, action_ids, allowed, first, alternative = _query_geometry(current, inputs)
    evaluation = selected_evaluation.evaluate_query(
        current.selected.query_state,
        prepared,
        current.selected.trust,
        allowed,
        first,
        alternative,
        current.available,
        current.cache,
        current.cache_ready & first,
        topology=topology,
    )
    updated, consume = _advance_prelude(
        current, evaluation, action_ids, allowed, inputs.candidates.shape[1]
    )
    selected = jax.lax.cond(
        consume,
        lambda: _consume_evaluation(
            current.selected,
            evaluation,
            inputs.state,
            inputs.authority,
            inputs.actions,
            inputs.legal,
            inputs.transition,
            topology,
        ),
        lambda: current.selected,
    )
    saved = jax.lax.cond(
        current.stage == PROBE,
        lambda: selected_evaluation.compact_boundary(
            selected_evaluation.BoundaryCache(
                evaluation.evidence.views, evaluation.good_touch
            )
        ),
        lambda: current.cache,
    )
    return updated._replace(
        selected=selected,
        cache=saved,
        cache_ready=current.cache_ready | (current.stage == PROBE),
    )


def _visit_schedule(current, inputs, topology):
    """Consume one physical leaf or semantic proof before seeking the next.

    Args:
        current: Compact scheduler progress for this visit.
        inputs: Original selected action and immutable boundary facts.
        topology: Static game geometry.

    Returns:
        Progress ready for another query or final completion.
    """

    # Physical planning accepts feasible leaves without inventing clue evidence.
    def physical():
        """Keep the exact existing physical-only planner acceptance.

        Returns:
            Planning state with the selected physical planner resumed using the accepted meaning.
        """
        # Semantic validation follows after independent children are allocated.
        valid = current.selected.request.selected
        meaning = hsm_types.ClueMeaningValidity(valid, jnp.zeros_like(valid))
        return current._replace(selected=_resume(current.selected, meaning))

    physical_only = (current.stage == SELECTED) & (current.selected.phase == PHYSICAL)
    updated = jax.lax.cond(
        physical_only, physical, lambda: _evaluate_visit(current, inputs, topology)
    )
    selected = jax.lax.cond(
        updated.stage == SELECTED,
        lambda: _seek_query(updated.selected, inputs.state),
        lambda: updated.selected,
    )
    return updated._replace(selected=selected)


def _visit_cached_schedule(current, inputs, cache, topology):
    """Reuse the original boundary without carrying it as mutable loop state.

    Args:
        current: Query progress with cache fields omitted.
        inputs: Original selected action and immutable boundary facts.
        cache: Exact original boundary prepared before the first probe.
        topology: Static game geometry.

    Returns:
        Updated progress with the immutable cache omitted again.
    """
    # The original boundary is prepared once and stays fixed through every visit.
    restored = current._replace(cache=cache, cache_ready=jnp.bool_(True))
    updated = _visit_schedule(restored, inputs, topology)

    # Only search progress changes; keeping the cache outside avoids loop copies.
    return updated._replace(cache=None, cache_ready=None)


def _prepare_original_cache(state, prepared, legal):
    """Capture the exact original boundary before evaluating the first action.

    Args:
        state: Original convention state.
        prepared: Original action facts and shared physical boundary.
        legal: Original authority legality shaped [B, 1].

    Returns:
        Compact views and context with the original probe's overflow included.
    """
    # This replaces the first probe's preparation without adding a matching pass.
    boundary = selected_evaluation.prepare_boundary(
        state, prepared, legal[:, 0], jnp.bool_(True), jnp.bool_(False)
    )
    views = boundary.views
    overflow = boundary.context.capacity_overflow.reshape(views.variant_active.shape)
    views = views.replace(capacity_overflow=views.capacity_overflow | overflow)
    return selected_evaluation.compact_boundary(boundary._replace(views=views))


def _run_selected(
    state, authority_before, prepared, actions, legal, transition, topology
):
    """Run all selected proofs and alternatives through one bounded scheduler.

    Args:
        state: Original convention state.
        authority_before: Matching original engine boundary.
        prepared: Shared immutable literal and physical boundary.
        actions: Canonical selected IDs shaped [B, 1].
        legal: Original authority legality shaped [B, 1].
        transition: Accepted public transition, excluding resets.
        topology: Static game geometry.

    Returns:
        Completed compact selected state and original decision flags.
    """
    # Prepare cheap candidate geometry once; solve each required proof in the loop.
    candidates, facts, candidate_legal = authority_lib.alternative_action_facts(
        state, authority_before, topology
    )
    inputs = QueryInputs(
        state,
        authority_before,
        prepared,
        actions,
        legal,
        transition,
        candidates,
        facts,
        candidate_legal,
    )
    # Keep the original boundary fixed without duplicating the action evaluator.
    initial = _initial_schedule(inputs, topology)
    cache = _prepare_original_cache(state, prepared, legal)
    completed = jax.lax.while_loop(
        lambda current: (current.stage != SELECTED) | (current.selected.phase != DONE),
        lambda current: _visit_cached_schedule(current, inputs, cache, topology),
        initial._replace(cache=None, cache_ready=None),
    )
    return completed.selected


def step_selected(
    self,
    state,
    authority_before,
    authority_after,
    selected_action_ids,
    selected_legal,
    reset_mask,
):
    """Advance the real transition after one shared selected-proof traversal.

    Args:
        self: Existing immutable HSM configuration.
        state: Original convention state.
        authority_before: Original engine boundary.
        authority_after: Real resulting engine boundary, including resets.
        selected_action_ids: Selected canonical actions [B].
        selected_legal: Original authority legality [B].
        reset_mask: Games to initialize instead of advancing.

    Returns:
        Original public classification and exact updated HSM state.
    """
    # Authority preparation and final registry/reset handling retain their owners.
    actions = selected_action_ids[:, None]
    prepared = authority_lib.prepare_action_boundary(
        state, authority_before, actions, self.topology
    )
    transition = authority_lib.project_public_transition(
        state,
        authority_before,
        authority_after,
        selected_action_ids,
        selected_legal & ~reset_mask,
        self.topology,
    )
    completed = _run_selected(
        state,
        authority_before,
        prepared,
        actions,
        selected_legal[:, None],
        transition,
        self.topology,
    )
    return _finish_selected(
        self, state, authority_after, selected_legal, reset_mask, transition, completed
    )


def _finish_selected(
    hsm, state, authority_after, legal, reset_mask, transition, completed
):
    """Commit completed meanings or lifecycle rollback and advance public state.

    Args:
        hsm: HSM configuration supplying topology and initialization.
        state: Original convention state.
        authority_after: Real post-action engine state, including reset games.
        legal: Original authority legality for the selected actions.
        reset_mask: Games replaced by fresh initialization.
        transition: Accepted public transition excluding resets.
        completed: Finished original classification and semantic update.

    Returns:
        Exact next state with overflow-suppressed original classifications.
    """
    # Failed semantic insertion still retains real lifecycle and public progress.
    semantic = batching.select_lanes(
        ~completed.failed, completed.semantic, completed.lifecycle
    )
    semantic = semantic.replace(
        capacity_overflow=state.capacity_overflow | completed.failed
    )
    next_state = selected_update.advance_selected_registry(
        hsm,
        state,
        semantic,
        completed.lifecycle,
        transition,
        completed.actor,
        legal,
        reset_mask,
        authority_after,
    )
    overflow = (
        completed.result.capacity_overflow[:, 0] | completed.failed
        | next_state.capacity_overflow
    )
    return hsm_types.HSMUpdate(
        next_state,
        completed.result.follows[:, 0] & ~overflow,
        completed.result.violations[:, 0] & ~overflow,
        overflow,
    )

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
from rl.conventions.h_group import clue_evidence
from rl.conventions.h_group import clue_partition_search
from rl.conventions.h_group import clue_partitions
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import selected_evaluation
from rl.conventions.h_group import selected_update
from rl.conventions.h_group import semantic_model

INITIAL, PHYSICAL, STREAMED, PACKED, FINAL, DONE = range(6)


class PlanningViews(NamedTuple):
    """Retain only original observer witnesses consumed by physical guard search."""

    grounding: object
    outer_observer: object
    variant_active: object


class PlanningProjection(NamedTuple):
    """Retain only original clue-group guards and validity needed by planning."""

    guards: object
    valid: object


class PhysicalPlan(NamedTuple):
    """Keep packed guards with their original parent and child validity positions.

    Attributes:
        guards: Consumed guard rows shaped [B, MAX_OBSERVER_VARIANTS, H].
        valid: Original parent and child positions shaped [B, V, 32].
        failed: Original per-game failures, preserved without their unused guards.
    """

    guards: object
    valid: object
    failed: object


class SelectedCarry(NamedTuple):
    """Keep bounded selected-planning state without rich evaluated evidence."""

    phase: object
    query_state: object
    inputs: object
    physical: object
    packed: object
    changed: object
    memberships: object
    search: object
    request: object
    result: object
    response: object
    trust: object
    original_knowledge: object
    query_knowledge: object
    semantic: object
    lifecycle: object
    response_parents: object
    baseline_failed: object
    failed: object
    actor: object


def _compact_physical(plan, selected):
    """Store only guards that the completed physical plan will allocate.

    Args:
        plan: Completed physical children indexed by original parent and child.
        selected: Parents consumed by the packed allocation, shaped [B, V].

    Returns:
        At most 32 guards per game, original validity positions, and failures.
    """
    # Search has already charged every child to capacity. Failed or unused
    # plans never allocate children, so their guard payload need not survive.
    valid = plan.valid & selected[..., None] & ~plan.failed[:, None, None]
    batch = valid.shape[0]
    flat = valid.reshape(batch, -1)
    positions = jnp.cumsum(flat, axis=-1, dtype=jnp.int32) - 1
    capacity = hsm_types.MAX_OBSERVER_VARIANTS
    positions = jnp.where(flat, positions, capacity)
    guards = jnp.zeros((batch, capacity, plan.guards.shape[-1]), plan.guards.dtype)
    guards = guards.at[jnp.arange(batch)[:, None], positions].set(
        plan.guards.reshape(batch, -1, plan.guards.shape[-1]), mode="drop"
    )
    return PhysicalPlan(guards, valid, plan.failed)


def _expand_physical(plan):
    """Restore physical guards at their unchanged parent and child positions.

    Args:
        plan: Packed physical guard payload and original validity positions.

    Returns:
        The existing child-plan interface consumed by shared allocation helpers.
    """
    # Stable prefix positions preserve duplicate guards and child ordering.
    batch = plan.valid.shape[0]
    positions = jnp.cumsum(plan.valid.reshape(batch, -1), axis=-1) - 1
    guards = plan.guards[jnp.arange(batch)[:, None], jnp.maximum(positions, 0)]
    guards = guards.reshape(plan.valid.shape + (plan.guards.shape[-1],))
    guards = jnp.where(plan.valid[..., None], guards, jnp.uint32(0))
    return clue_partitions._ChildPlan(guards, plan.valid, plan.failed)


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


def _observer_responses(work):
    """Save established duties by observer before clue refinement changes rows.

    Args:
        work: Original complete classification and observer response priorities.

    Returns:
        Response priorities indexed by physical observer seat instead of variant.
    """
    # Established duties already agree across each observer's complete cohort.
    outer = work.views.outer_observer
    players = jnp.arange(work.views.hand_card_ids.shape[2])
    rows = jnp.arange(outer.shape[1])
    first = jnp.min(jnp.where(
        outer[:, None] == players[None, :, None], rows, outer.shape[1] - 1,
    ), axis=-1)
    batch = jnp.arange(outer.shape[0])[:, None]
    return jax.tree.map(lambda value: value[batch, first], work.response)


def _selected_work(evidence, result, response):
    """Present fresh meaning evidence to update helpers without unused rule data.

    Args:
        evidence: Fresh evidence for exactly the state being committed.
        result: Original classification, never re-decided during refinement.
        response: Original cohort-established duties indexed by observer seat.

    Returns:
        Ephemeral ClassificationWork containing only fields read by updates.
    """
    # Final update helpers never inspect rule arrays, discard facts, or value.
    batch, variants = evidence.views.variant_active.shape
    # A refined child keeps its observer's original duties, regardless of its slot.
    observers = jnp.maximum(evidence.views.outer_observer, 0)
    response = jax.tree.map(
        lambda value: value[jnp.arange(batch)[:, None], observers], response
    )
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
    physical = PhysicalPlan(
        jnp.zeros_like(current.plan.guards[:, 0]),
        jnp.zeros_like(current.plan.valid), current.plan.overflow,
    )
    lifecycle, selected_pre, response_parents = selected_update.selected_lifecycle(
        state, work, transition
    )
    literal_failed = prepared.capacity_overflow & ~state.capacity_overflow
    baseline = batching.select_lanes(~literal_failed, prepared, state)
    actor = selected_pre.actor.astype(jnp.int32)
    baseline_failed = literal_failed | _query_failed(
        evaluation.evidence, work.result, transition.accepted
    )
    phase = jnp.where(jnp.any(changed), jnp.int32(PHYSICAL), jnp.int32(DONE))
    knowledge = selected_evaluation.original_knowledge(evaluation, jnp.any(changed))
    return SelectedCarry(
        phase,
        prepared,
        inputs,
        physical,
        jnp.zeros_like(changed),
        changed,
        jnp.zeros_like(physical.valid, dtype=jnp.uint32),
        current,
        request,
        work.result,
        _observer_responses(work),
        work.variants.clue_projection.good_touch_trusted,
        knowledge,
        knowledge,
        baseline,
        lifecycle,
        response_parents,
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
    refined, failed, memberships = clue_partitions._finish_packed_refinement(
        meaning,
        inputs=carry.inputs,
        physical=_expand_physical(carry.physical),
        packed=carry.packed,
        memberships=carry.memberships,
        streamed=clue_partitions._ChildPlan(
            carry.search.plan.guards,
            carry.search.plan.valid,
            carry.search.plan.overflow,
        ),
        rollback_state=rollback_state,
    )
    final = jnp.any(carry.changed & ~failed)
    return carry._replace(
        phase=jnp.where(final, jnp.int32(FINAL), jnp.int32(DONE)),
        query_state=refined,
        query_knowledge=clue_evidence.inherit_parent_knowledge(
            carry.original_knowledge, memberships
        ),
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
    physical = _expand_physical(carry.physical)
    remaining = carry.inputs.selected & ~carry.packed[:, None]
    streamed = jax.lax.cond(
        jnp.any(remaining), lambda: streamed, lambda: physical
    )
    scratch, memberships = clue_partitions._allocate_children(
        carry.inputs.state,
        physical,
        carry.inputs.selected & carry.packed[:, None],
    )
    carry = carry._replace(
        phase=jnp.int32(PACKED),
        query_state=scratch,
        memberships=memberships,
        query_knowledge=clue_evidence.inherit_parent_knowledge(
            carry.original_knowledge, memberships
        ),
        # Search is exhausted; reuse its plan storage for the final result.
        search=carry.search._replace(plan=carry.search.plan._replace(
            guards=streamed.guards, valid=streamed.valid, overflow=streamed.failed
        )),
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
        physical=_compact_physical(physical, carry.inputs.selected & packed[:, None]),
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


def _finish_unchanged_packed(before, after, evidence, state, transition, topology):
    """Reuse a packed proof when committing its children changes no state array.

    Args:
        before: Scheduler whose packed query supplied the current evidence.
        after: Scheduler after validating and allocating those packed children.
        evidence: Complete proof for the exact query state in before.
        state: Original state used for atomic rollback.
        transition: Accepted public action shared by packed and final queries.
        topology: Static game geometry for the existing final consumer.

    Returns:
        Updated scheduler and whether the current evidence also completed final proof.
    """
    # Reuse a proof only when both its hand restrictions and inherited original
    # knowledge agree. A row move must not silently change an exception premise.
    eligible = (before.phase == PACKED) & (after.phase == FINAL)
    identical = jax.lax.cond(
        eligible,
        lambda: jnp.all(jnp.stack([
            jnp.array_equal(old, new)
            for old, new in zip(
                jax.tree.leaves((before.query_state, before.query_knowledge)),
                jax.tree.leaves((after.query_state, after.query_knowledge)),
            )
        ])),
        lambda: jnp.bool_(False),
    )
    completed = jax.lax.cond(
        identical,
        lambda: _finish_final(after, evidence, state, transition, topology),
        lambda: after,
    )
    return completed, identical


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
    consumed, reused = _finish_unchanged_packed(
        carry, consumed, evidence, state, transition, topology
    )
    return _advance_meanings_if_needed(
        consumed, evidence, transition, topology, first, final | reused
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
            query, work, transition, topology, work.shape[2],
            original_lifecycle=carry.lifecycle,
            original_parents=carry.response_parents,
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
    """Allocate only the compact refinement carry required by selected updates.

    Args:
        inputs: Immutable selected action and complete alternative geometry.
        topology: Static game geometry for this selected operation.

    Returns:
        Initial selected scheduler with shaped, empty refinement progress.
    """
    # Abstract templates establish shapes without executing an extra proof.
    # Each evaluation owns its original-to-prospective projection cache.
    trust = jnp.zeros((inputs.state.variant_outer.size,), dtype=jnp.bool_)
    knowledge = clue_evidence.empty_parent_knowledge(
        inputs.state.variant_outer.shape, inputs.state.hand_card_ids.shape[-2:]
    )
    candidates = selected_evaluation.ActionQuery(
        inputs.facts, inputs.candidates, inputs.candidate_legal
    )
    abstract = jax.eval_shape(
        functools.partial(selected_evaluation.evaluate_query, topology=topology),
        inputs.state, inputs.prepared, trust, inputs.actions, inputs.legal[:, 0],
        jnp.bool_(True), candidates,
        original_parent_knowledge=knowledge,
    )
    template = jax.eval_shape(
        functools.partial(_initialize_carry, topology=topology),
        abstract._replace(query_cache=None), inputs.state, inputs.authority,
        inputs.actions, inputs.legal, inputs.transition,
    )
    return _empty_tree(template)._replace(
        phase=jnp.int32(INITIAL), query_state=inputs.state, trust=trust,
        original_knowledge=knowledge,
        query_knowledge=knowledge,
    )


def _evaluate_visit(current, inputs, topology):
    """Evaluate and immediately consume one exact semantic boundary request.

    Args:
        current: Compact selected refinement progress and original giver trust.
        inputs: Original selected geometry and alternative facts.
        topology: Static game geometry.

    Returns:
        Updated progress with rich proof evidence already consumed.
    """
    # Alternatives share this request's boundary inside the evaluator itself.
    initial = current.phase == INITIAL
    legal = jnp.where(initial, inputs.legal[:, 0], inputs.transition.accepted)
    candidates = selected_evaluation.ActionQuery(
        inputs.facts, inputs.candidates, inputs.candidate_legal
    )
    evaluation = selected_evaluation.evaluate_query(
        current.query_state, inputs.prepared, current.trust, inputs.actions,
        legal, initial, candidates, topology=topology,
        original_parent_knowledge=current.query_knowledge,
    )
    # Cache reuse ends with this evaluation, before its action evidence is consumed.
    return _consume_evaluation(
        current, evaluation._replace(query_cache=None),
        inputs.state, inputs.authority, inputs.actions, inputs.legal,
        inputs.transition, topology,
    )


def _visit_schedule(current, inputs, topology):
    """Consume one physical leaf or semantic proof before seeking the next.

    Args:
        current: Compact selected scheduler progress for this visit.
        inputs: Original selected action and immutable boundary facts.
        topology: Static game geometry.

    Returns:
        Progress ready for another query or final completion.
    """
    # Physical leaves need only their existing feasible-guard acceptance.
    def physical():
        """Resume the physical planner without inventing new semantic evidence.

        Returns:
            Selected scheduler with its current physical request accepted.
        """
        # Semantic validation follows after independent children are allocated.
        valid = current.request.selected
        meaning = hsm_types.ClueMeaningValidity(valid, jnp.zeros_like(valid))
        return _resume(current, meaning)

    updated = jax.lax.cond(
        current.phase == PHYSICAL, physical,
        lambda: _evaluate_visit(current, inputs, topology),
    )
    # Continue only with the bounded planning progress retained by this visit.
    return _seek_query(updated, inputs.state)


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
    # Each semantic visit projects once and handles its own action alternatives.
    initial = _initial_schedule(inputs, topology)
    return jax.lax.while_loop(
        lambda current: current.phase != DONE,
        lambda current: _visit_schedule(current, inputs, topology),
        initial,
    )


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

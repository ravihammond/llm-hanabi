"""Exact solver tests over compiled canonical HSM programs."""

from __future__ import annotations

from dataclasses import replace
from itertools import product

import jax
import jax.numpy as jnp
from jax import lax
import pytest

from obl.obl_train.conventions.h_group import (
    manifests as h_group_manifests,
    program as h_group_program,
    solver as h_group_solver,
)
from obl.obl_train.conventions.h_group.contract import (
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_DIAGNOSTIC_OUTPUTS,
    MAX_TRANSITIONS,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from obl.obl_train.conventions.h_group.solver import (
    _has_verified_frame_candidate,
    _solve_exact_program,
    GuardStatus,
    cardinality_cache_lookup,
    cardinality_cache_store,
    empty_cardinality_cache,
    empty_knowledge_frame_cache,
    empty_residual_merge_cache,
    enforce_copy_feasibility,
    empty_knowledge_query_cache,
    initialize_solver_state,
    knowledge_frame_cache_lookup,
    knowledge_frame_cache_store,
    narrow_decision,
    query_cache_lookup,
    query_cache_store,
    residual_cache_lookup,
    residual_cache_store,
    solve_exact_catalogue_program,
    solve_exact_multi_root,
    solve_exact_program,
    solve_exact_selected_program,
    solve_knowledge_frame,
    solve_knowledge_queries,
    validate_query_dependencies,
)


def _branching_scheduler_program():
    """Return a three-level exact tree with compiler-owned guarded licenses."""

    table_rows = [1] * len(h_group_manifests.ProgramTable)
    table_rows[h_group_manifests.ProgramTable.DECISIONS] = 3
    table_rows[h_group_manifests.ProgramTable.GUARDS] = 3
    table_rows[h_group_manifests.ProgramTable.ACTION_LICENSES] = 3
    table_rows[h_group_manifests.ProgramTable.OUTPUT_CONTRIBUTIONS] = 4
    manifest = replace(
        h_group_manifests.generate_capacity_manifest(2),
        compiler=h_group_manifests.CompilerCapacityManifest(
            table_rows=tuple(table_rows)
        ),
    )
    program = h_group_program.empty_constraint_program(manifest)
    decisions = program.decisions.replace(
        count=jnp.asarray(3, dtype=jnp.int32),
        valid=program.decisions.valid.at[:3].set(True),
        kind=program.decisions.kind.at[:3].set(h_group_program.DecisionKind.BRANCH),
        domain_size=program.decisions.domain_size.at[:3].set(2),
        domain_mask=program.decisions.domain_mask.at[:3].set(jnp.uint32(3)),
    )
    guards = program.guards.replace(
        count=jnp.asarray(3, dtype=jnp.int32),
        valid=program.guards.valid.at[:3].set(True),
        decision_id=program.guards.decision_id.at[:3].set(
            jnp.arange(3, dtype=jnp.int32)
        ),
        allowed_value_mask=program.guards.allowed_value_mask.at[:3].set(jnp.uint32(2)),
    )
    licenses = program.action_licenses.replace(
        count=jnp.asarray(3, dtype=jnp.int32),
        valid=program.action_licenses.valid.at[:3].set(True),
        positive=program.action_licenses.positive.at[:3].set(True),
        action_id=program.action_licenses.action_id.at[:3].set(0),
        classifier_id=program.action_licenses.classifier_id.at[:3].set(0),
        guard_id=program.action_licenses.guard_id.at[:3].set(
            jnp.arange(3, dtype=jnp.int32)
        ),
        kind=program.action_licenses.kind.at[:3].set(
            h_group_program.LicenseKind.FOLLOW
        ),
    )
    return program.replace(
        decisions=decisions,
        guards=guards,
        action_licenses=licenses,
    )


def _two_frame_guard_program():
    """Return two independent guarded frames and root-tagged action licenses."""

    table_rows = [1] * len(h_group_manifests.ProgramTable)
    table_rows[h_group_manifests.ProgramTable.DECISIONS] = 2
    table_rows[h_group_manifests.ProgramTable.GUARDS] = 2
    table_rows[h_group_manifests.ProgramTable.KNOWLEDGE_FRAMES] = 2
    table_rows[h_group_manifests.ProgramTable.IDENTITY_RESTRICTIONS] = 2
    table_rows[h_group_manifests.ProgramTable.ACTION_LICENSES] = 2
    manifest = replace(
        h_group_manifests.generate_capacity_manifest(2),
        compiler=h_group_manifests.CompilerCapacityManifest(
            table_rows=tuple(table_rows)
        ),
    )
    program = h_group_program.empty_constraint_program(manifest)
    decisions = program.decisions.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.decisions.valid.at[:2].set(True),
        kind=program.decisions.kind.at[:2].set(h_group_program.DecisionKind.BRANCH),
        domain_size=program.decisions.domain_size.at[:2].set(2),
        domain_mask=program.decisions.domain_mask.at[:2].set(jnp.uint32(3)),
    )
    guards = program.guards.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.guards.valid.at[:2].set(True),
        decision_id=program.guards.decision_id.at[:2].set(
            jnp.arange(2, dtype=jnp.int32)
        ),
        allowed_value_mask=program.guards.allowed_value_mask.at[:2].set(jnp.uint32(2)),
    )
    frames = program.knowledge_frames.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.knowledge_frames.valid.at[:2].set(True),
        kind=program.knowledge_frames.kind.at[:2].set(
            h_group_program.KnowledgeFrameKind.ONTIC
        ),
        boundary=program.knowledge_frames.boundary.at[:2].set(
            jnp.arange(2, dtype=jnp.int16)
        ),
        observer_player=program.knowledge_frames.observer_player.at[:2].set(0),
    )
    restrictions = program.identity_restrictions.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.identity_restrictions.valid.at[:2].set(True),
        frame_id=program.identity_restrictions.frame_id.at[:2].set(
            jnp.arange(2, dtype=jnp.int32)
        ),
        card_id=program.identity_restrictions.card_id.at[:2].set(0),
        guard_id=program.identity_restrictions.guard_id.at[:2].set(
            jnp.arange(2, dtype=jnp.int32)
        ),
        allowed_identity_mask=(
            program.identity_restrictions.allowed_identity_mask.at[:2].set(
                jnp.uint32(1)
            )
        ),
    )
    licenses = program.action_licenses.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.action_licenses.valid.at[:2].set(True),
        positive=program.action_licenses.positive.at[:2].set(True),
        root_boundary=program.action_licenses.root_boundary.at[:2].set(
            jnp.arange(2, dtype=jnp.int16)
        ),
        action_id=program.action_licenses.action_id.at[:2].set(5),
        classifier_id=program.action_licenses.classifier_id.at[:2].set(0),
        guard_id=program.action_licenses.guard_id.at[1].set(1),
        kind=program.action_licenses.kind.at[:2].set(
            h_group_program.LicenseKind.FOLLOW
        ),
    )
    return program.replace(
        decisions=decisions,
        guards=guards,
        knowledge_frames=frames,
        identity_restrictions=restrictions,
        action_licenses=licenses,
    )


def _unordered_exact_diagnoses(table) -> tuple[tuple[object, ...], ...]:
    """Return host-order-independent exact signatures and physical clauses."""

    host = jax.device_get(table)
    rows = []
    for diagnosis_id in range(host.valid.shape[0]):
        if not bool(host.valid[diagnosis_id]):
            continue
        clauses = []
        for clause_id in range(host.guard_clause_valid.shape[1]):
            if not bool(host.guard_clause_valid[diagnosis_id, clause_id]):
                continue
            clauses.append(
                tuple(host.guard_identity_domain[diagnosis_id, clause_id].tolist())
            )
        assert len(clauses) == int(host.guard_clause_count[diagnosis_id])
        rows.append(
            (
                tuple(host.rule_follow_mask[diagnosis_id].reshape(-1).tolist()),
                tuple(host.rule_violation_mask[diagnosis_id].reshape(-1).tolist()),
                tuple(host.final_follow_mask[diagnosis_id].tolist()),
                tuple(host.final_violation_mask[diagnosis_id].tolist()),
                tuple(host.application_active[diagnosis_id].tolist()),
                tuple(host.output_identity_mask[diagnosis_id].tolist()),
                int(host.signature_hash[diagnosis_id]),
                tuple(sorted(clauses)),
            )
        )
    assert len(rows) == int(host.count)
    return tuple(sorted(rows))


def test_every_positive_active_work_window_preserves_the_exact_outcome() -> None:
    """Multiple lanes change work order, never exact semantic output."""

    program = _branching_scheduler_program()

    single = jax.device_get(
        solve_exact_program(
            program,
            frame_id=jnp.asarray(0, dtype=jnp.int32),
            active_work_window=1,
        )
    )
    jax.clear_caches()
    wider = solve_exact_program(
        program,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        active_work_window=3,
    )

    assert jax.tree_util.tree_all(
        jax.tree.map(
            jnp.array_equal,
            single.replace(
                diagnoses=wider.diagnoses,
                scheduler=wider.scheduler,
            ),
            wider,
        )
    )
    assert _unordered_exact_diagnoses(single.diagnoses) == (
        _unordered_exact_diagnoses(wider.diagnoses)
    )
    assert int(wider.scheduler.peak_active) > 1
    assert int(wider.scheduler.fork_count) > 0
    assert int(single.scheduler.backpressure_count) > 0
    with pytest.raises(ValueError, match="active-work window"):
        solve_exact_program(
            program,
            frame_id=jnp.asarray(0, dtype=jnp.int32),
            active_work_window=0,
        )
    with pytest.raises(ValueError, match="reviewed static ceiling"):
        solve_exact_program(
            program,
            frame_id=jnp.asarray(0, dtype=jnp.int32),
            active_work_window=h_group_manifests.MAX_ACTIVE_WORK_WINDOW + 1,
        )
    jax.clear_caches()


def test_full_residual_cache_falls_back_to_exact_uncached_execution() -> None:
    """A full collision-safe cache never drops a new exact residual."""

    program = _branching_scheduler_program()
    uncached = _solve_exact_program(
        program,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        active_work_window=2,
        merge_cache_capacity=0,
        materialize_diagnoses=False,
    )
    full_cache = _solve_exact_program(
        program,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        active_work_window=2,
        merge_cache_capacity=1,
        materialize_diagnoses=False,
    )

    assert jax.tree_util.tree_all(
        jax.tree.map(
            jnp.array_equal,
            uncached.replace(scheduler=full_cache.scheduler),
            full_cache,
        )
    )
    assert int(full_cache.scheduler.cache_fallback_count) > 0
    jax.clear_caches()


def test_completed_residual_reuse_preserves_distinct_physical_guards() -> None:
    """A reused downstream contribution retains every exact incoming route."""

    table_rows = [1] * len(h_group_manifests.ProgramTable)
    manifest = replace(
        h_group_manifests.generate_capacity_manifest(2),
        compiler=h_group_manifests.CompilerCapacityManifest(
            table_rows=tuple(table_rows)
        ),
    )
    program = h_group_program.empty_constraint_program(manifest)
    decisions = program.decisions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.decisions.valid.at[0].set(True),
        kind=program.decisions.kind.at[0].set(h_group_program.DecisionKind.BRANCH),
        domain_size=program.decisions.domain_size.at[0].set(2),
        domain_mask=program.decisions.domain_mask.at[0].set(jnp.uint32(3)),
    )
    program = program.replace(decisions=decisions)

    uncached = solve_exact_program(
        program,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        enable_relevance_pruning=False,
        merge_cache_capacity=0,
    )
    cached = solve_exact_program(
        program,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        enable_relevance_pruning=False,
        merge_cache_capacity=2,
    )

    assert int(cached.retained_interpretation_count) == 2
    assert _unordered_exact_diagnoses(cached.diagnoses) == (
        _unordered_exact_diagnoses(uncached.diagnoses)
    )
    assert int(cached.scheduler.reused_residual_count) == 1
    assert int(cached.scheduler.distinct_guard_reuse_count) == 1
    assert int(cached.scheduler.completed_branch_count) == 2
    assert int(cached.scheduler.cache_miss_count) == 1
    assert int(cached.scheduler.cache_fallback_count) == 0
    assert int(cached.scheduler.branch_release_count) == 1
    jax.clear_caches()


def test_selected_solver_reuses_completed_residual_contributions() -> None:
    """Selected-action solving reuses exact work without changing classification."""

    table_rows = [1] * len(h_group_manifests.ProgramTable)
    manifest = replace(
        h_group_manifests.generate_capacity_manifest(2),
        compiler=h_group_manifests.CompilerCapacityManifest(
            table_rows=tuple(table_rows)
        ),
    )
    program = h_group_program.empty_constraint_program(manifest)
    decisions = program.decisions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.decisions.valid.at[0].set(True),
        kind=program.decisions.kind.at[0].set(h_group_program.DecisionKind.BRANCH),
        domain_size=program.decisions.domain_size.at[0].set(2),
        domain_mask=program.decisions.domain_mask.at[0].set(jnp.uint32(3)),
    )
    program = program.replace(decisions=decisions)

    uncached = solve_exact_selected_program(
        program,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        selected_action_id=jnp.asarray(0, dtype=jnp.int32),
        enable_relevance_pruning=False,
        merge_cache_capacity=0,
    )
    cached = solve_exact_selected_program(
        program,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        selected_action_id=jnp.asarray(0, dtype=jnp.int32),
        enable_relevance_pruning=False,
    )
    full_index = solve_exact_selected_program(
        program,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        selected_action_id=jnp.asarray(0, dtype=jnp.int32),
        enable_relevance_pruning=False,
        merge_cache_capacity=1,
    )
    reversed_cached = solve_exact_selected_program(
        program,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        selected_action_id=jnp.asarray(0, dtype=jnp.int32),
        enable_relevance_pruning=False,
        reverse_values=True,
    )

    assert jax.tree_util.tree_all(
        jax.tree.map(
            jnp.array_equal,
            uncached.replace(scheduler=cached.scheduler),
            cached,
        )
    )
    assert jax.tree_util.tree_all(
        jax.tree.map(
            jnp.array_equal,
            uncached.replace(scheduler=full_index.scheduler),
            full_index,
        )
    )
    assert jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, cached, reversed_cached)
    )
    assert int(cached.retained_interpretation_count) == 2
    assert int(cached.scheduler.completed_branch_count) == 2
    assert int(cached.scheduler.reused_residual_count) == 1
    assert int(cached.scheduler.distinct_guard_reuse_count) == 1
    assert int(cached.scheduler.cache_miss_count) == 1
    assert int(cached.scheduler.cache_fallback_count) == 0
    assert int(full_index.scheduler.cache_fallback_count) == 1
    jax.clear_caches()


def test_selected_solver_counts_exact_search_operations_per_decision() -> None:
    """Selected telemetry counts traversal and physical work where it occurs."""

    table_rows = [1] * len(h_group_manifests.ProgramTable)
    manifest = replace(
        h_group_manifests.generate_capacity_manifest(2),
        compiler=h_group_manifests.CompilerCapacityManifest(
            table_rows=tuple(table_rows)
        ),
    )
    program = h_group_program.empty_constraint_program(manifest)
    decisions = program.decisions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.decisions.valid.at[0].set(True),
        kind=program.decisions.kind.at[0].set(h_group_program.DecisionKind.BRANCH),
        domain_size=program.decisions.domain_size.at[0].set(2),
        domain_mask=program.decisions.domain_mask.at[0].set(jnp.uint32(3)),
    )

    solved = solve_exact_selected_program(
        program.replace(decisions=decisions),
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        selected_action_id=jnp.asarray(0, dtype=jnp.int32),
        enable_relevance_pruning=False,
    )

    assert int(solved.scheduler.choice_attempt_count) == 2
    assert int(solved.scheduler.immediately_inconsistent_choice_count) == 0
    assert int(solved.scheduler.completed_branch_count) == 2
    assert solved.scheduler.search_decision_mask.tolist() == [True]
    assert solved.scheduler.decision_choice_attempt_count.tolist() == [2]
    assert solved.scheduler.decision_feasible_child_count.tolist() == [2]
    assert solved.scheduler.decision_contradictory_child_count.tolist() == [0]
    assert solved.scheduler.decision_completed_residual_count.tolist() == [2]
    assert int(solved.scheduler.semantic_cell_attempt_count) == 1
    assert int(solved.scheduler.semantic_cell_verified_count) == 1
    assert not bool(solved.scheduler.counter_overflow)
    assert not bool(jnp.any(solved.scheduler.decision_counter_overflow))
    jax.clear_caches()


def test_profile_decision_coordinates_follow_guarded_semantic_rows() -> None:
    """Ledger coordinates identify a Decision's card, source, root, and rule."""

    table_rows = [1] * len(h_group_manifests.ProgramTable)
    manifest = replace(
        h_group_manifests.generate_capacity_manifest(2),
        compiler=h_group_manifests.CompilerCapacityManifest(
            table_rows=tuple(table_rows)
        ),
    )
    empty = h_group_program.empty_constraint_program(manifest)
    decisions = empty.decisions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=empty.decisions.valid.at[0].set(True),
        kind=empty.decisions.kind.at[0].set(h_group_program.DecisionKind.BRANCH),
        domain_size=empty.decisions.domain_size.at[0].set(2),
        domain_mask=empty.decisions.domain_mask.at[0].set(jnp.uint32(3)),
        source_id=empty.decisions.source_id.at[0].set(0),
    )
    sources = empty.sources.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=empty.sources.valid.at[0].set(True),
        source_transition_index=empty.sources.source_transition_index.at[0].set(2),
    )
    guards = empty.guards.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=empty.guards.valid.at[0].set(True),
        decision_id=empty.guards.decision_id.at[0].set(0),
    )
    licenses = empty.action_licenses.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=empty.action_licenses.valid.at[0].set(True),
        root_boundary=empty.action_licenses.root_boundary.at[0].set(3),
        classifier_id=empty.action_licenses.classifier_id.at[0].set(2),
        guard_id=empty.action_licenses.guard_id.at[0].set(0),
        physical_predicate_count=(
            empty.action_licenses.physical_predicate_count.at[0].set(1)
        ),
        physical_card_ids=empty.action_licenses.physical_card_ids.at[0, 0].set(4),
    )

    card, source, root, rule = h_group_solver.profile_decision_coordinates(
        empty.replace(
            decisions=decisions,
            sources=sources,
            guards=guards,
            action_licenses=licenses,
        )
    )

    assert card.tolist() == [4]
    assert source.tolist() == [0]
    assert root.tolist() == [3]
    assert rule.tolist() == [2]


def test_completed_index_checks_exact_state_after_hash_collision() -> None:
    """A completed-state hash collision cannot substitute another residual."""

    table_rows = [1] * len(h_group_manifests.ProgramTable)
    table_rows[h_group_manifests.ProgramTable.DECISIONS] = 2
    table_rows[h_group_manifests.ProgramTable.GUARDS] = 4
    table_rows[h_group_manifests.ProgramTable.ACTION_LICENSES] = 4
    manifest = replace(
        h_group_manifests.generate_capacity_manifest(2),
        compiler=h_group_manifests.CompilerCapacityManifest(
            table_rows=tuple(table_rows)
        ),
    )
    program = h_group_program.empty_constraint_program(manifest)
    decisions = program.decisions.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.decisions.valid.at[:2].set(True),
        kind=program.decisions.kind.at[:2].set(h_group_program.DecisionKind.BRANCH),
        domain_size=program.decisions.domain_size.at[:2].set(2),
        domain_mask=program.decisions.domain_mask.at[:2].set(
            jnp.asarray((6, 3), dtype=jnp.uint32)
        ),
    )
    guards = program.guards.replace(
        count=jnp.asarray(4, dtype=jnp.int32),
        valid=program.guards.valid.at[:4].set(True),
        decision_id=program.guards.decision_id.at[:4].set(
            jnp.asarray((0, 0, 1, 1), dtype=jnp.int32)
        ),
        allowed_value_mask=program.guards.allowed_value_mask.at[:4].set(
            jnp.asarray((2, 4, 1, 2), dtype=jnp.uint32)
        ),
    )
    licenses = program.action_licenses.replace(
        count=jnp.asarray(4, dtype=jnp.int32),
        valid=program.action_licenses.valid.at[:4].set(True),
        positive=program.action_licenses.positive.at[:4].set(True),
        action_id=program.action_licenses.action_id.at[:4].set(0),
        classifier_id=program.action_licenses.classifier_id.at[:4].set(
            jnp.arange(4, dtype=jnp.int8)
        ),
        guard_id=program.action_licenses.guard_id.at[:4].set(
            jnp.arange(4, dtype=jnp.int32)
        ),
        kind=program.action_licenses.kind.at[:4].set(
            h_group_program.LicenseKind.FOLLOW
        ),
    )
    program = program.replace(
        decisions=decisions,
        guards=guards,
        action_licenses=licenses,
    )

    uncached = solve_exact_program(
        program,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        enable_relevance_pruning=False,
        merge_cache_capacity=0,
    )
    cached = solve_exact_program(
        program,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        enable_relevance_pruning=False,
        merge_cache_capacity=4,
    )

    # Residuals (2, 2) and (4, 1) have the same shortlist hash under the
    # solver's fixed weights, so four misses prove complete-key comparison.
    assert int(cached.retained_interpretation_count) == 4
    assert int(cached.scheduler.cache_miss_count) == 4
    assert int(cached.scheduler.reused_residual_count) == 0
    assert _unordered_exact_diagnoses(cached.diagnoses) == (
        _unordered_exact_diagnoses(uncached.diagnoses)
    )
    jax.clear_caches()


def test_streamed_aggregation_uses_all_verified_interpretations() -> None:
    """Follow is universal, violation existential, and disagreement is neutral."""

    program = h_group_program.empty_constraint_program(
        h_group_manifests.generate_capacity_manifest(2)
    )
    decisions = program.decisions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.decisions.valid.at[0].set(True),
        kind=program.decisions.kind.at[0].set(h_group_program.DecisionKind.BRANCH),
        domain_size=program.decisions.domain_size.at[0].set(2),
        domain_mask=program.decisions.domain_mask.at[0].set(3),
    )
    guards = program.guards.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.guards.valid.at[:2].set(True),
        decision_id=program.guards.decision_id.at[:2].set(0),
        allowed_value_mask=program.guards.allowed_value_mask.at[:2].set(
            jnp.asarray((1, 2), dtype=jnp.uint32)
        ),
    )
    licenses = program.action_licenses.replace(
        count=jnp.asarray(4, dtype=jnp.int32),
        valid=program.action_licenses.valid.at[:4].set(True),
        positive=program.action_licenses.positive.at[:4].set(True),
        action_id=program.action_licenses.action_id.at[:4].set(
            jnp.asarray((0, 1, 2, 2), dtype=jnp.int32)
        ),
        classifier_id=program.action_licenses.classifier_id.at[:4].set(0),
        guard_id=program.action_licenses.guard_id.at[:4].set(
            jnp.asarray((0, 1, 0, 1), dtype=jnp.int32)
        ),
        kind=program.action_licenses.kind.at[:4].set(
            jnp.asarray(
                (
                    h_group_program.LicenseKind.FOLLOW,
                    h_group_program.LicenseKind.VIOLATION,
                    h_group_program.LicenseKind.FOLLOW,
                    h_group_program.LicenseKind.FOLLOW,
                ),
                dtype=jnp.uint8,
            )
        ),
    )

    result = solve_exact_program(
        program.replace(
            decisions=decisions,
            guards=guards,
            action_licenses=licenses,
        ),
        frame_id=jnp.asarray(0, dtype=jnp.int32),
    )

    assert bool(result.satisfiable)
    assert int(result.retained_interpretation_count) == 2
    assert not bool(result.rule_follow_mask[0, 0])
    assert bool(result.rule_violation_mask[0, 1])
    assert bool(result.rule_follow_mask[0, 2])
    assert not bool(result.final_follow_mask[0])
    assert bool(result.final_violation_mask[1])
    assert bool(result.final_follow_mask[2])
    jax.clear_caches()


def test_final_follow_is_universal_across_diagnoses_not_rule_rows() -> None:
    """Different rules may establish the same final Follow in every diagnosis."""

    program = h_group_program.empty_constraint_program(
        h_group_manifests.generate_capacity_manifest(2)
    )
    decisions = program.decisions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.decisions.valid.at[0].set(True),
        kind=program.decisions.kind.at[0].set(h_group_program.DecisionKind.BRANCH),
        domain_size=program.decisions.domain_size.at[0].set(2),
        domain_mask=program.decisions.domain_mask.at[0].set(3),
    )
    guards = program.guards.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.guards.valid.at[:2].set(True),
        decision_id=program.guards.decision_id.at[:2].set(0),
        allowed_value_mask=program.guards.allowed_value_mask.at[:2].set(
            jnp.asarray((1, 2), dtype=jnp.uint32)
        ),
    )
    licenses = program.action_licenses.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.action_licenses.valid.at[:2].set(True),
        positive=program.action_licenses.positive.at[:2].set(True),
        action_id=program.action_licenses.action_id.at[:2].set(0),
        classifier_id=program.action_licenses.classifier_id.at[:2].set(
            jnp.asarray((0, 1), dtype=jnp.int8)
        ),
        guard_id=program.action_licenses.guard_id.at[:2].set(
            jnp.asarray((0, 1), dtype=jnp.int32)
        ),
        kind=program.action_licenses.kind.at[:2].set(
            h_group_program.LicenseKind.FOLLOW
        ),
    )

    result = solve_exact_program(
        program.replace(
            decisions=decisions,
            guards=guards,
            action_licenses=licenses,
        ),
        frame_id=jnp.asarray(0, dtype=jnp.int32),
    )

    assert int(result.diagnoses.count) == 2
    assert not bool(jnp.any(result.rule_follow_mask[:, 0]))
    assert bool(result.final_follow_mask[0])
    assert not bool(result.final_violation_mask[0])
    jax.clear_caches()


def test_compiler_output_declarations_define_distinct_application_fields() -> None:
    """Named applications remain distinct when source and physics are shared."""

    table_rows = [1] * len(h_group_manifests.ProgramTable)
    table_rows[h_group_manifests.ProgramTable.OUTPUT_CONTRIBUTIONS] = 2
    manifest = replace(
        h_group_manifests.generate_capacity_manifest(2),
        compiler=h_group_manifests.CompilerCapacityManifest(
            table_rows=tuple(table_rows)
        ),
    )
    program = h_group_program.empty_constraint_program(manifest)
    sources = program.sources.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.sources.valid.at[0].set(True),
        literal=program.sources.literal.at[0].set(True),
        source_transition_index=program.sources.source_transition_index.at[0].set(4),
        available_from_boundary=program.sources.available_from_boundary.at[0].set(0),
    )
    outputs = program.output_contributions.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.output_contributions.valid.at[:2].set(True),
        positive=program.output_contributions.positive.at[:2].set(True),
        kind=program.output_contributions.kind.at[:2].set(
            h_group_program.OutputKind.FOCUSED_MEANING
        ),
        target_index=program.output_contributions.target_index.at[:2].set(
            jnp.asarray((0, 1), dtype=jnp.int32)
        ),
        auxiliary_index=program.output_contributions.auxiliary_index.at[:2].set(0),
        source_id=program.output_contributions.source_id.at[:2].set(0),
        application_rule_id=(
            program.output_contributions.application_rule_id.at[:2].set(
                jnp.asarray((11, 12), dtype=jnp.int16)
            )
        ),
        application_meaning_id=(
            program.output_contributions.application_meaning_id.at[:2].set(
                jnp.asarray((21, 22), dtype=jnp.int16)
            )
        ),
        application_subject_kind=(
            program.output_contributions.application_subject_kind.at[:2].set(
                jnp.asarray((1, 2), dtype=jnp.uint8)
            )
        ),
        application_subject_id=(
            program.output_contributions.application_subject_id.at[:2].set(
                jnp.asarray((31, 32), dtype=jnp.int16)
            )
        ),
    )
    program = program.replace(sources=sources, output_contributions=outputs)

    result = solve_exact_program(
        program,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
    )

    assert int(result.diagnoses.count) == 1
    assert result.diagnoses.application_active[0, :2].tolist() == [True, True]
    assert program.output_contributions.application_rule_id[:2].tolist() == [11, 12]
    assert program.output_contributions.application_meaning_id[:2].tolist() == [
        21,
        22,
    ]
    assert program.output_contributions.application_subject_kind[:2].tolist() == [
        1,
        2,
    ]
    assert program.output_contributions.application_subject_id[:2].tolist() == [
        31,
        32,
    ]
    assert not hasattr(
        program.output_contributions,
        "generic_source_application",
    )
    jax.clear_caches()


def _correlated_three_value_program(*, table_rows: tuple[int, ...] | None = None):
    """Build two semantic signatures across three exact physical residuals."""

    manifest = h_group_manifests.generate_capacity_manifest(2)
    if table_rows is not None:
        manifest = replace(
            manifest,
            compiler=h_group_manifests.CompilerCapacityManifest(table_rows=table_rows),
        )
    program = h_group_program.empty_constraint_program(manifest)
    decisions = program.decisions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.decisions.valid.at[0].set(True),
        kind=program.decisions.kind.at[0].set(h_group_program.DecisionKind.BRANCH),
        domain_size=program.decisions.domain_size.at[0].set(3),
        domain_mask=program.decisions.domain_mask.at[0].set(7),
    )
    guards = program.guards.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.guards.valid.at[:2].set(True),
        decision_id=program.guards.decision_id.at[:2].set(0),
        allowed_value_mask=program.guards.allowed_value_mask.at[:2].set(
            jnp.asarray((3, 4), dtype=jnp.uint32)
        ),
    )
    licenses = program.action_licenses.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.action_licenses.valid.at[:2].set(True),
        positive=program.action_licenses.positive.at[:2].set(True),
        action_id=program.action_licenses.action_id.at[:2].set(0),
        classifier_id=program.action_licenses.classifier_id.at[:2].set(0),
        guard_id=program.action_licenses.guard_id.at[:2].set(
            jnp.asarray((0, 1), dtype=jnp.int32)
        ),
        kind=program.action_licenses.kind.at[:2].set(
            jnp.asarray(
                (
                    h_group_program.LicenseKind.FOLLOW,
                    h_group_program.LicenseKind.VIOLATION,
                ),
                dtype=jnp.uint8,
            )
        ),
    )
    return program.replace(
        decisions=decisions,
        guards=guards,
        action_licenses=licenses,
    )


def _mixed_physical_predicate_program(
    *,
    reverse_query_rows: bool,
) -> h_group_program.GuardedTemporalConstraintProgram:
    """Build one genuine five-card conjunctive physical-predicate program."""

    table_rows = [1] * len(h_group_manifests.ProgramTable)
    table_rows[h_group_manifests.ProgramTable.DECISIONS] = 3
    table_rows[h_group_manifests.ProgramTable.GUARDS] = 1
    table_rows[h_group_manifests.ProgramTable.KNOWLEDGE_FRAMES] = 1
    table_rows[h_group_manifests.ProgramTable.IDENTITY_RESTRICTIONS] = 5
    table_rows[h_group_manifests.ProgramTable.KNOWLEDGE_QUERIES] = 2
    table_rows[h_group_manifests.ProgramTable.ACTION_LICENSES] = 2
    manifest = replace(
        h_group_manifests.generate_capacity_manifest(2),
        compiler=h_group_manifests.CompilerCapacityManifest(
            table_rows=tuple(table_rows)
        ),
    )
    compiled = h_group_program.empty_constraint_program(manifest)
    decisions = compiled.decisions.replace(
        count=jnp.asarray(3, dtype=jnp.int32),
        valid=compiled.decisions.valid.at[:3].set(True),
        kind=compiled.decisions.kind.at[:3].set(h_group_program.DecisionKind.BRANCH),
        domain_size=compiled.decisions.domain_size.at[:3].set(2),
        domain_mask=compiled.decisions.domain_mask.at[:3].set(3),
    )
    guards = compiled.guards.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=compiled.guards.valid.at[0].set(True),
        decision_id=compiled.guards.decision_id.at[0].set(0),
        allowed_value_mask=compiled.guards.allowed_value_mask.at[0].set(2),
    )
    frames = compiled.knowledge_frames.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=compiled.knowledge_frames.valid.at[0].set(True),
        kind=compiled.knowledge_frames.kind.at[0].set(
            h_group_program.KnowledgeFrameKind.ONTIC
        ),
        boundary=compiled.knowledge_frames.boundary.at[0].set(0),
        observer_player=compiled.knowledge_frames.observer_player.at[0].set(0),
    )
    restrictions = compiled.identity_restrictions.replace(
        count=jnp.asarray(5, dtype=jnp.int32),
        valid=compiled.identity_restrictions.valid.at[:5].set(True),
        frame_id=compiled.identity_restrictions.frame_id.at[:5].set(0),
        card_id=compiled.identity_restrictions.card_id.at[:5].set(
            jnp.arange(5, dtype=jnp.int32)
        ),
        allowed_identity_mask=(
            compiled.identity_restrictions.allowed_identity_mask.at[:5].set(
                jnp.asarray((3, 7, 1, 1, 2), dtype=jnp.uint32)
            )
        ),
    )
    query_rows = (
        (
            h_group_program.KnowledgeQueryKind.POSSIBLE,
            1,
            1,
        ),
        (
            h_group_program.KnowledgeQueryKind.KNOWN,
            2,
            1,
        ),
    )
    if reverse_query_rows:
        query_rows = tuple(reversed(query_rows))
    queries = compiled.knowledge_queries.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=compiled.knowledge_queries.valid.at[:2].set(True),
        kind=compiled.knowledge_queries.kind.at[:2].set(
            jnp.asarray([row[0] for row in query_rows], dtype=jnp.uint8)
        ),
        frame_id=compiled.knowledge_queries.frame_id.at[:2].set(0),
        card_id=compiled.knowledge_queries.card_id.at[:2].set(0),
        result_decision_id=compiled.knowledge_queries.result_decision_id.at[:2].set(
            jnp.asarray([row[1] for row in query_rows], dtype=jnp.int32)
        ),
        identity_mask=compiled.knowledge_queries.identity_mask.at[:2].set(
            jnp.asarray([row[2] for row in query_rows], dtype=jnp.uint32)
        ),
    )
    licenses = compiled.action_licenses.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=compiled.action_licenses.valid.at[:2].set(True),
        positive=compiled.action_licenses.positive.at[:2].set(True),
        root_boundary=compiled.action_licenses.root_boundary.at[:2].set(0),
        action_id=compiled.action_licenses.action_id.at[:2].set(0),
        classifier_id=compiled.action_licenses.classifier_id.at[:2].set(0),
        guard_id=compiled.action_licenses.guard_id.at[:2].set(0),
        physical_predicate_count=(
            compiled.action_licenses.physical_predicate_count.at[:2].set(5)
        ),
        physical_card_ids=compiled.action_licenses.physical_card_ids.at[:2].set(
            jnp.broadcast_to(jnp.arange(5, dtype=jnp.int32), (2, 5))
        ),
        physical_identity_masks=(
            compiled.action_licenses.physical_identity_masks.at[:2].set(
                jnp.asarray(
                    (
                        (1, 3, 1, 1, 2),
                        (2, 3, 1, 1, 2),
                    ),
                    dtype=jnp.uint32,
                )
            )
        ),
        kind=compiled.action_licenses.kind.at[:2].set(
            jnp.asarray(
                (
                    h_group_program.LicenseKind.FOLLOW,
                    h_group_program.LicenseKind.VIOLATION,
                ),
                dtype=jnp.uint8,
            )
        ),
    )
    result = compiled.replace(
        decisions=decisions,
        guards=guards,
        knowledge_frames=frames,
        identity_restrictions=restrictions,
        knowledge_queries=queries,
        action_licenses=licenses,
    )
    h_group_program.validate_constraint_program(result, manifest)
    return result


def _bounded_joint_assignments(
    compiled: h_group_program.GuardedTemporalConstraintProgram,
    state,
    solution,
) -> list[tuple[int, ...]]:
    """Return every verified assignment for one deliberately tiny frame."""

    host_solution = jax.device_get(solution)
    cards = [
        card_id for card_id, valid in enumerate(host_solution.card_valid) if bool(valid)
    ]
    identity_domains = [
        [
            identity
            for identity in range(25)
            if int(host_solution.identity_domains[card_id]) & (1 << identity)
        ]
        for card_id in cards
    ]
    verified: list[tuple[int, ...]] = []
    for identities in product(*identity_domains):
        candidate = [-1] * MAX_CARDS
        for card_id, identity in zip(cards, identities, strict=True):
            candidate[card_id] = identity
        if _oracle_assignment_holds(compiled, state, candidate):
            verified.append(tuple(candidate))
    return verified


def _oracle_assignment_holds(
    compiled: h_group_program.GuardedTemporalConstraintProgram,
    state,
    assignment: list[int],
) -> bool:
    """Check one tiny physical world directly from compiler-owned statements."""

    program = jax.device_get(compiled)
    host_state = jax.device_get(state)

    def guard_holds(guard_id: int) -> bool:
        return guard_id < 0 or int(host_state.guard_status[guard_id]) == int(
            GuardStatus.TRUE
        )

    frame_id = 0
    frame_boundary = int(program.knowledge_frames.boundary[frame_id])

    def source_holds(source_id: int) -> bool:
        return source_id < 0 or (
            bool(program.sources.valid[source_id])
            and int(program.sources.available_from_boundary[source_id])
            <= frame_boundary
        )

    def evidence_holds(evidence_id: int) -> bool:
        if evidence_id < 0:
            return True
        evidence = program.evidence_availability
        return (
            bool(evidence.valid[evidence_id])
            and bool(evidence.available[evidence_id])
            and int(evidence.frame_id[evidence_id]) == frame_id
            and guard_holds(int(evidence.guard_id[evidence_id]))
            and source_holds(int(evidence.source_id[evidence_id]))
        )

    provenance_holds: list[bool] = [False] * len(program.provenance.valid)
    for row_id in range(int(program.provenance.count)):
        parents = program.provenance.parent_ids[row_id]
        provenance_holds[row_id] = (
            bool(program.provenance.valid[row_id])
            and int(program.provenance.boundary[row_id]) <= frame_boundary
            and all(
                provenance_holds[int(parents[parent])]
                for parent in range(int(program.provenance.parent_count[row_id]))
            )
            and guard_holds(int(program.provenance.guard_id[row_id]))
            and source_holds(int(program.provenance.source_id[row_id]))
            and evidence_holds(int(program.provenance.evidence_id[row_id]))
        )

    restrictions = program.identity_restrictions
    valid_cards: set[int] = set()
    for row_id in range(int(restrictions.count)):
        if not bool(restrictions.valid[row_id]):
            continue
        if int(restrictions.frame_id[row_id]) != frame_id:
            continue
        if not guard_holds(int(restrictions.guard_id[row_id])):
            continue
        if not source_holds(int(restrictions.source_id[row_id])):
            continue
        if not evidence_holds(int(restrictions.evidence_id[row_id])):
            continue
        card_id = int(restrictions.card_id[row_id])
        identity = assignment[card_id]
        valid_cards.add(card_id)
        if identity < 0 or not (
            (1 << identity) & int(restrictions.allowed_identity_mask[row_id])
        ):
            return False

    copy_counts = [0] * len(STANDARD_IDENTITY_COPY_COUNTS)
    for card_id in valid_cards:
        copy_counts[assignment[card_id]] += 1
    if any(
        actual > limit
        for actual, limit in zip(
            copy_counts,
            STANDARD_IDENTITY_COPY_COUNTS,
            strict=True,
        )
    ):
        return False

    relation_specs = (
        (
            program.play_connections,
            "focus_card_id",
            "focus_identity_mask",
            "identity_decision_id",
            None,
        ),
        (
            program.play_prerequisites,
            "card_id",
            "identity_mask",
            "identity_decision_id",
            None,
        ),
        (
            program.witnesses,
            "card_id",
            "identity_mask",
            "identity_decision_id",
            "provenance_id",
        ),
    )
    for (
        table,
        card_field,
        mask_field,
        decision_field,
        provenance_field,
    ) in relation_specs:
        for row_id in range(int(table.count)):
            if not bool(table.valid[row_id]):
                continue
            if not guard_holds(int(table.guard_id[row_id])):
                continue
            if not source_holds(int(table.source_id[row_id])):
                continue
            card_id = int(getattr(table, card_field)[row_id])
            if card_id not in valid_cards:
                continue
            if provenance_field is not None:
                provenance_id = int(getattr(table, provenance_field)[row_id])
                if provenance_id >= 0 and not provenance_holds[provenance_id]:
                    continue
            decision_id = int(getattr(table, decision_field)[row_id])
            allowed_mask = int(getattr(table, mask_field)[row_id])
            if decision_id >= 0:
                allowed_mask &= int(host_state.decision_domains[decision_id])
            identity = assignment[card_id]
            if identity < 0 or not ((1 << identity) & allowed_mask):
                return False

    cardinalities = program.cardinalities
    for row_id in range(int(cardinalities.count)):
        if not bool(cardinalities.valid[row_id]):
            continue
        if int(cardinalities.frame_id[row_id]) != frame_id:
            continue
        if not guard_holds(int(cardinalities.guard_id[row_id])):
            continue
        if not source_holds(int(cardinalities.source_id[row_id])):
            continue
        count = sum(
            bool(
                (1 << assignment[int(cardinalities.member_card_ids[row_id, member])])
                & int(cardinalities.identity_mask[row_id])
            )
            for member in range(int(cardinalities.member_count[row_id]))
        )
        if not (
            int(cardinalities.minimum_count[row_id])
            <= count
            <= int(cardinalities.maximum_count[row_id])
        ):
            return False
    return bool(host_state.consistent)


def _has_bounded_joint_witness(
    compiled: h_group_program.GuardedTemporalConstraintProgram,
    state,
    solution,
) -> bool:
    """Return whether the bounded exhaustive oracle finds a joint witness."""

    return bool(_bounded_joint_assignments(compiled, state, solution))


def _separate_assumption_refutation_signatures(
    compiled: h_group_program.GuardedTemporalConstraintProgram,
) -> set[tuple[bool, bool, bool, bool]]:
    """Evaluate compiler predicates with a private two-sided reference adapter."""

    signatures: set[tuple[bool, bool, bool, bool]] = set()
    licenses = jax.device_get(compiled.action_licenses)
    valid_rows = [
        row_id
        for row_id in range(int(licenses.count))
        if bool(licenses.valid[row_id]) and int(licenses.action_id[row_id]) == 0
    ]
    predicates = {
        (
            int(licenses.physical_card_ids[row_id, predicate_id]),
            int(licenses.physical_identity_masks[row_id, predicate_id]),
        )
        for row_id in valid_rows
        for predicate_id in range(int(licenses.physical_predicate_count[row_id]))
    }

    for branch_domain in (1, 2):
        state = narrow_decision(
            initialize_solver_state(compiled),
            compiled,
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(branch_domain, dtype=jnp.uint32),
        )
        state = solve_knowledge_queries(compiled, state)
        base = solve_knowledge_frame(
            compiled,
            jnp.asarray(0, dtype=jnp.int32),
            state,
        )
        base_domains = jax.device_get(base.identity_domains)
        assignments = _bounded_joint_assignments(compiled, state, base)

        # This is the deliberately separate assumption/refutation reference
        # permitted by PRD #157. Both sides are solved from the compiler's own
        # physical predicates, never from a duplicated convention rule.
        for card_id, predicate in predicates:
            base_domain = int(base_domains[card_id])
            assumed = solve_knowledge_frame(
                compiled,
                jnp.asarray(0, dtype=jnp.int32),
                state,
                assumed_card_id=jnp.asarray(card_id, dtype=jnp.int32),
                assumed_identity_mask=jnp.asarray(predicate, dtype=jnp.uint32),
            )
            refuted = solve_knowledge_frame(
                compiled,
                jnp.asarray(0, dtype=jnp.int32),
                state,
                assumed_card_id=jnp.asarray(card_id, dtype=jnp.int32),
                assumed_identity_mask=jnp.asarray(
                    base_domain & ~predicate,
                    dtype=jnp.uint32,
                ),
            )
            expected_assumed = any(
                (1 << assignment[card_id]) & predicate for assignment in assignments
            )
            expected_refuted = any(
                not ((1 << assignment[card_id]) & predicate)
                for assignment in assignments
            )
            assert (
                _has_bounded_joint_witness(compiled, state, assumed) == expected_assumed
            )
            assert (
                _has_bounded_joint_witness(compiled, state, refuted) == expected_refuted
            )

        for assignment in assignments:
            follow = False
            violation = False
            for row_id in valid_rows:
                guard_id = int(licenses.guard_id[row_id])
                guard_active = guard_id < 0 or (
                    int(state.guard_status[guard_id]) == int(GuardStatus.TRUE)
                )
                predicate_count = int(licenses.physical_predicate_count[row_id])
                physical_active = all(
                    (
                        (
                            1
                            << assignment[
                                int(licenses.physical_card_ids[row_id, predicate_id])
                            ]
                        )
                        & int(licenses.physical_identity_masks[row_id, predicate_id])
                    )
                    != 0
                    for predicate_id in range(predicate_count)
                )
                if not guard_active or not physical_active:
                    continue
                if int(licenses.kind[row_id]) == int(
                    h_group_program.LicenseKind.FOLLOW
                ):
                    follow = bool(licenses.positive[row_id])
                elif int(licenses.kind[row_id]) == int(
                    h_group_program.LicenseKind.VIOLATION
                ):
                    violation = bool(licenses.positive[row_id])
            final_violation = violation
            final_follow = follow and not final_violation
            signatures.add((follow, violation, final_follow, final_violation))
    return signatures


def test_branch_and_propagate_witness_matches_bounded_exhaustive_oracle() -> None:
    """Exact witness search matches brute force across every physical row family."""

    restriction_only = _three_card_program()
    relations = restriction_only.play_connections.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=restriction_only.play_connections.valid.at[0].set(True),
        focus_card_id=restriction_only.play_connections.focus_card_id.at[0].set(1),
        focus_identity_mask=(
            restriction_only.play_connections.focus_identity_mask.at[0].set(1)
        ),
    )
    restriction_and_relation = restriction_only.replace(play_connections=relations)

    pairwise_xor = _three_card_program()
    xor_restrictions = pairwise_xor.identity_restrictions.replace(
        allowed_identity_mask=(
            pairwise_xor.identity_restrictions.allowed_identity_mask.at[:3].set(3)
        )
    )
    xor_cardinalities = pairwise_xor.cardinalities.replace(
        count=jnp.asarray(3, dtype=jnp.int32),
        valid=pairwise_xor.cardinalities.valid.at[:3].set(True),
        frame_id=pairwise_xor.cardinalities.frame_id.at[:3].set(0),
        member_count=pairwise_xor.cardinalities.member_count.at[:3].set(2),
        member_card_ids=pairwise_xor.cardinalities.member_card_ids.at[:3, :2].set(
            jnp.asarray(((0, 1), (1, 2), (0, 2)), dtype=jnp.int32)
        ),
        minimum_count=pairwise_xor.cardinalities.minimum_count.at[:3].set(1),
        maximum_count=pairwise_xor.cardinalities.maximum_count.at[:3].set(1),
        identity_mask=pairwise_xor.cardinalities.identity_mask.at[:3].set(1),
    )
    jointly_impossible = pairwise_xor.replace(
        identity_restrictions=xor_restrictions,
        cardinalities=xor_cardinalities,
    )

    backtracking = _three_card_program()
    backtracking_restrictions = backtracking.identity_restrictions.replace(
        allowed_identity_mask=(
            backtracking.identity_restrictions.allowed_identity_mask.at[:3].set(3)
        )
    )
    backtracking_cardinalities = backtracking.cardinalities.replace(
        count=jnp.asarray(3, dtype=jnp.int32),
        valid=backtracking.cardinalities.valid.at[:3].set(True),
        frame_id=backtracking.cardinalities.frame_id.at[:3].set(0),
        member_count=backtracking.cardinalities.member_count.at[:3].set(2),
        member_card_ids=backtracking.cardinalities.member_card_ids.at[:3, :2].set(
            jnp.asarray(((0, 1), (1, 2), (0, 2)), dtype=jnp.int32)
        ),
        minimum_count=backtracking.cardinalities.minimum_count.at[:3].set(
            jnp.asarray((1, 1, 0), dtype=jnp.uint8)
        ),
        maximum_count=backtracking.cardinalities.maximum_count.at[:3].set(1),
        identity_mask=backtracking.cardinalities.identity_mask.at[:3].set(1),
    )
    first_choice_rejected = backtracking.replace(
        identity_restrictions=backtracking_restrictions,
        cardinalities=backtracking_cardinalities,
    )

    for case_name, compiled, expected in (
        ("restriction-only", restriction_only, True),
        ("typed-relation", restriction_and_relation, True),
        # Card 0's lowest bit makes Cards 0 and 2 jointly exceed the third
        # upper bound; the sibling bit is feasible, so success proves that the
        # parent cursor survives rejection and is revisited exactly once.
        ("backtracking", first_choice_rejected, True),
        ("jointly-impossible", jointly_impossible, False),
    ):
        state = initialize_solver_state(compiled)
        solution = solve_knowledge_frame(
            compiled,
            jnp.asarray(0, dtype=jnp.int32),
            state,
        )
        branch_and_propagate = bool(
            _has_verified_frame_candidate(
                compiled,
                jnp.asarray(0, dtype=jnp.int32),
                state,
                solution,
            )
        )
        exhaustive = _has_bounded_joint_witness(compiled, state, solution)

        assert branch_and_propagate == exhaustive == expected, (
            case_name,
            branch_and_propagate,
            exhaustive,
            expected,
            solution.identity_domains[:3].tolist(),
        )


def test_runtime_jaxprs_exclude_complete_assignment_leaf_enumeration() -> None:
    """Full, selected, and multi-root traces use propagated witness search."""

    jax.clear_caches()
    compiled = _mixed_physical_predicate_program(reverse_query_rows=False)
    root_valid = jnp.asarray((True,), dtype=jnp.bool_)
    root_boundary = jnp.asarray((0,), dtype=jnp.int16)
    root_actor = jnp.asarray((0,), dtype=jnp.int8)
    root_legal = jnp.zeros((1, MAX_ACTIONS), dtype=jnp.bool_).at[0, 0].set(True)
    root_sources = jnp.zeros((1, MAX_TRANSITIONS), dtype=jnp.bool_)
    disabled_sources = jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.bool_)

    # The JAXPR carry shape directly proves that no complete-assignment cursor
    # was retained in any runtime executable.
    full_jaxpr = jax.make_jaxpr(
        lambda value: _solve_exact_program(
            value,
            frame_id=jnp.asarray(0, dtype=jnp.int32),
        )
    )(compiled)
    selected_jaxpr = jax.make_jaxpr(
        lambda value: h_group_solver._enumerate_selected_program(
            value,
            frame_id=jnp.asarray(0, dtype=jnp.int32),
            selected_action_id=jnp.asarray(0, dtype=jnp.int32),
            reverse_values=False,
            most_constrained_first=True,
            enable_relevance_pruning=True,
            active_work_window=1,
        )
    )(compiled)
    multi_root_jaxpr = jax.make_jaxpr(
        lambda value: h_group_solver._enumerate_multi_root_program(
            value,
            outer_observer=jnp.asarray(0, dtype=jnp.int8),
            root_valid=root_valid,
            root_boundary=root_boundary,
            root_actor=root_actor,
            root_legal_action_mask=root_legal,
            root_source_transition_mask=root_sources,
            disabled_source_transitions=disabled_sources,
            reverse_values=False,
            most_constrained_first=True,
            enable_relevance_pruning=True,
            active_work_window=1,
        )
    )(compiled)

    def nested_equations(value):
        """Yield equations from every nested JAXPR parameter."""

        if hasattr(value, "jaxpr"):
            yield from nested_equations(value.jaxpr)
            return
        if hasattr(value, "eqns"):
            for equation in value.eqns:
                yield equation
                yield from nested_equations(equation.params)
            return
        if isinstance(value, dict):
            for nested in value.values():
                yield from nested_equations(nested)
            return
        if isinstance(value, (tuple, list)):
            for nested in value:
                yield from nested_equations(nested)

    for trace_name, trace in (
        ("full", full_jaxpr),
        ("selected", selected_jaxpr),
        ("multi-root", multi_root_jaxpr),
    ):
        for equation in nested_equations(trace):
            if equation.primitive.name != "while":
                continue
            constant_count = int(equation.params.get("body_nconsts", 0)) + int(
                equation.params.get("cond_nconsts", 0)
            )
            carry = equation.invars[constant_count:]
            int8_card_vectors = [
                variable
                for variable in carry
                if getattr(variable.aval, "shape", None) == (MAX_CARDS,)
                and getattr(variable.aval, "dtype", None) == jnp.dtype(jnp.int8)
            ]
            assert len(int8_card_vectors) < 2, (
                trace_name,
                "complete-assignment cursor loop re-entered the runtime trace",
            )
    jax.clear_caches()


@pytest.mark.parametrize("reverse_query_rows", (False, True))
def test_fused_physical_diagnoses_match_separate_two_sided_reference(
    reverse_query_rows: bool,
) -> None:
    """Fused full/selected results equal a private assumption/refutation oracle."""

    compiled = _mixed_physical_predicate_program(reverse_query_rows=reverse_query_rows)
    licenses = compiled.action_licenses
    assert licenses.physical_predicate_count[:2].tolist() == [5, 5]
    all_true_domains = (
        jnp.zeros((MAX_CARDS,), dtype=jnp.uint32)
        .at[:5]
        .set(jnp.asarray((1, 2, 1, 1, 2), dtype=jnp.uint32))
    )
    one_false_domains = all_true_domains.at[1].set(4)
    assert h_group_solver._physical_predicate_conjunction_holds(
        licenses.physical_predicate_count[:2],
        licenses.physical_card_ids[:2],
        licenses.physical_identity_masks[:2],
        all_true_domains,
    ).tolist() == [True, False]
    assert h_group_solver._physical_predicate_conjunction_holds(
        licenses.physical_predicate_count[:2],
        licenses.physical_card_ids[:2],
        licenses.physical_identity_masks[:2],
        one_false_domains,
    ).tolist() == [False, False]
    semantic_program = h_group_solver._compile_exact_semantic_program(compiled)
    assert int(semantic_program.count) == 10

    separate = _separate_assumption_refutation_signatures(compiled)
    forward = solve_exact_program(
        compiled,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
    )
    reverse = solve_exact_program(
        compiled,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        reverse_values=True,
    )
    selected = solve_exact_selected_program(
        compiled,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        selected_action_id=jnp.asarray(0, dtype=jnp.int32),
    )

    fused_signatures = {
        (
            bool(forward.diagnoses.rule_follow_mask[row_id, 0, 0]),
            bool(forward.diagnoses.rule_violation_mask[row_id, 0, 0]),
            bool(forward.diagnoses.final_follow_mask[row_id, 0]),
            bool(forward.diagnoses.final_violation_mask[row_id, 0]),
        )
        for row_id in range(int(forward.diagnoses.count))
    }
    assert fused_signatures == separate
    assert fused_signatures == {
        (False, False, False, False),
        (True, False, True, False),
        (False, True, False, True),
    }
    assert _unordered_exact_diagnoses(forward.diagnoses) == (
        _unordered_exact_diagnoses(reverse.diagnoses)
    )

    expected_follow = all(row[0] for row in separate)
    expected_violation = any(row[1] for row in separate)
    expected_universal_violation = all(row[1] for row in separate)
    expected_final_follow = all(row[2] for row in separate)
    expected_final_violation = any(row[3] for row in separate)
    expected_universal_final_violation = all(row[3] for row in separate)
    assert bool(forward.rule_follow_mask[0, 0]) == expected_follow
    assert bool(forward.rule_violation_mask[0, 0]) == expected_violation
    assert bool(forward.final_follow_mask[0]) == expected_final_follow
    assert bool(forward.final_violation_mask[0]) == expected_final_violation
    assert bool(selected.rule_follow_mask[0]) == expected_follow
    assert bool(selected.rule_violation_mask[0]) == expected_violation
    assert bool(selected.universal_rule_violation_mask[0]) == (
        expected_universal_violation
    )
    assert bool(selected.final_follow) == expected_final_follow
    assert bool(selected.final_violation) == expected_final_violation
    assert bool(selected.universal_final_violation) == (
        expected_universal_final_violation
    )

    follow_row = int(jnp.argmax(forward.diagnoses.rule_follow_mask[:, 0, 0]))
    violation_row = int(jnp.argmax(forward.diagnoses.rule_violation_mask[:, 0, 0]))
    assert int(forward.diagnoses.signature_hash[follow_row]) == int(
        forward.diagnoses.signature_hash[violation_row]
    )
    jax.clear_caches()


def _signed_physical_predicate_set_program(
) -> h_group_program.GuardedTemporalConstraintProgram:
    """Build one exact program whose license is guarded by an XOR DNF."""

    table_rows = [1] * len(h_group_manifests.ProgramTable)
    table_rows[h_group_manifests.ProgramTable.KNOWLEDGE_FRAMES] = 1
    table_rows[h_group_manifests.ProgramTable.IDENTITY_RESTRICTIONS] = 2
    table_rows[h_group_manifests.ProgramTable.ACTION_LICENSES] = 2
    table_rows[h_group_manifests.ProgramTable.OUTPUT_CONTRIBUTIONS] = 1
    table_rows[h_group_manifests.ProgramTable.PHYSICAL_PREDICATE_SETS] = 1
    manifest = replace(
        h_group_manifests.generate_capacity_manifest(2),
        compiler=h_group_manifests.CompilerCapacityManifest(
            table_rows=tuple(table_rows)
        ),
    )
    program = h_group_program.empty_constraint_program(manifest)
    frames = program.knowledge_frames.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.knowledge_frames.valid.at[0].set(True),
        kind=program.knowledge_frames.kind.at[0].set(
            h_group_program.KnowledgeFrameKind.ONTIC
        ),
        boundary=program.knowledge_frames.boundary.at[0].set(0),
        observer_player=program.knowledge_frames.observer_player.at[0].set(0),
    )
    restrictions = program.identity_restrictions.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.identity_restrictions.valid.at[:2].set(True),
        frame_id=program.identity_restrictions.frame_id.at[:2].set(0),
        card_id=program.identity_restrictions.card_id.at[:2].set(
            jnp.asarray((0, 1), dtype=jnp.int32)
        ),
        allowed_identity_mask=(
            program.identity_restrictions.allowed_identity_mask.at[:2].set(
                jnp.uint32(3)
            )
        ),
    )
    predicates = program.physical_predicate_sets.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.physical_predicate_sets.valid.at[0].set(True),
        clause_count=program.physical_predicate_sets.clause_count.at[0].set(2),
        atom_count=program.physical_predicate_sets.atom_count.at[0, :2].set(2),
        physical_card_ids=(
            program.physical_predicate_sets.physical_card_ids
            .at[0, 0, :2]
            .set(jnp.asarray((0, 1), dtype=jnp.int32))
            .at[0, 1, :2]
            .set(jnp.asarray((0, 1), dtype=jnp.int32))
        ),
        identity_masks=(
            program.physical_predicate_sets.identity_masks.at[0, :2, :2].set(
                jnp.uint32(1)
            )
        ),
        polarity=(
            program.physical_predicate_sets.polarity
            .at[0, 0, :2]
            .set(
                jnp.asarray(
                    (
                        h_group_program.PhysicalPredicatePolarity.MATCH,
                        h_group_program.PhysicalPredicatePolarity.EXCLUDE,
                    ),
                    dtype=jnp.uint8,
                )
            )
            .at[0, 1, :2]
            .set(
                jnp.asarray(
                    (
                        h_group_program.PhysicalPredicatePolarity.EXCLUDE,
                        h_group_program.PhysicalPredicatePolarity.MATCH,
                    ),
                    dtype=jnp.uint8,
                )
            )
        ),
    )
    licenses = program.action_licenses.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.action_licenses.valid.at[:2].set(True),
        positive=program.action_licenses.positive.at[:2].set(True),
        root_boundary=program.action_licenses.root_boundary.at[:2].set(0),
        action_id=program.action_licenses.action_id.at[:2].set(0),
        classifier_id=program.action_licenses.classifier_id.at[:2].set(0),
        physical_predicate_set_count=(
            program.action_licenses.physical_predicate_set_count.at[:2].set(1)
        ),
        physical_predicate_set_ids=(
            program.action_licenses.physical_predicate_set_ids.at[:2, 0].set(0)
        ),
        physical_predicate_set_expected=(
            program.action_licenses.physical_predicate_set_expected.at[:2, 0].set(
                jnp.asarray((True, False))
            )
        ),
        kind=program.action_licenses.kind.at[:2].set(
            jnp.asarray(
                (
                    h_group_program.LicenseKind.FOLLOW,
                    h_group_program.LicenseKind.VIOLATION,
                ),
                dtype=jnp.uint8,
            )
        ),
    )
    outputs = program.output_contributions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.output_contributions.valid.at[0].set(True),
        positive=program.output_contributions.positive.at[0].set(True),
        kind=program.output_contributions.kind.at[0].set(
            h_group_program.OutputKind.SEMANTIC_EVIDENCE
        ),
        target_index=program.output_contributions.target_index.at[0].set(0),
        auxiliary_index=program.output_contributions.auxiliary_index.at[0].set(0),
        identity_mask=program.output_contributions.identity_mask.at[0].set(1),
        physical_predicate_set_count=(
            program.output_contributions.physical_predicate_set_count.at[0].set(1)
        ),
        physical_predicate_set_ids=(
            program.output_contributions.physical_predicate_set_ids.at[0, 0].set(0)
        ),
    )
    return program.replace(
        knowledge_frames=frames,
        identity_restrictions=restrictions,
        physical_predicate_sets=predicates,
        action_licenses=licenses,
        output_contributions=outputs,
    )


def test_physical_predicate_set_truth_distinguishes_possible_and_proven() -> None:
    """A broad signed DNF stays possible without being prematurely proven."""

    program = _signed_physical_predicate_set_program()
    exact_true = jnp.zeros((MAX_CARDS,), dtype=jnp.uint32).at[:2].set(
        jnp.asarray((1, 2), dtype=jnp.uint32)
    )
    unresolved = exact_true.at[:2].set(jnp.uint32(3))
    exact_false = exact_true.at[:2].set(jnp.uint32(1))

    assert tuple(
        value.tolist()
        for value in h_group_solver.physical_predicate_set_truth(
            program.physical_predicate_sets,
            exact_true,
        )
    ) == ([True], [True])
    assert tuple(
        value.tolist()
        for value in h_group_solver.physical_predicate_set_truth(
            program.physical_predicate_sets,
            unresolved,
        )
    ) == ([True], [False])
    assert tuple(
        value.tolist()
        for value in h_group_solver.physical_predicate_set_truth(
            program.physical_predicate_sets,
            exact_false,
        )
    ) == ([False], [False])

    full_semantic = h_group_solver._compile_exact_semantic_program(program)
    compact_semantic = h_group_solver._compile_exact_semantic_program(
        program,
        physical_predicate_set_capacity=1,
    )
    assert int(compact_semantic.count) == int(full_semantic.count)
    assert bool(compact_semantic.within_capacity)
    assert compact_semantic.physical_card_id.size <= full_semantic.physical_card_id.size
    compact_program, compact_program_fits = (
        h_group_solver._compact_referenced_physical_predicate_sets(
            program,
            row_capacity=1,
        )
    )
    assert bool(compact_program_fits)
    assert compact_program.physical_predicate_sets.valid.size == 1
    assert int(compact_program.action_licenses.physical_predicate_set_ids[0, 0]) == 0


def test_play_connection_uses_the_shared_expected_predicate_set() -> None:
    """Connection package activation consumes the same set and its complement."""

    program = _signed_physical_predicate_set_program()
    connections = program.play_connections.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.play_connections.valid.at[0].set(True),
        focus_card_id=program.play_connections.focus_card_id.at[0].set(0),
        prerequisite_start=program.play_connections.prerequisite_start.at[0].set(0),
        prerequisite_count=program.play_connections.prerequisite_count.at[0].set(0),
        physical_predicate_set_count=(
            program.play_connections.physical_predicate_set_count.at[0].set(1)
        ),
        physical_predicate_set_ids=(
            program.play_connections.physical_predicate_set_ids.at[0, 0].set(0)
        ),
        focus_identity_mask=program.play_connections.focus_identity_mask.at[0].set(1),
    )
    program = program.replace(play_connections=connections)
    state = initialize_solver_state(program)
    set_true = jnp.zeros((MAX_CARDS,), dtype=jnp.uint32).at[:2].set(
        jnp.asarray((1, 2), dtype=jnp.uint32)
    )
    set_false = set_true.at[:2].set(jnp.uint32(1))

    assert h_group_solver._play_connection_package_holds(
        program,
        jnp.asarray(0, dtype=jnp.int32),
        state,
        set_true,
    ).tolist() == [True]
    assert h_group_solver._play_connection_package_holds(
        program,
        jnp.asarray(0, dtype=jnp.int32),
        state,
        set_false,
    ).tolist() == [False]

    complement = program.replace(
        play_connections=connections.replace(
            physical_predicate_set_expected=(
                connections.physical_predicate_set_expected.at[0, 0].set(False)
            )
        )
    )
    assert h_group_solver._play_connection_package_holds(
        complement,
        jnp.asarray(0, dtype=jnp.int32),
        state,
        set_false,
    ).tolist() == [True]


def _predicate_formula_solver_program():
    """Build shared formula gates for a license, output, and connection."""

    manifest = h_group_manifests.generate_capacity_manifest(2)
    table_rows = list(manifest.compiler.table_rows)
    table_rows[h_group_manifests.ProgramTable.PREDICATE_FORMULAS] = 5
    manifest = replace(
        manifest,
        compiler=h_group_manifests.CompilerCapacityManifest(
            table_rows=tuple(table_rows)
        ),
    )
    program = h_group_program.empty_constraint_program(manifest)
    frames = program.knowledge_frames.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.knowledge_frames.valid.at[0].set(True),
        kind=program.knowledge_frames.kind.at[0].set(
            h_group_program.KnowledgeFrameKind.ONTIC
        ),
        boundary=program.knowledge_frames.boundary.at[0].set(1),
        observer_player=program.knowledge_frames.observer_player.at[0].set(0),
    )
    sources = program.sources.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.sources.valid.at[0].set(True),
        source_transition_index=program.sources.source_transition_index.at[0].set(0),
        available_from_boundary=program.sources.available_from_boundary.at[0].set(1),
    )
    predicate_sets = program.physical_predicate_sets.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.physical_predicate_sets.valid.at[0].set(True),
        clause_count=program.physical_predicate_sets.clause_count.at[0].set(1),
        atom_count=program.physical_predicate_sets.atom_count.at[0, 0].set(1),
        physical_card_ids=(
            program.physical_predicate_sets.physical_card_ids.at[0, 0, 0].set(0)
        ),
        identity_masks=(
            program.physical_predicate_sets.identity_masks.at[0, 0, 0].set(1)
        ),
    )
    formulas = program.predicate_formulas.replace(
        count=jnp.asarray(5, dtype=jnp.int32),
        valid=program.predicate_formulas.valid.at[:5].set(True),
        kind=program.predicate_formulas.kind.at[:5].set(
            jnp.asarray(
                (
                    h_group_program.PredicateFormulaKind.PHYSICAL_SET,
                    h_group_program.PredicateFormulaKind.SOURCE_ACTIVE,
                    h_group_program.PredicateFormulaKind.NOT,
                    h_group_program.PredicateFormulaKind.AND,
                    h_group_program.PredicateFormulaKind.OR,
                ),
                dtype=jnp.uint8,
            )
        ),
        physical_predicate_set_id=(
            program.predicate_formulas.physical_predicate_set_id.at[0].set(0)
        ),
        source_id=program.predicate_formulas.source_id.at[1].set(0),
        left_id=(
            program.predicate_formulas.left_id.at[2].set(0).at[3].set(0).at[4].set(2)
        ),
        right_id=program.predicate_formulas.right_id.at[3].set(1).at[4].set(3),
    )
    licenses = program.action_licenses.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.action_licenses.valid.at[0].set(True),
        positive=program.action_licenses.positive.at[0].set(True),
        root_boundary=program.action_licenses.root_boundary.at[0].set(1),
        action_id=program.action_licenses.action_id.at[0].set(0),
        classifier_id=program.action_licenses.classifier_id.at[0].set(0),
        formula_id=program.action_licenses.formula_id.at[0].set(4),
        kind=program.action_licenses.kind.at[0].set(
            h_group_program.LicenseKind.FOLLOW
        ),
    )
    outputs = program.output_contributions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.output_contributions.valid.at[0].set(True),
        positive=program.output_contributions.positive.at[0].set(True),
        kind=program.output_contributions.kind.at[0].set(
            h_group_program.OutputKind.CARD_NOTE
        ),
        target_index=program.output_contributions.target_index.at[0].set(0),
        auxiliary_index=program.output_contributions.auxiliary_index.at[0].set(0),
        identity_mask=program.output_contributions.identity_mask.at[0].set(1),
        formula_id=program.output_contributions.formula_id.at[0].set(4),
    )
    connections = program.play_connections.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.play_connections.valid.at[0].set(True),
        source_id=program.play_connections.source_id.at[0].set(0),
        focus_card_id=program.play_connections.focus_card_id.at[0].set(0),
        prerequisite_start=program.play_connections.prerequisite_start.at[0].set(0),
        prerequisite_count=program.play_connections.prerequisite_count.at[0].set(0),
        focus_identity_mask=program.play_connections.focus_identity_mask.at[0].set(1),
        formula_id=program.play_connections.formula_id.at[0].set(4),
    )
    return program.replace(
        knowledge_frames=frames,
        sources=sources,
        physical_predicate_sets=predicate_sets,
        predicate_formulas=formulas,
        action_licenses=licenses,
        output_contributions=outputs,
        play_connections=connections,
    )


def test_predicate_formula_truth_composes_physical_and_source_leaves() -> None:
    """Typed formula rows preserve possible/proven three-valued logic."""

    program = _predicate_formula_solver_program()
    state = initialize_solver_state(program)
    exact_domains = jnp.zeros((MAX_CARDS,), dtype=jnp.uint32).at[0].set(1)
    broad_domains = exact_domains.at[0].set(3)

    exact = h_group_solver.predicate_formula_truth(
        program,
        jnp.asarray(0, dtype=jnp.int32),
        state,
        exact_domains,
    )
    broad = h_group_solver.predicate_formula_truth(
        program,
        jnp.asarray(0, dtype=jnp.int32),
        state,
        broad_domains,
    )
    shared_set_truth = h_group_solver.physical_predicate_set_truth(
        program.physical_predicate_sets,
        exact_domains,
    )
    shared = h_group_solver.predicate_formula_truth(
        program,
        jnp.asarray(0, dtype=jnp.int32),
        state,
        exact_domains,
        predicate_set_truth=shared_set_truth,
    )

    assert exact.possible.tolist()[:5] == [True, True, False, True, True]
    assert exact.proven.tolist()[:5] == [True, True, False, True, True]
    assert broad.possible.tolist()[:5] == [True, True, True, True, True]
    assert broad.proven.tolist()[:5] == [False, True, False, False, False]
    assert jnp.array_equal(shared.possible, exact.possible)
    assert jnp.array_equal(shared.proven, exact.proven)


def test_shared_predicate_formula_gates_license_output_and_connection() -> None:
    """Every semantic consumer evaluates the same formula truth exactly once."""

    program = _predicate_formula_solver_program()
    state = initialize_solver_state(program)
    domains = jnp.zeros((MAX_CARDS,), dtype=jnp.uint32).at[0].set(1)

    selected_follow, _ = h_group_solver._selected_interpretation_reducers(
        program,
        jnp.asarray(0, dtype=jnp.int32),
        state,
        jnp.asarray(0, dtype=jnp.int32),
        domains,
    )
    follow, _, applications, outputs, _ = h_group_solver._interpretation_reducers(
        program,
        jnp.asarray(0, dtype=jnp.int32),
        state,
        domains,
    )
    connection = h_group_solver._play_connection_package_holds(
        program,
        jnp.asarray(0, dtype=jnp.int32),
        state,
        domains,
    )

    assert bool(selected_follow[0])
    assert bool(follow[0, 0])
    assert bool(applications[0])
    assert bool(outputs[0])
    assert connection[: int(program.play_connections.count)].tolist() == [True]

    gated_off = program.replace(
        action_licenses=program.action_licenses.replace(
            formula_expected=program.action_licenses.formula_expected.at[0].set(False)
        ),
        output_contributions=program.output_contributions.replace(
            formula_expected=(
                program.output_contributions.formula_expected.at[0].set(False)
            )
        ),
        play_connections=program.play_connections.replace(
            formula_expected=program.play_connections.formula_expected.at[0].set(
                False
            )
        ),
    )
    gated_state = initialize_solver_state(gated_off)
    selected_follow, _ = h_group_solver._selected_interpretation_reducers(
        gated_off,
        jnp.asarray(0, dtype=jnp.int32),
        gated_state,
        jnp.asarray(0, dtype=jnp.int32),
        domains,
    )
    follow, _, applications, outputs, _ = h_group_solver._interpretation_reducers(
        gated_off,
        jnp.asarray(0, dtype=jnp.int32),
        gated_state,
        domains,
    )
    connection = h_group_solver._play_connection_package_holds(
        gated_off,
        jnp.asarray(0, dtype=jnp.int32),
        gated_state,
        domains,
    )

    assert not bool(selected_follow[0])
    assert not bool(follow[0, 0])
    assert not bool(applications[0])
    assert not bool(outputs[0])
    assert connection[: int(gated_off.play_connections.count)].tolist() == [False]


def test_exact_semantic_atoms_follow_predicate_formula_dependencies() -> None:
    """Formula-only consumers pull every reachable physical leaf into exact cells."""

    program = _predicate_formula_solver_program()
    full = h_group_solver._compile_exact_semantic_program(program)
    selected = h_group_solver._compile_exact_semantic_program(
        program,
        selected_action_id=jnp.asarray(0, dtype=jnp.int32),
    )

    def pairs(semantic):
        return {
            (
                int(semantic.physical_card_id[row]),
                int(semantic.identity_mask[row]),
            )
            for row in range(int(semantic.count))
        }

    assert pairs(full) == {(0, 1)}
    assert pairs(selected) == {(0, 1)}


def test_exact_solver_partitions_signed_dnf_for_license_and_output() -> None:
    """One shared set and its complement keep licenses and outputs correlated."""

    program = _signed_physical_predicate_set_program()
    semantic = h_group_solver._compile_exact_semantic_program(program)
    atom_pairs = {
        (
            int(semantic.physical_card_id[row]),
            int(semantic.identity_mask[row]),
        )
        for row in range(int(semantic.count))
    }

    solved = solve_exact_program(program, frame_id=jnp.asarray(0, dtype=jnp.int32))
    valid = solved.diagnoses.valid
    follows = solved.diagnoses.rule_follow_mask[:, 0, 0]
    violates = solved.diagnoses.rule_violation_mask[:, 0, 0]

    assert atom_pairs == {(0, 1), (1, 1)}
    assert int(solved.diagnoses.count) == 2
    assert bool(jnp.any(valid & follows & ~violates))
    assert bool(jnp.any(valid & violates & ~follows))
    assert jnp.array_equal(
        solved.diagnoses.application_active[:, 0] & valid,
        follows & valid,
    )
    jax.clear_caches()


def test_exact_solver_materializes_correlated_diagnoses_and_exact_dnf_guards() -> None:
    """Equal signatures widen one exact guard; incompatible semantics stay split."""

    program = _correlated_three_value_program()
    forward = solve_exact_program(program, frame_id=jnp.asarray(0))
    reverse = solve_exact_program(
        program,
        frame_id=jnp.asarray(0),
        reverse_values=True,
    )

    assert int(forward.diagnoses.count) == 2
    assert forward.diagnoses.valid[:2].tolist() == [True, True]
    follow_index = int(jnp.argmax(forward.diagnoses.rule_follow_mask[:, 0, 0]))
    violation_index = int(jnp.argmax(forward.diagnoses.rule_violation_mask[:, 0, 0]))
    assert int(forward.diagnoses.guard_clause_count[follow_index]) == 2
    assert int(forward.diagnoses.guard_clause_count[violation_index]) == 1
    assert int(forward.diagnoses.signature_hash[follow_index]) == int(
        forward.diagnoses.signature_hash[violation_index]
    )
    assert not bool(forward.consensus_rule_follow_mask[0, 0])
    assert not bool(forward.consensus_rule_violation_mask[0, 0])
    assert bool(forward.final_violation_mask[0])
    assert jax.tree_util.tree_all(
        jax.tree.map(
            jnp.array_equal,
            forward.replace(diagnoses=reverse.diagnoses),
            reverse,
        )
    )
    assert _unordered_exact_diagnoses(forward.diagnoses) == (
        _unordered_exact_diagnoses(reverse.diagnoses)
    )
    jax.clear_caches()


def test_physical_only_branch_does_not_duplicate_a_public_guard_clause() -> None:
    """A semantic don't-care cannot duplicate one exact physical clause."""

    program = h_group_program.empty_constraint_program(
        h_group_manifests.generate_capacity_manifest(2)
    )
    decisions = program.decisions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.decisions.valid.at[0].set(True),
        kind=program.decisions.kind.at[0].set(h_group_program.DecisionKind.BRANCH),
        domain_size=program.decisions.domain_size.at[0].set(2),
        domain_mask=program.decisions.domain_mask.at[0].set(jnp.uint32(3)),
    )
    guards = program.guards.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.guards.valid.at[:2].set(True),
        decision_id=program.guards.decision_id.at[:2].set(0),
        allowed_value_mask=program.guards.allowed_value_mask.at[:2].set(
            jnp.asarray((1, 2), dtype=jnp.uint32)
        ),
    )
    restrictions = program.identity_restrictions.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.identity_restrictions.valid.at[:2].set(True),
        frame_id=program.identity_restrictions.frame_id.at[:2].set(0),
        card_id=program.identity_restrictions.card_id.at[:2].set(0),
        guard_id=program.identity_restrictions.guard_id.at[:2].set(
            jnp.arange(2, dtype=jnp.int32)
        ),
        allowed_identity_mask=program.identity_restrictions.allowed_identity_mask.at[
            :2
        ].set(jnp.uint32((1 << 25) - 1)),
    )

    solved = solve_exact_program(
        program.replace(
            decisions=decisions,
            guards=guards,
            identity_restrictions=restrictions,
        ),
        frame_id=jnp.asarray(0, dtype=jnp.int32),
    )

    assert int(solved.diagnoses.count) == 1
    assert int(solved.diagnoses.guard_clause_count[0]) == 1
    jax.clear_caches()


@pytest.mark.parametrize("broad_first", (False, True))
def test_exact_guard_drops_domain_wise_subsumed_clause(
    broad_first: bool,
) -> None:
    """A broader witnessed physical clause absorbs its narrower subset."""

    program = h_group_program.empty_constraint_program(
        h_group_manifests.generate_capacity_manifest(2)
    )
    diagnoses = h_group_solver._empty_exact_diagnoses(
        program,
        diagnosis_capacity=1,
        guard_clause_capacity=1,
    ).replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=jnp.asarray((True,), dtype=jnp.bool_),
    )
    broad = jnp.zeros((MAX_CARDS,), dtype=jnp.uint32).at[0].set(3)
    narrow = jnp.zeros((MAX_CARDS,), dtype=jnp.uint32).at[0].set(1)
    domains = (broad, narrow) if broad_first else (narrow, broad)
    overflowed = jnp.asarray(False)
    for identity_domains in domains:
        diagnoses, insert_overflowed = h_group_solver._insert_exact_guard_clause(
            diagnoses,
            diagnosis_index=jnp.asarray(0, dtype=jnp.int32),
            identity_domains=identity_domains,
        )
        overflowed |= insert_overflowed

    assert not bool(overflowed)
    assert int(diagnoses.guard_clause_count[0]) == 1
    assert diagnoses.guard_identity_domain[0, 0].tolist() == broad.tolist()


def test_exact_guard_reports_overflow_for_incomparable_identity_domains() -> None:
    """A full clause table never fabricates a union across distinct worlds."""

    program = h_group_program.empty_constraint_program(
        h_group_manifests.generate_capacity_manifest(2)
    )
    diagnoses = h_group_solver._empty_exact_diagnoses(
        program,
        diagnosis_capacity=1,
        guard_clause_capacity=1,
    ).replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=jnp.asarray((True,), dtype=jnp.bool_),
    )
    red = jnp.zeros((MAX_CARDS,), dtype=jnp.uint32).at[0].set(1)
    blue = jnp.zeros((MAX_CARDS,), dtype=jnp.uint32).at[0].set(2)

    diagnoses, first_overflowed = h_group_solver._insert_exact_guard_clause(
        diagnoses,
        diagnosis_index=jnp.asarray(0, dtype=jnp.int32),
        identity_domains=red,
    )
    diagnoses, second_overflowed = h_group_solver._insert_exact_guard_clause(
        diagnoses,
        diagnosis_index=jnp.asarray(0, dtype=jnp.int32),
        identity_domains=blue,
    )

    assert not bool(first_overflowed)
    assert bool(second_overflowed)
    assert int(diagnoses.guard_clause_count[0]) == 1
    assert diagnoses.guard_identity_domain[0, 0].tolist() == red.tolist()


def test_independent_physical_only_branches_reach_one_order_independent_clause() -> (
    None
):
    """Bounded clause reduction combines an independent two-branch product."""

    program = h_group_program.empty_constraint_program(
        h_group_manifests.generate_capacity_manifest(2)
    )
    decisions = program.decisions.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.decisions.valid.at[:2].set(True),
        kind=program.decisions.kind.at[:2].set(h_group_program.DecisionKind.BRANCH),
        domain_size=program.decisions.domain_size.at[:2].set(2),
        domain_mask=program.decisions.domain_mask.at[:2].set(jnp.uint32(3)),
    )
    guards = program.guards.replace(
        count=jnp.asarray(4, dtype=jnp.int32),
        valid=program.guards.valid.at[:4].set(True),
        decision_id=program.guards.decision_id.at[:4].set(
            jnp.asarray((0, 0, 1, 1), dtype=jnp.int32)
        ),
        allowed_value_mask=program.guards.allowed_value_mask.at[:4].set(
            jnp.asarray((1, 2, 1, 2), dtype=jnp.uint32)
        ),
    )
    restrictions = program.identity_restrictions.replace(
        count=jnp.asarray(4, dtype=jnp.int32),
        valid=program.identity_restrictions.valid.at[:4].set(True),
        frame_id=program.identity_restrictions.frame_id.at[:4].set(0),
        card_id=program.identity_restrictions.card_id.at[:4].set(
            jnp.asarray((0, 0, 1, 1), dtype=jnp.int32)
        ),
        guard_id=program.identity_restrictions.guard_id.at[:4].set(
            jnp.arange(4, dtype=jnp.int32)
        ),
        allowed_identity_mask=(
            program.identity_restrictions.allowed_identity_mask.at[:4].set(
                jnp.uint32((1 << 25) - 1)
            )
        ),
    )
    program = program.replace(
        decisions=decisions,
        guards=guards,
        identity_restrictions=restrictions,
    )

    forward = solve_exact_program(program, frame_id=jnp.asarray(0))
    reverse = solve_exact_program(
        program,
        frame_id=jnp.asarray(0),
        reverse_values=True,
    )

    assert int(forward.diagnoses.count) == 1
    assert int(forward.diagnoses.guard_clause_count[0]) == 1
    assert _unordered_exact_diagnoses(forward.diagnoses) == (
        _unordered_exact_diagnoses(reverse.diagnoses)
    )
    jax.clear_caches()


def test_selected_exact_executable_has_parity_without_diagnosis_storage() -> None:
    """Selected solve slices unrelated actions and owns no full-signature arrays."""

    table_rows = [1] * len(h_group_manifests.ProgramTable)
    table_rows[h_group_manifests.ProgramTable.DECISIONS] = 2
    table_rows[h_group_manifests.ProgramTable.GUARDS] = 3
    table_rows[h_group_manifests.ProgramTable.ACTION_LICENSES] = 3
    program = _correlated_three_value_program(table_rows=tuple(table_rows))
    decisions = program.decisions.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.decisions.valid.at[1].set(True),
        kind=program.decisions.kind.at[1].set(h_group_program.DecisionKind.BRANCH),
        domain_size=program.decisions.domain_size.at[1].set(2),
        domain_mask=program.decisions.domain_mask.at[1].set(3),
    )
    guards = program.guards.replace(
        count=jnp.asarray(3, dtype=jnp.int32),
        valid=program.guards.valid.at[2].set(True),
        decision_id=program.guards.decision_id.at[2].set(1),
        allowed_value_mask=program.guards.allowed_value_mask.at[2].set(1),
    )
    licenses = program.action_licenses.replace(
        count=jnp.asarray(3, dtype=jnp.int32),
        valid=program.action_licenses.valid.at[2].set(True),
        positive=program.action_licenses.positive.at[2].set(True),
        action_id=program.action_licenses.action_id.at[2].set(1),
        classifier_id=program.action_licenses.classifier_id.at[2].set(2),
        guard_id=program.action_licenses.guard_id.at[2].set(2),
        kind=program.action_licenses.kind.at[2].set(h_group_program.LicenseKind.FOLLOW),
    )
    program = program.replace(
        decisions=decisions,
        guards=guards,
        action_licenses=licenses,
    )
    full = solve_exact_program(program, frame_id=jnp.asarray(0))
    selected = solve_exact_selected_program(
        program,
        frame_id=jnp.asarray(0),
        selected_action_id=jnp.asarray(0, dtype=jnp.int32),
    )

    assert not hasattr(selected, "diagnoses")
    assert not hasattr(selected, "output_active")
    assert not hasattr(selected, "output_identity_mask")
    assert selected.rule_follow_mask.shape == (9,)
    assert selected.rule_violation_mask.shape == (9,)
    assert selected.final_follow.shape == ()
    assert selected.final_violation.shape == ()
    assert jnp.array_equal(selected.rule_follow_mask, full.rule_follow_mask[:, 0])
    assert jnp.array_equal(
        selected.rule_violation_mask,
        full.rule_violation_mask[:, 0],
    )
    assert bool(selected.final_follow) == bool(full.final_follow_mask[0])
    assert bool(selected.final_violation) == bool(full.final_violation_mask[0])
    assert int(selected.decision_count) == 1
    assert int(full.decision_count) == 2

    selected_jaxpr = jax.make_jaxpr(
        lambda compiled_program, action_id: solve_exact_selected_program(
            compiled_program,
            frame_id=jnp.asarray(0, dtype=jnp.int32),
            selected_action_id=action_id,
        )
    )(program, jnp.asarray(0, dtype=jnp.int32))
    output_shapes = {
        tuple(variable.aval.shape)
        for variable in selected_jaxpr.jaxpr.outvars
        if hasattr(variable.aval, "shape")
    }
    assert (9,) in output_shapes
    assert (MAX_ACTIONS,) not in output_shapes
    assert (MAX_DIAGNOSTIC_OUTPUTS,) not in output_shapes
    jax.clear_caches()


def test_selected_exact_search_ignores_another_frames_guard() -> None:
    """A counterfactual frame cannot multiply one selected-frame solve."""

    program = _two_frame_guard_program()
    licenses = program.action_licenses.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.action_licenses.valid.at[1].set(False),
        guard_id=program.action_licenses.guard_id.at[1].set(-1),
    )

    selected = solve_exact_selected_program(
        program.replace(action_licenses=licenses),
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        selected_action_id=jnp.asarray(5, dtype=jnp.int8),
        merge_cache_capacity=0,
        knowledge_cache_capacity=0,
        knowledge_queries_enabled=False,
    )

    assert int(selected.decision_count) == 1
    assert int(selected.retained_interpretation_count) == 2
    assert int(selected.scheduler.knowledge_frame_solve_requests) == 4


def test_catalogue_exact_search_factors_mutually_exclusive_action_guards() -> None:
    """The catalogue combines action-local exact results, not joint meanings."""

    program = _branching_scheduler_program()
    program = program.replace(
        action_licenses=program.action_licenses.replace(
            action_id=program.action_licenses.action_id.at[:3].set(
                jnp.arange(3, dtype=jnp.int8)
            ),
            classifier_id=program.action_licenses.classifier_id.at[:3].set(
                jnp.arange(3, dtype=jnp.int16)
            ),
        ),
        output_contributions=program.output_contributions.replace(
            count=jnp.asarray(4, dtype=jnp.int32),
            valid=program.output_contributions.valid.at[:4].set(True),
            positive=program.output_contributions.positive.at[:4].set(True),
            kind=program.output_contributions.kind.at[:4].set(
                jnp.arange(4, dtype=jnp.uint8)
            ),
            target_index=program.output_contributions.target_index.at[:4].set(
                jnp.arange(4, dtype=jnp.int32)
            ),
            auxiliary_index=program.output_contributions.auxiliary_index.at[:4].set(0),
            identity_mask=program.output_contributions.identity_mask.at[:4].set(
                jnp.asarray((1, 2, 4, 8), dtype=jnp.uint32)
            ),
            guard_id=program.output_contributions.guard_id.at[:4].set(
                jnp.asarray((0, 1, 2, -1), dtype=jnp.int32)
            ),
        ),
    )

    catalogue = solve_exact_catalogue_program(
        program,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        merge_cache_capacity=0,
        knowledge_cache_capacity=0,
    )
    selected = tuple(
        solve_exact_selected_program(
            program,
            frame_id=jnp.asarray(0, dtype=jnp.int32),
            selected_action_id=jnp.asarray(action_id, dtype=jnp.int8),
            merge_cache_capacity=0,
            knowledge_cache_capacity=0,
        )
        for action_id in range(3)
    )

    for action_id, action_result in enumerate(selected):
        assert jnp.array_equal(
            catalogue.rule_follow_mask[:, action_id],
            action_result.rule_follow_mask,
        )
        assert jnp.array_equal(
            catalogue.rule_violation_mask[:, action_id],
            action_result.rule_violation_mask,
        )
        assert bool(catalogue.final_follow_mask[action_id]) == bool(
            action_result.final_follow
        )
        assert bool(catalogue.final_violation_mask[action_id]) == bool(
            action_result.final_violation
        )
    assert int(catalogue.action_local_solver_invocation_count) == 3
    assert int(catalogue.retained_interpretation_count) == 6
    assert int(catalogue.scheduler.choice_attempt_count) == 6
    assert catalogue.scheduler.search_decision_mask.tolist() == [True, True, True]
    assert catalogue.output_active[:4].tolist() == [False, False, False, True]
    assert catalogue.output_identity_mask[:4].tolist() == [0, 0, 0, 8]
    assert catalogue.supported_output_active[:4].tolist() == [True] * 4
    assert catalogue.supported_output_identity_mask[:4].tolist() == [1, 2, 4, 8]


def test_catalogue_exact_search_reuses_shared_grounded_knowledge() -> None:
    """Independent actions reuse one grounded Knowledge Frame reconstruction."""

    program = _two_frame_guard_program()
    program = program.replace(
        decisions=program.decisions.replace(
            count=jnp.asarray(0, dtype=jnp.int32),
            valid=jnp.zeros_like(program.decisions.valid),
        ),
        guards=program.guards.replace(
            count=jnp.asarray(0, dtype=jnp.int32),
            valid=jnp.zeros_like(program.guards.valid),
        ),
        identity_restrictions=program.identity_restrictions.replace(
            count=jnp.asarray(0, dtype=jnp.int32),
            valid=jnp.zeros_like(program.identity_restrictions.valid),
        ),
        action_licenses=program.action_licenses.replace(
            count=jnp.asarray(0, dtype=jnp.int32),
            valid=jnp.zeros_like(program.action_licenses.valid),
        ),
    )
    legal_action_mask = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[:3].set(True)

    catalogue = solve_exact_catalogue_program(
        program,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        legal_action_mask=legal_action_mask,
        merge_cache_capacity=0,
        knowledge_cache_capacity=0,
    )

    assert int(catalogue.action_local_solver_invocation_count) == 3
    assert int(catalogue.scheduler.knowledge_frame_solve_requests) == 6
    assert int(catalogue.scheduler.knowledge_frame_cache_misses) == 1
    assert int(catalogue.scheduler.knowledge_frame_cache_hits) == 5
    assert int(catalogue.scheduler.knowledge_frame_cache_fallbacks) == 0


def test_multi_root_exact_search_ignores_inactive_root_frame_and_license() -> None:
    """An inactive semantic root cannot multiply historical exact work."""

    program = _two_frame_guard_program()
    root_legal_action_mask = (
        jnp.zeros((2, MAX_ACTIONS), dtype=jnp.bool_).at[0, 5].set(True)
    )

    summary = solve_exact_multi_root(
        program,
        outer_observer=jnp.asarray(0, dtype=jnp.int8),
        root_valid=jnp.asarray((True, False)),
        root_boundary=jnp.asarray((0, 1), dtype=jnp.int16),
        root_actor=jnp.asarray((0, 1), dtype=jnp.int8),
        root_legal_action_mask=root_legal_action_mask,
        root_source_transition_mask=jnp.zeros((2, 1), dtype=jnp.bool_),
        disabled_source_transitions=jnp.zeros(
            (MAX_TRANSITIONS,),
            dtype=jnp.bool_,
        ),
        knowledge_cache_capacity=0,
        knowledge_queries_enabled=False,
        license_row_capacity=1,
        physical_predicate_width=1,
    )

    assert summary.root_valid.tolist() == [True, False]
    assert int(summary.knowledge_work.frame_solve_requests) == 4


def test_exact_diagnosis_capacity_overflow_is_explicit_and_sticky() -> None:
    """A full signature table fails honestly instead of truncating diagnoses."""

    diagnosis_overflow = solve_exact_program(
        _correlated_three_value_program(),
        frame_id=jnp.asarray(0),
        diagnosis_capacity=1,
    )
    guard_overflow = solve_exact_program(
        _correlated_three_value_program(),
        frame_id=jnp.asarray(0),
        diagnosis_guard_clause_capacity=1,
    )

    assert bool(diagnosis_overflow.satisfiable)
    assert int(diagnosis_overflow.diagnoses.count) == 1
    assert bool(diagnosis_overflow.diagnoses.capacity_exceeded)
    assert bool(guard_overflow.satisfiable)
    assert int(guard_overflow.diagnoses.count) == 2
    assert bool(guard_overflow.diagnoses.capacity_exceeded)
    jax.clear_caches()


def test_streamed_output_retraction_survives_when_any_interpretation_disputes_it() -> (
    None
):
    """A matching negative contribution retracts its asserted output destination."""

    program = h_group_program.empty_constraint_program(
        h_group_manifests.generate_capacity_manifest(2)
    )
    decisions = program.decisions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.decisions.valid.at[0].set(True),
        kind=program.decisions.kind.at[0].set(h_group_program.DecisionKind.BRANCH),
        domain_size=program.decisions.domain_size.at[0].set(2),
        domain_mask=program.decisions.domain_mask.at[0].set(3),
    )
    guards = program.guards.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.guards.valid.at[0].set(True),
        decision_id=program.guards.decision_id.at[0].set(0),
        allowed_value_mask=program.guards.allowed_value_mask.at[0].set(2),
    )
    outputs = program.output_contributions.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.output_contributions.valid.at[:2].set(True),
        positive=program.output_contributions.positive.at[:2].set(
            jnp.asarray((True, False))
        ),
        kind=program.output_contributions.kind.at[:2].set(
            h_group_program.OutputKind.CARD_NOTE
        ),
        target_index=program.output_contributions.target_index.at[:2].set(0),
        auxiliary_index=program.output_contributions.auxiliary_index.at[:2].set(0),
        guard_id=program.output_contributions.guard_id.at[:2].set(
            jnp.asarray((-1, 0), dtype=jnp.int32)
        ),
        identity_mask=program.output_contributions.identity_mask.at[:2].set(1),
    )

    result = solve_exact_program(
        program.replace(
            decisions=decisions, guards=guards, output_contributions=outputs
        ),
        frame_id=jnp.asarray(0, dtype=jnp.int32),
    )

    assert bool(result.satisfiable)
    assert not bool(result.output_active[0])
    jax.clear_caches()


def test_streamed_output_masks_retain_identity_ambiguity() -> None:
    """Supported identities are unioned across every retained interpretation."""

    program = h_group_program.empty_constraint_program(
        h_group_manifests.generate_capacity_manifest(2)
    )
    decisions = program.decisions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.decisions.valid.at[0].set(True),
        kind=program.decisions.kind.at[0].set(h_group_program.DecisionKind.IDENTITY),
        domain_size=program.decisions.domain_size.at[0].set(2),
        domain_mask=program.decisions.domain_mask.at[0].set(3),
    )
    outputs = program.output_contributions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.output_contributions.valid.at[0].set(True),
        positive=program.output_contributions.positive.at[0].set(True),
        kind=program.output_contributions.kind.at[0].set(
            h_group_program.OutputKind.CARD_NOTE
        ),
        target_index=program.output_contributions.target_index.at[0].set(0),
        auxiliary_index=program.output_contributions.auxiliary_index.at[0].set(0),
        identity_decision_id=program.output_contributions.identity_decision_id.at[
            0
        ].set(0),
        identity_mask=program.output_contributions.identity_mask.at[0].set(3),
    )

    result = solve_exact_program(
        program.replace(decisions=decisions, output_contributions=outputs),
        frame_id=jnp.asarray(0, dtype=jnp.int32),
    )

    assert bool(result.output_active[0])
    assert int(result.output_identity_mask[0]) == 3
    jax.clear_caches()


def _packaged_output_program():
    """Return one connection package with grouped output destinations."""

    table_rows = [1] * len(h_group_manifests.ProgramTable)
    table_rows[h_group_manifests.ProgramTable.OUTPUT_CONTRIBUTIONS] = 5
    manifest = replace(
        h_group_manifests.generate_capacity_manifest(2),
        compiler=h_group_manifests.CompilerCapacityManifest(
            table_rows=tuple(table_rows)
        ),
    )
    program = h_group_program.empty_constraint_program(manifest)
    connections = program.play_connections.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.play_connections.valid.at[0].set(True),
        focus_card_id=program.play_connections.focus_card_id.at[0].set(0),
        prerequisite_start=program.play_connections.prerequisite_start.at[0].set(0),
        prerequisite_count=program.play_connections.prerequisite_count.at[0].set(1),
        focus_identity_mask=program.play_connections.focus_identity_mask.at[0].set(1),
    )
    prerequisites = program.play_prerequisites.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.play_prerequisites.valid.at[0].set(True),
        connection_id=program.play_prerequisites.connection_id.at[0].set(0),
        order=program.play_prerequisites.order.at[0].set(0),
        card_id=program.play_prerequisites.card_id.at[0].set(2),
        identity_mask=program.play_prerequisites.identity_mask.at[0].set(4),
    )
    outputs = program.output_contributions.replace(
        count=jnp.asarray(4, dtype=jnp.int32),
        valid=program.output_contributions.valid.at[:4].set(True),
        positive=program.output_contributions.positive.at[:4].set(True),
        kind=program.output_contributions.kind.at[:4].set(
            h_group_program.OutputKind.OBLIGATION
        ),
        target_index=program.output_contributions.target_index.at[:4].set(0),
        auxiliary_index=program.output_contributions.auxiliary_index.at[:4].set(
            jnp.asarray((0, 1, 2, 0), dtype=jnp.int32)
        ),
        physical_card_id=program.output_contributions.physical_card_id.at[:4].set(
            jnp.asarray((0, 1, 2, 0), dtype=jnp.int32)
        ),
        connection_id=program.output_contributions.connection_id.at[:4].set(0),
        identity_mask=program.output_contributions.identity_mask.at[:4].set(
            jnp.asarray((1, 2, 4, 1), dtype=jnp.uint32)
        ),
    )
    return program.replace(
        play_connections=connections,
        play_prerequisites=prerequisites,
        output_contributions=outputs,
    )


def test_exact_static_plan_matches_fallback_reducers_and_groups_destinations() -> (
    None
):
    """Program-static exact structure preserves canonical reducer semantics."""

    program = _packaged_output_program()
    state = initialize_solver_state(program)
    domains = jnp.full(
        (MAX_CARDS,),
        jnp.uint32((1 << len(STANDARD_IDENTITY_COPY_COUNTS)) - 1),
    ).at[:3].set(jnp.asarray((1, 8, 4), dtype=jnp.uint32))

    fallback = h_group_solver._interpretation_reducers(
        program,
        jnp.asarray(0, dtype=jnp.int32),
        state,
        domains,
    )
    static_plan = h_group_solver._compile_exact_static_plan(program)
    planned = h_group_solver._interpretation_reducers(
        program,
        jnp.asarray(0, dtype=jnp.int32),
        state,
        domains,
        static_plan=static_plan,
    )

    assert all(jnp.array_equal(left, right) for left, right in zip(fallback, planned))
    order = static_plan.output_destination_order.tolist()
    assert order.index(0) + 1 == order.index(3)
    assert all(bool(program.output_contributions.valid[row]) for row in order[:4])
    assert not bool(program.output_contributions.valid[order[-1]])
    assert bool(static_plan.connection_packages.owned_prerequisite[0, 0])


def test_obligation_output_payload_uses_its_connection_package() -> None:
    """Past candidate evidence cannot split one surviving Prompt package."""

    program = _packaged_output_program()
    semantic_program = h_group_solver._compile_exact_semantic_program(program)
    semantic_pairs = {
        (
            int(semantic_program.physical_card_id[row]),
            int(semantic_program.identity_mask[row]),
        )
        for row in range(int(semantic_program.count))
    }
    assert semantic_pairs == {(0, 1), (2, 4)}
    surviving_domains = jnp.full(
        (MAX_CARDS,),
        jnp.uint32((1 << len(STANDARD_IDENTITY_COPY_COUNTS)) - 1),
    ).at[:3].set(jnp.asarray((1, 8, 4), dtype=jnp.uint32))

    _, _, surviving_applications, surviving_outputs, surviving_masks = (
        h_group_solver._interpretation_reducers(
            program,
            jnp.asarray(0, dtype=jnp.int32),
            initialize_solver_state(program),
            surviving_domains,
        )
    )
    disproven_domains = surviving_domains.at[2].set(jnp.uint32(8))
    _, _, disproven_applications, disproven_outputs, disproven_masks = (
        h_group_solver._interpretation_reducers(
            program,
            jnp.asarray(0, dtype=jnp.int32),
            initialize_solver_state(program),
            disproven_domains,
        )
    )
    focus_disproven_domains = surviving_domains.at[0].set(jnp.uint32(16))
    _, _, focus_applications, focus_outputs, focus_masks = (
        h_group_solver._interpretation_reducers(
            program,
            jnp.asarray(0, dtype=jnp.int32),
            initialize_solver_state(program),
            focus_disproven_domains,
        )
    )

    assert surviving_applications[:3].tolist() == [True, True, True]
    assert surviving_outputs[:3].tolist() == [True, True, True]
    assert surviving_masks[:3].tolist() == [1, 2, 4]
    assert disproven_applications[:3].tolist() == [False, False, False]
    assert disproven_outputs[:3].tolist() == [False, False, False]
    assert disproven_masks[:3].tolist() == [0, 0, 0]
    assert focus_applications[:3].tolist() == [False, False, False]
    assert focus_outputs[:3].tolist() == [False, False, False]
    assert focus_masks[:3].tolist() == [0, 0, 0]


def test_exact_relevance_pruning_collapses_only_semantic_dont_cares() -> None:
    """An unreferenced decision cannot multiply the retained residual subtree."""

    program = h_group_program.empty_constraint_program(
        h_group_manifests.generate_capacity_manifest(2)
    )
    decisions = program.decisions.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.decisions.valid.at[:2].set(True),
        kind=program.decisions.kind.at[:2].set(h_group_program.DecisionKind.BRANCH),
        domain_size=program.decisions.domain_size.at[:2].set(2),
        domain_mask=program.decisions.domain_mask.at[:2].set(3),
    )
    guards = program.guards.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.guards.valid.at[:2].set(True),
        decision_id=program.guards.decision_id.at[:2].set(0),
        allowed_value_mask=program.guards.allowed_value_mask.at[:2].set(
            jnp.asarray((1, 2), dtype=jnp.uint32)
        ),
    )
    licenses = program.action_licenses.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.action_licenses.valid.at[:2].set(True),
        positive=program.action_licenses.positive.at[:2].set(True),
        action_id=program.action_licenses.action_id.at[:2].set(0),
        classifier_id=program.action_licenses.classifier_id.at[:2].set(0),
        guard_id=program.action_licenses.guard_id.at[:2].set(
            jnp.asarray((0, 1), dtype=jnp.int32)
        ),
        kind=program.action_licenses.kind.at[:2].set(
            h_group_program.LicenseKind.FOLLOW
        ),
    )
    program = program.replace(
        decisions=decisions,
        guards=guards,
        action_licenses=licenses,
    )

    pruned = solve_exact_program(program, frame_id=jnp.asarray(0))
    exhaustive = solve_exact_program(
        program,
        frame_id=jnp.asarray(0),
        enable_relevance_pruning=False,
    )
    assert int(pruned.retained_interpretation_count) == 2
    assert int(exhaustive.retained_interpretation_count) == 4
    assert jnp.array_equal(pruned.final_follow_mask, exhaustive.final_follow_mask)
    assert jnp.array_equal(pruned.final_violation_mask, exhaustive.final_violation_mask)
    jax.clear_caches()


def _three_card_program():
    manifest = h_group_manifests.generate_capacity_manifest(2)
    program = h_group_program.empty_constraint_program(manifest)
    restrictions = program.identity_restrictions.replace(
        count=jnp.asarray(3, dtype=jnp.int32),
        valid=program.identity_restrictions.valid.at[:3].set(True),
        frame_id=program.identity_restrictions.frame_id.at[:3].set(0),
        card_id=program.identity_restrictions.card_id.at[:3].set(
            jnp.asarray((0, 1, 2), dtype=jnp.int32)
        ),
        allowed_identity_mask=program.identity_restrictions.allowed_identity_mask.at[
            :3
        ].set(jnp.asarray((1, 3, 3), dtype=jnp.uint32)),
    )
    return program.replace(identity_restrictions=restrictions)


def test_physical_domains_are_not_an_independent_cartesian_guard() -> None:
    """Per-card support masks include combinations rejected by exact copy counts."""

    program = h_group_program.empty_constraint_program(
        h_group_manifests.generate_capacity_manifest(2)
    )
    one_copy_identity = 4
    shared_mask = jnp.uint32((1 << 0) | (1 << one_copy_identity))
    restrictions = program.identity_restrictions.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.identity_restrictions.valid.at[:2].set(True),
        frame_id=program.identity_restrictions.frame_id.at[:2].set(0),
        card_id=program.identity_restrictions.card_id.at[:2].set(
            jnp.asarray((0, 1), dtype=jnp.int32)
        ),
        allowed_identity_mask=program.identity_restrictions.allowed_identity_mask.at[
            :2
        ].set(shared_mask),
    )
    program = program.replace(identity_restrictions=restrictions)

    solved = solve_exact_program(program, frame_id=jnp.asarray(0, dtype=jnp.int32))
    clause_domains = solved.diagnoses.guard_identity_domain[0, 0]
    one_copy_bit = jnp.uint32(1 << one_copy_identity)
    assert bool(clause_domains[0] & one_copy_bit)
    assert bool(clause_domains[1] & one_copy_bit)

    impossible_cartesian_assignment = [-1] * MAX_CARDS
    impossible_cartesian_assignment[:2] = [one_copy_identity, one_copy_identity]
    assert not _oracle_assignment_holds(
        program,
        initialize_solver_state(program),
        impossible_cartesian_assignment,
    )
    jax.clear_caches()


def test_bounded_oracle_ignores_relations_from_unavailable_sources() -> None:
    """The test oracle applies the same boundary gating as compiler statements."""

    program = _three_card_program()
    sources = program.sources.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.sources.valid.at[0].set(True),
        available_from_boundary=program.sources.available_from_boundary.at[0].set(1),
    )
    connections = program.play_connections.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.play_connections.valid.at[0].set(True),
        focus_card_id=program.play_connections.focus_card_id.at[0].set(1),
        focus_identity_mask=program.play_connections.focus_identity_mask.at[0].set(1),
        source_id=program.play_connections.source_id.at[0].set(0),
    )
    program = program.replace(sources=sources, play_connections=connections)
    assignment = [-1] * MAX_CARDS
    assignment[:3] = [0, 1, 1]

    assert _oracle_assignment_holds(
        program,
        initialize_solver_state(program),
        assignment,
    )


def test_exact_upper_cardinality_forces_non_membership() -> None:
    """A saturated upper bound removes membership from every other card."""

    program = _three_card_program()
    cardinalities = program.cardinalities.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.cardinalities.valid.at[0].set(True),
        frame_id=program.cardinalities.frame_id.at[0].set(0),
        member_count=program.cardinalities.member_count.at[0].set(3),
        member_card_ids=program.cardinalities.member_card_ids.at[0, :3].set(
            jnp.asarray((0, 1, 2), dtype=jnp.int32)
        ),
        minimum_count=program.cardinalities.minimum_count.at[0].set(0),
        maximum_count=program.cardinalities.maximum_count.at[0].set(1),
        identity_mask=program.cardinalities.identity_mask.at[0].set(1),
    )

    solution = solve_knowledge_frame(
        program.replace(cardinalities=cardinalities),
        jnp.asarray(0, dtype=jnp.int32),
    )

    assert bool(solution.satisfiable)
    assert solution.identity_domains[:3].tolist() == [1, 2, 2]


def test_decision_narrowing_restores_by_explicit_state_threading() -> None:
    """Sibling search nodes retain independent monotone domains and guards."""

    program = h_group_program.empty_constraint_program(
        h_group_manifests.generate_capacity_manifest(2)
    )
    decisions = program.decisions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.decisions.valid.at[0].set(True),
        domain_size=program.decisions.domain_size.at[0].set(2),
        domain_mask=program.decisions.domain_mask.at[0].set(3),
    )
    guards = program.guards.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.guards.valid.at[0].set(True),
        decision_id=program.guards.decision_id.at[0].set(0),
        allowed_value_mask=program.guards.allowed_value_mask.at[0].set(2),
    )
    program = program.replace(decisions=decisions, guards=guards)
    state = initialize_solver_state(program)

    true_child = narrow_decision(state, program, jnp.asarray(0), jnp.asarray(2))
    false_child = narrow_decision(state, program, jnp.asarray(0), jnp.asarray(1))

    assert int(state.decision_domains[0]) == 3
    assert int(state.guard_status[0]) == GuardStatus.UNRESOLVED
    assert int(true_child.decision_domains[0]) == 2
    assert int(true_child.guard_status[0]) == GuardStatus.TRUE
    assert int(false_child.decision_domains[0]) == 1
    assert int(false_child.guard_status[0]) == GuardStatus.IMPOSSIBLE


@pytest.mark.parametrize(
    ("query_kind", "expected_domain"),
    (
        (h_group_program.KnowledgeQueryKind.POSSIBLE, 2),
        (h_group_program.KnowledgeQueryKind.KNOWN, 1),
    ),
)
def test_exact_query_uses_complete_relational_frame(
    query_kind: h_group_program.KnowledgeQueryKind, expected_domain: int
) -> None:
    """POSSIBLE and KNOWN use assumptions against the complete joint frame."""

    program = _three_card_program()
    restrictions = program.identity_restrictions.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.identity_restrictions.valid.at[2].set(False),
        allowed_identity_mask=program.identity_restrictions.allowed_identity_mask.at[
            :2
        ].set(3),
    )
    cardinalities = program.cardinalities.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.cardinalities.valid.at[0].set(True),
        frame_id=program.cardinalities.frame_id.at[0].set(0),
        member_count=program.cardinalities.member_count.at[0].set(2),
        member_card_ids=program.cardinalities.member_card_ids.at[0, :2].set(
            jnp.asarray((0, 1), dtype=jnp.int32)
        ),
        minimum_count=program.cardinalities.minimum_count.at[0].set(1),
        maximum_count=program.cardinalities.maximum_count.at[0].set(1),
        identity_mask=program.cardinalities.identity_mask.at[0].set(1),
    )
    decisions = program.decisions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.decisions.valid.at[0].set(True),
        domain_size=program.decisions.domain_size.at[0].set(2),
        domain_mask=program.decisions.domain_mask.at[0].set(3),
    )
    queries = program.knowledge_queries.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.knowledge_queries.valid.at[0].set(True),
        kind=program.knowledge_queries.kind.at[0].set(query_kind),
        frame_id=program.knowledge_queries.frame_id.at[0].set(0),
        card_id=program.knowledge_queries.card_id.at[0].set(0),
        result_decision_id=program.knowledge_queries.result_decision_id.at[0].set(0),
        identity_mask=program.knowledge_queries.identity_mask.at[0].set(1),
    )
    program = program.replace(
        identity_restrictions=restrictions,
        cardinalities=cardinalities,
        decisions=decisions,
        knowledge_queries=queries,
    )

    state = solve_knowledge_queries(program, initialize_solver_state(program))

    assert bool(state.consistent)
    assert int(state.decision_domains[0]) == expected_domain


def test_exact_query_rejects_jointly_impossible_nonempty_marginals() -> None:
    """Query answers require a joint witness, not only supported card domains."""

    program = _three_card_program()
    restrictions = program.identity_restrictions.replace(
        count=jnp.asarray(4, dtype=jnp.int32),
        valid=program.identity_restrictions.valid.at[:4].set(True),
        frame_id=program.identity_restrictions.frame_id.at[:4].set(0),
        card_id=program.identity_restrictions.card_id.at[:4].set(
            jnp.arange(4, dtype=jnp.int32)
        ),
        allowed_identity_mask=program.identity_restrictions.allowed_identity_mask.at[
            :4
        ].set(jnp.asarray((3, 3, 3, 4), dtype=jnp.uint32)),
    )
    # Pairwise exclusive-or over three binary cards is globally impossible:
    # A != B and B != C imply A == C, contradicting A != C.  Bounds
    # propagation nevertheless leaves every individual domain non-empty.
    cardinalities = program.cardinalities.replace(
        count=jnp.asarray(3, dtype=jnp.int32),
        valid=program.cardinalities.valid.at[:3].set(True),
        frame_id=program.cardinalities.frame_id.at[:3].set(0),
        member_count=program.cardinalities.member_count.at[:3].set(2),
        member_card_ids=program.cardinalities.member_card_ids.at[:3, :2].set(
            jnp.asarray(((0, 1), (1, 2), (0, 2)), dtype=jnp.int32)
        ),
        minimum_count=program.cardinalities.minimum_count.at[:3].set(1),
        maximum_count=program.cardinalities.maximum_count.at[:3].set(1),
        identity_mask=program.cardinalities.identity_mask.at[:3].set(1),
    )
    decisions = program.decisions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.decisions.valid.at[0].set(True),
        domain_size=program.decisions.domain_size.at[0].set(2),
        domain_mask=program.decisions.domain_mask.at[0].set(3),
    )
    queries = program.knowledge_queries.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.knowledge_queries.valid.at[0].set(True),
        kind=program.knowledge_queries.kind.at[0].set(
            h_group_program.KnowledgeQueryKind.POSSIBLE
        ),
        frame_id=program.knowledge_queries.frame_id.at[0].set(0),
        card_id=program.knowledge_queries.card_id.at[0].set(3),
        result_decision_id=program.knowledge_queries.result_decision_id.at[0].set(0),
        identity_mask=program.knowledge_queries.identity_mask.at[0].set(4),
    )
    program = program.replace(
        identity_restrictions=restrictions,
        cardinalities=cardinalities,
        decisions=decisions,
        knowledge_queries=queries,
    )

    marginal = solve_knowledge_frame(
        program,
        jnp.asarray(0, dtype=jnp.int32),
        initialize_solver_state(program),
        assumed_card_id=jnp.asarray(3, dtype=jnp.int32),
        assumed_identity_mask=jnp.asarray(4, dtype=jnp.uint32),
    )
    state = solve_knowledge_queries(program, initialize_solver_state(program))

    assert bool(marginal.satisfiable)
    assert int(state.decision_domains[0]) == 1


def test_exact_query_rejects_a_conflicting_singleton_result() -> None:
    """Required exact work cannot trust a pre-narrowed incorrect answer."""

    program = _three_card_program()
    decisions = program.decisions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.decisions.valid.at[0].set(True),
        domain_size=program.decisions.domain_size.at[0].set(2),
        domain_mask=program.decisions.domain_mask.at[0].set(3),
    )
    queries = program.knowledge_queries.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.knowledge_queries.valid.at[0].set(True),
        kind=program.knowledge_queries.kind.at[0].set(
            h_group_program.KnowledgeQueryKind.POSSIBLE
        ),
        frame_id=program.knowledge_queries.frame_id.at[0].set(0),
        card_id=program.knowledge_queries.card_id.at[0].set(0),
        result_decision_id=program.knowledge_queries.result_decision_id.at[0].set(0),
        identity_mask=program.knowledge_queries.identity_mask.at[0].set(1),
    )
    program = program.replace(decisions=decisions, knowledge_queries=queries)
    incorrect_state = narrow_decision(
        initialize_solver_state(program),
        program,
        jnp.asarray(0),
        jnp.asarray(1),
    )

    solved = solve_knowledge_queries(program, incorrect_state)
    solution = solve_knowledge_frame(program, jnp.asarray(0), solved)

    assert not bool(solved.consistent)
    assert not bool(solution.satisfiable)


def test_copy_filter_detects_a_hall_set_missed_by_scalar_counts() -> None:
    """Two singleton-capacity identities reserved by two cards leave a third."""

    program = _three_card_program()
    restrictions = program.identity_restrictions.replace(
        allowed_identity_mask=program.identity_restrictions.allowed_identity_mask.at[
            :3
        ].set(
            jnp.asarray(
                ((1 << 4) | (1 << 9), (1 << 4) | (1 << 9), 1 | (1 << 4) | (1 << 9)),
                dtype=jnp.uint32,
            )
        )
    )

    solution = solve_knowledge_frame(
        program.replace(identity_restrictions=restrictions),
        jnp.asarray(0, dtype=jnp.int32),
    )

    assert bool(solution.satisfiable)
    assert solution.identity_domains[:3].tolist() == [528, 528, 1]


def test_query_dependency_cycle_is_an_invariant_defect() -> None:
    """Mutually guarded exact queries cannot silently remain unresolved."""

    program = h_group_program.empty_constraint_program(
        h_group_manifests.generate_capacity_manifest(2)
    )
    decisions = program.decisions.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.decisions.valid.at[:2].set(True),
        domain_size=program.decisions.domain_size.at[:2].set(2),
        domain_mask=program.decisions.domain_mask.at[:2].set(3),
    )
    guards = program.guards.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.guards.valid.at[:2].set(True),
        decision_id=program.guards.decision_id.at[:2].set(
            jnp.asarray((1, 0), dtype=jnp.int32)
        ),
        allowed_value_mask=program.guards.allowed_value_mask.at[:2].set(2),
    )
    queries = program.knowledge_queries.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.knowledge_queries.valid.at[:2].set(True),
        kind=program.knowledge_queries.kind.at[:2].set(
            h_group_program.KnowledgeQueryKind.POSSIBLE
        ),
        frame_id=program.knowledge_queries.frame_id.at[:2].set(0),
        card_id=program.knowledge_queries.card_id.at[:2].set(0),
        result_decision_id=program.knowledge_queries.result_decision_id.at[:2].set(
            jnp.asarray((0, 1), dtype=jnp.int32)
        ),
        guard_id=program.knowledge_queries.guard_id.at[:2].set(
            jnp.asarray((0, 1), dtype=jnp.int32)
        ),
        identity_mask=program.knowledge_queries.identity_mask.at[:2].set(1),
    )

    with pytest.raises(ValueError, match="query dependency cycle"):
        validate_query_dependencies(
            program.replace(
                decisions=decisions, guards=guards, knowledge_queries=queries
            )
        )


def test_exact_query_dependencies_must_precede_their_consumers() -> None:
    """Acyclic query rows use one canonical dependency-first evaluation order."""

    program = h_group_program.empty_constraint_program(
        h_group_manifests.generate_capacity_manifest(2)
    )
    decisions = program.decisions.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.decisions.valid.at[:2].set(True),
        domain_size=program.decisions.domain_size.at[:2].set(2),
        domain_mask=program.decisions.domain_mask.at[:2].set(3),
    )
    guards = program.guards.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.guards.valid.at[0].set(True),
        decision_id=program.guards.decision_id.at[0].set(1),
        allowed_value_mask=program.guards.allowed_value_mask.at[0].set(2),
    )
    queries = program.knowledge_queries.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.knowledge_queries.valid.at[:2].set(True),
        kind=program.knowledge_queries.kind.at[:2].set(
            h_group_program.KnowledgeQueryKind.POSSIBLE
        ),
        frame_id=program.knowledge_queries.frame_id.at[:2].set(0),
        card_id=program.knowledge_queries.card_id.at[:2].set(0),
        result_decision_id=program.knowledge_queries.result_decision_id.at[:2].set(
            jnp.asarray((0, 1), dtype=jnp.int32)
        ),
        guard_id=program.knowledge_queries.guard_id.at[0].set(0),
        identity_mask=program.knowledge_queries.identity_mask.at[:2].set(1),
    )
    forward_dependency = program.replace(
        decisions=decisions,
        guards=guards,
        knowledge_queries=queries,
    )

    with pytest.raises(ValueError, match="dependencies must precede"):
        validate_query_dependencies(forward_dependency)
    assert int(
        h_group_program.compiled_program_invariant_defect(forward_dependency)
    ) == int(
        h_group_program.CompiledProgramInvariantDefect.MALFORMED_COMPILED_STRUCTURE
    )


def test_query_dependency_cycle_through_frame_constraints_is_a_defect() -> None:
    """Query cycles mediated by guarded frame restrictions are rejected."""

    program = h_group_program.empty_constraint_program(
        h_group_manifests.generate_capacity_manifest(2)
    )
    decisions = program.decisions.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.decisions.valid.at[:2].set(True),
        domain_size=program.decisions.domain_size.at[:2].set(2),
        domain_mask=program.decisions.domain_mask.at[:2].set(3),
    )
    guards = program.guards.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.guards.valid.at[:2].set(True),
        decision_id=program.guards.decision_id.at[:2].set(
            jnp.asarray((0, 1), dtype=jnp.int32)
        ),
        allowed_value_mask=program.guards.allowed_value_mask.at[:2].set(2),
    )
    queries = program.knowledge_queries.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.knowledge_queries.valid.at[:2].set(True),
        kind=program.knowledge_queries.kind.at[:2].set(
            h_group_program.KnowledgeQueryKind.POSSIBLE
        ),
        frame_id=program.knowledge_queries.frame_id.at[:2].set(
            jnp.asarray((0, 1), dtype=jnp.int32)
        ),
        card_id=program.knowledge_queries.card_id.at[:2].set(0),
        result_decision_id=program.knowledge_queries.result_decision_id.at[:2].set(
            jnp.asarray((0, 1), dtype=jnp.int32)
        ),
        identity_mask=program.knowledge_queries.identity_mask.at[:2].set(1),
    )
    restrictions = program.identity_restrictions.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.identity_restrictions.valid.at[:2].set(True),
        frame_id=program.identity_restrictions.frame_id.at[:2].set(
            jnp.asarray((0, 1), dtype=jnp.int32)
        ),
        card_id=program.identity_restrictions.card_id.at[:2].set(0),
        guard_id=program.identity_restrictions.guard_id.at[:2].set(
            jnp.asarray((1, 0), dtype=jnp.int32)
        ),
        allowed_identity_mask=program.identity_restrictions.allowed_identity_mask.at[
            :2
        ].set(1),
    )

    with pytest.raises(ValueError, match="query dependency cycle"):
        validate_query_dependencies(
            program.replace(
                decisions=decisions,
                guards=guards,
                knowledge_queries=queries,
                identity_restrictions=restrictions,
            )
        )


def test_copy_solver_composes_with_jit_vmap_scan_and_while_loop() -> None:
    """Real exact copy control flow remains transform-safe and fixed-shape."""

    domains = (
        jnp.zeros((50,), dtype=jnp.uint32)
        .at[:3]
        .set(jnp.asarray((528, 528, 529), dtype=jnp.uint32))
    )
    valid = jnp.zeros((50,), dtype=jnp.bool_).at[:3].set(True)

    def solve(candidate_domains):
        return enforce_copy_feasibility(candidate_domains, valid).identity_domains

    eager = solve(domains)
    compiled = jax.jit(solve)(domains)
    batched = jax.vmap(solve)(jnp.stack((domains, domains)))
    _, scanned = lax.scan(
        lambda carry, item: (carry, solve(item)),
        jnp.asarray(0, dtype=jnp.int8),
        jnp.stack((domains, domains)),
    )
    _, looped = lax.while_loop(
        lambda state: state[0] < 1,
        lambda state: (state[0] + 1, solve(domains)),
        (jnp.asarray(0, dtype=jnp.int8), jnp.zeros_like(domains)),
    )

    assert eager[:3].tolist() == [528, 528, 1]
    assert jnp.array_equal(compiled, eager)
    assert jnp.array_equal(batched[0], eager)
    assert jnp.array_equal(scanned[1], eager)
    assert jnp.array_equal(looped, eager)


def test_copy_solver_shares_matching_work_and_matches_exact_oracle() -> None:
    """Every retained edge has a witness while one traversal serves all edges."""

    identity_ids = (1, 4)
    identity_bits = tuple(1 << identity_id for identity_id in identity_ids)
    candidate_masks = tuple(mask for mask in range(1, 1 << len(identity_ids)))
    domain_patterns = tuple(product(candidate_masks, repeat=3))
    valid = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_).at[:3].set(True)

    def expand_mask(mask: int) -> int:
        """Map fixture-local bits to canonical Physical Card Identity bits."""

        return sum(
            identity_bit
            for local_id, identity_bit in enumerate(identity_bits)
            if mask & (1 << local_id)
        )

    def oracle(pattern: tuple[int, ...]) -> tuple[bool, tuple[int, ...]]:
        """Enumerate every capacity-valid assignment independently of matching."""

        expanded = tuple(expand_mask(mask) for mask in pattern)
        witnesses = tuple(
            assignment
            for assignment in product(identity_ids, repeat=len(pattern))
            if all(
                expanded[card] & (1 << identity)
                for card, identity in enumerate(assignment)
            )
            and all(
                assignment.count(identity) <= STANDARD_IDENTITY_COPY_COUNTS[identity]
                for identity in identity_ids
            )
        )
        supported = tuple(
            sum(
                1 << identity
                for identity in identity_ids
                if any(assignment[card] == identity for assignment in witnesses)
            )
            for card in range(len(pattern))
        )
        return bool(witnesses), supported

    fully_eligible_domains = (
        jnp.zeros((MAX_CARDS,), dtype=jnp.uint32).at[:3].set(sum(identity_bits))
    )
    fully_eligible = enforce_copy_feasibility(fully_eligible_domains, valid)
    assert int(fully_eligible.matching_requests) == 7
    assert int(fully_eligible.complete_matching_traversals) == 1
    assert int(fully_eligible.exact_reused_results) == 6
    assert int(fully_eligible.supported_edges) == 6
    assert int(fully_eligible.avoided_duplicate_work) == 6

    domains = (
        jnp.zeros(
            (len(domain_patterns), MAX_CARDS),
            dtype=jnp.uint32,
        )
        .at[:, :3]
        .set(
            jnp.asarray(
                [
                    tuple(expand_mask(mask) for mask in pattern)
                    for pattern in domain_patterns
                ],
                dtype=jnp.uint32,
            )
        )
    )
    solutions = jax.vmap(lambda item: enforce_copy_feasibility(item, valid))(domains)

    for index, pattern in enumerate(domain_patterns):
        expected_satisfiable, expected_domains = oracle(pattern)
        assert bool(solutions.satisfiable[index]) is expected_satisfiable
        assert solutions.identity_domains[index, :3].tolist() == list(expected_domains)

    stress_card_count = 20
    stress_valid = jnp.arange(MAX_CARDS, dtype=jnp.int32) < stress_card_count
    stress_domains = jnp.full(
        (MAX_CARDS,),
        jnp.uint32((1 << len(STANDARD_IDENTITY_COPY_COUNTS)) - 1),
    )
    stress = enforce_copy_feasibility(stress_domains, stress_valid)
    naive_traversals = 1 + stress_card_count * len(STANDARD_IDENTITY_COPY_COUNTS)

    assert int(stress.matching_requests) == naive_traversals
    assert int(stress.complete_matching_traversals) == 1
    assert int(stress.exact_reused_results) == naive_traversals - 1
    assert int(stress.supported_edges) == naive_traversals - 1
    assert int(stress.avoided_duplicate_work) == naive_traversals - 1
    assert int(stress.complete_matching_traversals) * 100 < naive_traversals
    assert stress.identity_domains[stress_card_count:].tolist() == [0] * (
        MAX_CARDS - stress_card_count
    )


def test_typed_identity_relation_applies_only_when_guard_is_true() -> None:
    """Resolved Play relations narrow identity; unresolved guards infer nothing."""

    program = _three_card_program()
    restrictions = program.identity_restrictions.replace(
        allowed_identity_mask=program.identity_restrictions.allowed_identity_mask.at[
            0
        ].set(3)
    )
    decisions = program.decisions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.decisions.valid.at[0].set(True),
        domain_size=program.decisions.domain_size.at[0].set(2),
        domain_mask=program.decisions.domain_mask.at[0].set(3),
    )
    guards = program.guards.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.guards.valid.at[0].set(True),
        decision_id=program.guards.decision_id.at[0].set(0),
        allowed_value_mask=program.guards.allowed_value_mask.at[0].set(2),
    )
    connections = program.play_connections.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.play_connections.valid.at[0].set(True),
        focus_card_id=program.play_connections.focus_card_id.at[0].set(0),
        guard_id=program.play_connections.guard_id.at[0].set(0),
        focus_identity_mask=program.play_connections.focus_identity_mask.at[0].set(1),
    )
    program = program.replace(
        identity_restrictions=restrictions,
        decisions=decisions,
        guards=guards,
        play_connections=connections,
    )
    unresolved = initialize_solver_state(program)
    active = narrow_decision(unresolved, program, jnp.asarray(0), jnp.asarray(2))

    unresolved_solution = solve_knowledge_frame(program, jnp.asarray(0), unresolved)
    active_solution = solve_knowledge_frame(program, jnp.asarray(0), active)

    assert int(unresolved_solution.identity_domains[0]) == 3
    assert int(active_solution.identity_domains[0]) == 1


def test_guarded_alternative_play_relations_union_identity_domains() -> None:
    """Identity lanes owned by one guarded source remain alternatives."""

    program = _three_card_program()
    restrictions = program.identity_restrictions.replace(
        allowed_identity_mask=program.identity_restrictions.allowed_identity_mask.at[
            0
        ].set(3)
    )
    decisions = program.decisions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.decisions.valid.at[0].set(True),
        domain_size=program.decisions.domain_size.at[0].set(2),
        domain_mask=program.decisions.domain_mask.at[0].set(3),
    )
    guards = program.guards.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.guards.valid.at[0].set(True),
        decision_id=program.guards.decision_id.at[0].set(0),
        allowed_value_mask=program.guards.allowed_value_mask.at[0].set(2),
    )
    connections = program.play_connections.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.play_connections.valid.at[:2].set(True),
        focus_card_id=program.play_connections.focus_card_id.at[:2].set(0),
        prerequisite_start=program.play_connections.prerequisite_start.at[:2].set(
            jnp.asarray((0, 1), dtype=jnp.int32)
        ),
        prerequisite_count=program.play_connections.prerequisite_count.at[:2].set(
            1
        ),
        guard_id=program.play_connections.guard_id.at[:2].set(0),
        focus_identity_mask=program.play_connections.focus_identity_mask.at[:2].set(
            jnp.asarray((1, 2), dtype=jnp.uint32)
        ),
    )
    prerequisites = program.play_prerequisites.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.play_prerequisites.valid.at[:2].set(True),
        connection_id=program.play_prerequisites.connection_id.at[:2].set(
            jnp.arange(2, dtype=jnp.int32)
        ),
        order=program.play_prerequisites.order.at[:2].set(0),
        card_id=program.play_prerequisites.card_id.at[:2].set(1),
        guard_id=program.play_prerequisites.guard_id.at[:2].set(0),
        identity_mask=program.play_prerequisites.identity_mask.at[:2].set(
            jnp.asarray((1, 2), dtype=jnp.uint32)
        ),
    )
    program = program.replace(
        identity_restrictions=restrictions,
        decisions=decisions,
        guards=guards,
        play_connections=connections,
        play_prerequisites=prerequisites,
    )
    active = narrow_decision(
        initialize_solver_state(program),
        program,
        jnp.asarray(0),
        jnp.asarray(2),
    )

    solution = solve_knowledge_frame(program, jnp.asarray(0), active)
    mismatched = solve_knowledge_frame(
        program,
        jnp.asarray(0),
        active,
        assumed_identity_domains=(
            jnp.zeros((MAX_CARDS,), dtype=jnp.uint32)
            .at[0]
            .set(1)
            .at[1]
            .set(2)
        ),
    )
    first_lane = solve_knowledge_frame(
        program,
        jnp.asarray(0),
        active,
        assumed_identity_domains=(
            jnp.zeros((MAX_CARDS,), dtype=jnp.uint32).at[:2].set(1)
        ),
    )
    second_lane = solve_knowledge_frame(
        program,
        jnp.asarray(0),
        active,
        assumed_identity_domains=(
            jnp.zeros((MAX_CARDS,), dtype=jnp.uint32).at[:2].set(2)
        ),
    )

    assert bool(solution.satisfiable)
    assert solution.identity_domains[:2].tolist() == [3, 3]
    assert not bool(mismatched.satisfiable)
    assert bool(first_lane.satisfiable)
    assert bool(second_lane.satisfiable)


def test_query_cache_uses_exact_keys_and_full_cache_falls_back() -> None:
    """Cache collisions and capacity never substitute an inexact answer."""

    program = h_group_program.empty_constraint_program(
        h_group_manifests.generate_capacity_manifest(2)
    )
    state = initialize_solver_state(program)
    cache = empty_knowledge_query_cache(program, capacity=1)
    cache = query_cache_store(
        cache,
        kind=jnp.asarray(h_group_program.KnowledgeQueryKind.POSSIBLE, dtype=jnp.uint8),
        frame_id=jnp.asarray(3, dtype=jnp.int32),
        card_id=jnp.asarray(4, dtype=jnp.int32),
        identity_mask=jnp.asarray(8, dtype=jnp.uint32),
        decision_domains=state.decision_domains,
        consistent=state.consistent,
        answer=jnp.asarray(True),
    )

    exact_hit, exact_answer = query_cache_lookup(
        cache,
        kind=jnp.asarray(h_group_program.KnowledgeQueryKind.POSSIBLE, dtype=jnp.uint8),
        frame_id=jnp.asarray(3, dtype=jnp.int32),
        card_id=jnp.asarray(4, dtype=jnp.int32),
        identity_mask=jnp.asarray(8, dtype=jnp.uint32),
        decision_domains=state.decision_domains,
        consistent=state.consistent,
    )
    different_context = state.decision_domains.at[0].set(1)
    context_hit, _ = query_cache_lookup(
        cache,
        kind=jnp.asarray(h_group_program.KnowledgeQueryKind.POSSIBLE, dtype=jnp.uint8),
        frame_id=jnp.asarray(3, dtype=jnp.int32),
        card_id=jnp.asarray(4, dtype=jnp.int32),
        identity_mask=jnp.asarray(8, dtype=jnp.uint32),
        decision_domains=different_context,
        consistent=state.consistent,
    )
    inconsistent_hit, _ = query_cache_lookup(
        cache,
        kind=jnp.asarray(h_group_program.KnowledgeQueryKind.POSSIBLE, dtype=jnp.uint8),
        frame_id=jnp.asarray(3, dtype=jnp.int32),
        card_id=jnp.asarray(4, dtype=jnp.int32),
        identity_mask=jnp.asarray(8, dtype=jnp.uint32),
        decision_domains=state.decision_domains,
        consistent=jnp.asarray(False),
    )
    full_cache = query_cache_store(
        cache,
        kind=jnp.asarray(h_group_program.KnowledgeQueryKind.KNOWN, dtype=jnp.uint8),
        frame_id=jnp.asarray(3, dtype=jnp.int32),
        card_id=jnp.asarray(4, dtype=jnp.int32),
        identity_mask=jnp.asarray(8, dtype=jnp.uint32),
        decision_domains=state.decision_domains,
        consistent=state.consistent,
        answer=jnp.asarray(False),
    )
    full_hit, _ = query_cache_lookup(
        full_cache,
        kind=jnp.asarray(h_group_program.KnowledgeQueryKind.KNOWN, dtype=jnp.uint8),
        frame_id=jnp.asarray(3, dtype=jnp.int32),
        card_id=jnp.asarray(4, dtype=jnp.int32),
        identity_mask=jnp.asarray(8, dtype=jnp.uint32),
        decision_domains=state.decision_domains,
        consistent=state.consistent,
    )

    assert bool(exact_hit) and bool(exact_answer)
    assert not bool(context_hit)
    assert not bool(inconsistent_hit)
    assert not bool(full_hit)


def test_knowledge_frame_cache_requires_complete_exact_key_equality() -> None:
    """Frame hashes shortlist; every context and assumption field is authoritative."""

    program = _three_card_program()
    state = initialize_solver_state(program)
    solution = solve_knowledge_frame(program, jnp.asarray(0), state)
    assumed_domains = jnp.zeros((MAX_CARDS,), dtype=jnp.uint32).at[0].set(3)
    program_identity = jnp.full((32,), 11, dtype=jnp.uint8)
    cache = empty_knowledge_frame_cache(program, capacity=1)
    cache = knowledge_frame_cache_store(
        cache,
        frame_hash=jnp.asarray(7, dtype=jnp.uint32),
        program_identity=program_identity,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        decision_domains=state.decision_domains,
        consistent=state.consistent,
        assumed_card_id=jnp.asarray(-1, dtype=jnp.int32),
        assumed_identity_mask=jnp.asarray((1 << 25) - 1, dtype=jnp.uint32),
        assumed_identity_domains=assumed_domains,
        solution=solution,
    )

    exact_hit, exact_solution, _ = knowledge_frame_cache_lookup(
        cache,
        frame_hash=jnp.asarray(7, dtype=jnp.uint32),
        program_identity=program_identity,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        decision_domains=state.decision_domains,
        consistent=state.consistent,
        assumed_card_id=jnp.asarray(-1, dtype=jnp.int32),
        assumed_identity_mask=jnp.asarray((1 << 25) - 1, dtype=jnp.uint32),
        assumed_identity_domains=assumed_domains,
    )
    collision_hit, _, _ = knowledge_frame_cache_lookup(
        cache,
        frame_hash=jnp.asarray(7, dtype=jnp.uint32),
        program_identity=program_identity,
        frame_id=jnp.asarray(1, dtype=jnp.int32),
        decision_domains=state.decision_domains,
        consistent=state.consistent,
        assumed_card_id=jnp.asarray(-1, dtype=jnp.int32),
        assumed_identity_mask=jnp.asarray((1 << 25) - 1, dtype=jnp.uint32),
        assumed_identity_domains=assumed_domains,
    )
    different_program_hit, _, _ = knowledge_frame_cache_lookup(
        cache,
        frame_hash=jnp.asarray(7, dtype=jnp.uint32),
        program_identity=program_identity.at[0].set(12),
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        decision_domains=state.decision_domains,
        consistent=state.consistent,
        assumed_card_id=jnp.asarray(-1, dtype=jnp.int32),
        assumed_identity_mask=jnp.asarray((1 << 25) - 1, dtype=jnp.uint32),
        assumed_identity_domains=assumed_domains,
    )
    different_context_hit, _, _ = knowledge_frame_cache_lookup(
        cache,
        frame_hash=jnp.asarray(7, dtype=jnp.uint32),
        program_identity=program_identity,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        decision_domains=state.decision_domains.at[0].set(1),
        consistent=state.consistent,
        assumed_card_id=jnp.asarray(-1, dtype=jnp.int32),
        assumed_identity_mask=jnp.asarray((1 << 25) - 1, dtype=jnp.uint32),
        assumed_identity_domains=assumed_domains,
    )
    inconsistent_hit, _, _ = knowledge_frame_cache_lookup(
        cache,
        frame_hash=jnp.asarray(7, dtype=jnp.uint32),
        program_identity=program_identity,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        decision_domains=state.decision_domains,
        consistent=jnp.asarray(False),
        assumed_card_id=jnp.asarray(-1, dtype=jnp.int32),
        assumed_identity_mask=jnp.asarray((1 << 25) - 1, dtype=jnp.uint32),
        assumed_identity_domains=assumed_domains,
    )
    different_assumption_hit, _, _ = knowledge_frame_cache_lookup(
        cache,
        frame_hash=jnp.asarray(7, dtype=jnp.uint32),
        program_identity=program_identity,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        decision_domains=state.decision_domains,
        consistent=state.consistent,
        assumed_card_id=jnp.asarray(-1, dtype=jnp.int32),
        assumed_identity_mask=jnp.asarray((1 << 25) - 1, dtype=jnp.uint32),
        assumed_identity_domains=assumed_domains.at[0].set(1),
    )
    full = knowledge_frame_cache_store(
        cache,
        frame_hash=jnp.asarray(9, dtype=jnp.uint32),
        program_identity=program_identity,
        frame_id=jnp.asarray(1, dtype=jnp.int32),
        decision_domains=state.decision_domains,
        consistent=state.consistent,
        assumed_card_id=jnp.asarray(-1, dtype=jnp.int32),
        assumed_identity_mask=jnp.asarray((1 << 25) - 1, dtype=jnp.uint32),
        assumed_identity_domains=assumed_domains,
        solution=solution,
    )

    assert bool(exact_hit)
    assert jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, exact_solution, solution)
    )
    assert not bool(collision_hit)
    assert not bool(different_program_hit)
    assert not bool(different_context_hit)
    assert not bool(inconsistent_hit)
    assert not bool(different_assumption_hit)
    assert int(jnp.sum(full.valid)) == 1


def test_cardinality_cache_requires_complete_row_context_and_domains() -> None:
    """Cardinality reuse never crosses a frame, context, input, or program."""

    program = _three_card_program()
    state = initialize_solver_state(program)
    domains = (
        jnp.zeros((MAX_CARDS,), dtype=jnp.uint32)
        .at[:3]
        .set(jnp.asarray((3, 3, 3), dtype=jnp.uint32))
    )
    propagated = domains.at[0].set(1)
    program_identity = jnp.full((32,), 13, dtype=jnp.uint8)
    cache = empty_cardinality_cache(program, capacity=1)
    cache = cardinality_cache_store(
        cache,
        cardinality_hash=jnp.asarray(5, dtype=jnp.uint32),
        program_identity=program_identity,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        decision_domains=state.decision_domains,
        input_identity_domains=domains,
        output_identity_domains=propagated,
        consistent=jnp.asarray(True),
        propagation_passes=jnp.asarray(2, dtype=jnp.int32),
    )

    hit, output, consistent, passes = cardinality_cache_lookup(
        cache,
        cardinality_hash=jnp.asarray(5, dtype=jnp.uint32),
        program_identity=program_identity,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        decision_domains=state.decision_domains,
        input_identity_domains=domains,
    )
    collision_hit, _, _, _ = cardinality_cache_lookup(
        cache,
        cardinality_hash=jnp.asarray(5, dtype=jnp.uint32),
        program_identity=program_identity,
        frame_id=jnp.asarray(1, dtype=jnp.int32),
        decision_domains=state.decision_domains,
        input_identity_domains=domains,
    )
    changed_input_hit, _, _, _ = cardinality_cache_lookup(
        cache,
        cardinality_hash=jnp.asarray(5, dtype=jnp.uint32),
        program_identity=program_identity,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        decision_domains=state.decision_domains,
        input_identity_domains=domains.at[0].set(1),
    )
    full = cardinality_cache_store(
        cache,
        cardinality_hash=jnp.asarray(9, dtype=jnp.uint32),
        program_identity=program_identity,
        frame_id=jnp.asarray(1, dtype=jnp.int32),
        decision_domains=state.decision_domains,
        input_identity_domains=domains,
        output_identity_domains=domains,
        consistent=jnp.asarray(False),
        propagation_passes=jnp.asarray(1, dtype=jnp.int32),
    )

    assert bool(hit)
    assert jnp.array_equal(output, propagated)
    assert bool(consistent)
    assert int(passes) == 2
    assert not bool(collision_hit)
    assert not bool(changed_input_hit)
    assert int(jnp.sum(full.valid)) == 1


def test_repeated_frame_request_reuses_complete_answer_and_counts_work() -> None:
    """One exact repeat avoids the stored frame's cardinality propagation."""

    table_rows = [1] * len(h_group_manifests.ProgramTable)
    manifest = replace(
        h_group_manifests.generate_capacity_manifest(2),
        compiler=h_group_manifests.CompilerCapacityManifest(
            table_rows=tuple(table_rows)
        ),
    )
    program = h_group_program.empty_constraint_program(manifest)
    state = initialize_solver_state(program)
    work = h_group_solver.empty_knowledge_work_cache(program, capacity=1)

    first, work = h_group_solver._solve_knowledge_frame_cached(
        program,
        jnp.asarray(0, dtype=jnp.int32),
        state,
        work,
    )
    second, work = h_group_solver._solve_knowledge_frame_cached(
        program,
        jnp.asarray(0, dtype=jnp.int32),
        state,
        work,
    )
    uncached = solve_knowledge_frame(program, jnp.asarray(0), state)

    assert jax.tree_util.tree_all(jax.tree.map(jnp.array_equal, first, uncached))
    assert jax.tree_util.tree_all(jax.tree.map(jnp.array_equal, second, uncached))
    assert int(work.frame_solve_requests) == 2
    assert int(work.frame_cache_hits) == 1
    assert int(work.frame_cache_misses) == 1
    assert int(work.frame_cache_fallbacks) == 0
    assert int(work.cardinality_passes_avoided) == 1
    assert int(work.cardinality_propagation_passes) == 1
    assert int(work.matching_requests) == 1
    assert int(work.complete_matching_traversals) == 1
    assert int(work.exact_matching_reused_results) == 0
    assert int(work.supported_identity_edges) == 0
    assert int(work.matching_avoided_duplicate_work) == 0


def test_full_frame_cache_recomputes_distinct_evidence_frame_exactly() -> None:
    """A full store cannot merge outer and historical evidence boundaries."""

    table_rows = [1] * len(h_group_manifests.ProgramTable)
    table_rows[h_group_manifests.ProgramTable.KNOWLEDGE_FRAMES] = 2
    manifest = replace(
        h_group_manifests.generate_capacity_manifest(2),
        compiler=h_group_manifests.CompilerCapacityManifest(
            table_rows=tuple(table_rows)
        ),
    )
    program = h_group_program.empty_constraint_program(manifest)
    frames = program.knowledge_frames.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.knowledge_frames.valid.at[:2].set(True),
        kind=program.knowledge_frames.kind.at[:2].set(
            jnp.asarray(
                (
                    h_group_program.KnowledgeFrameKind.ONTIC,
                    h_group_program.KnowledgeFrameKind.PRE_ACTION,
                ),
                dtype=jnp.uint8,
            )
        ),
        boundary=program.knowledge_frames.boundary.at[:2].set(
            jnp.asarray((1, 0), dtype=jnp.int16)
        ),
        observer_player=program.knowledge_frames.observer_player.at[:2].set(
            jnp.asarray((1, 0), dtype=jnp.int8)
        ),
    )
    program = program.replace(knowledge_frames=frames)
    state = initialize_solver_state(program)
    work = h_group_solver.empty_knowledge_work_cache(program, capacity=1)

    _, work = h_group_solver._solve_knowledge_frame_cached(
        program,
        jnp.asarray(0, dtype=jnp.int32),
        state,
        work,
    )
    cached_full_result, work = h_group_solver._solve_knowledge_frame_cached(
        program,
        jnp.asarray(1, dtype=jnp.int32),
        state,
        work,
    )
    uncached_result = solve_knowledge_frame(
        program,
        jnp.asarray(1, dtype=jnp.int32),
        state,
    )

    assert jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, cached_full_result, uncached_result)
    )
    assert int(work.frame_cache_hits) == 0
    assert int(work.frame_cache_misses) == 2
    assert int(work.frame_cache_fallbacks) == 1


def test_shared_solvers_reuse_frames_and_preserve_uncached_results() -> None:
    """Full and selected solves share exact frame reuse and fallback semantics."""

    table_rows = [1] * len(h_group_manifests.ProgramTable)
    manifest = replace(
        h_group_manifests.generate_capacity_manifest(2),
        compiler=h_group_manifests.CompilerCapacityManifest(
            table_rows=tuple(table_rows)
        ),
    )
    program = h_group_program.empty_constraint_program(manifest)

    full_uncached = solve_exact_program(
        program,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        knowledge_cache_capacity=0,
    )
    full_cached = solve_exact_program(
        program,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        knowledge_cache_capacity=1,
    )
    selected_uncached = solve_exact_selected_program(
        program,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        selected_action_id=jnp.asarray(0, dtype=jnp.int32),
        knowledge_cache_capacity=0,
    )
    selected_cached = solve_exact_selected_program(
        program,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
        selected_action_id=jnp.asarray(0, dtype=jnp.int32),
        knowledge_cache_capacity=1,
    )

    assert jax.tree_util.tree_all(
        jax.tree.map(
            jnp.array_equal,
            full_uncached.replace(scheduler=full_cached.scheduler),
            full_cached,
        )
    )
    assert jax.tree_util.tree_all(
        jax.tree.map(
            jnp.array_equal,
            selected_uncached.replace(scheduler=selected_cached.scheduler),
            selected_cached,
        )
    )
    for scheduler in (full_cached.scheduler, selected_cached.scheduler):
        assert int(scheduler.knowledge_frame_solve_requests) == 2
        assert int(scheduler.knowledge_frame_cache_hits) == 1
        assert int(scheduler.knowledge_frame_cache_misses) == 1
        assert int(scheduler.knowledge_frame_cache_fallbacks) == 0
        assert int(scheduler.cardinality_passes_avoided) == 1
        assert int(scheduler.cardinality_propagation_passes) == 1
        assert int(scheduler.matching_requests) == 1
        assert int(scheduler.complete_matching_traversals) == 1
        assert int(scheduler.exact_matching_reused_results) == 0
        assert int(scheduler.supported_identity_edges) == 0
        assert int(scheduler.matching_avoided_duplicate_work) == 0
    for scheduler in (full_uncached.scheduler, selected_uncached.scheduler):
        assert int(scheduler.knowledge_frame_cache_hits) == 0
        assert int(scheduler.knowledge_frame_cache_fallbacks) == 2
        assert int(scheduler.cardinality_passes_avoided) == 0
        assert int(scheduler.cardinality_propagation_passes) == 2
        assert int(scheduler.matching_requests) == 2
        assert int(scheduler.complete_matching_traversals) == 2
    jax.clear_caches()


def test_residual_cache_requires_hash_and_exact_future_state_equality() -> None:
    """Hash collisions and cache fullness cannot merge distinct residuals."""

    program = h_group_program.empty_constraint_program(
        h_group_manifests.generate_capacity_manifest(2)
    )
    state = initialize_solver_state(program)
    cache = empty_residual_merge_cache(program, capacity=1)
    cache = residual_cache_store(
        cache,
        residual_hash=jnp.asarray(7, dtype=jnp.uint32),
        decision_domains=state.decision_domains,
    )
    collision_domains = state.decision_domains.at[0].set(1)

    exact_hit = residual_cache_lookup(
        cache,
        residual_hash=jnp.asarray(7, dtype=jnp.uint32),
        decision_domains=state.decision_domains,
    )
    collision_hit = residual_cache_lookup(
        cache,
        residual_hash=jnp.asarray(7, dtype=jnp.uint32),
        decision_domains=collision_domains,
    )
    full = residual_cache_store(
        cache,
        residual_hash=jnp.asarray(9, dtype=jnp.uint32),
        decision_domains=collision_domains,
    )

    assert bool(exact_hit)
    assert not bool(collision_hit)
    assert int(jnp.sum(full.valid)) == 1

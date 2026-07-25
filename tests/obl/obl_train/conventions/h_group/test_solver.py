"""Exact solver tests over compiled canonical HSM programs."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
from jax import lax
import pytest

from obl.obl_train.conventions.h_group import (
    manifests as h_group_manifests,
    program as h_group_program,
)
from obl.obl_train.conventions.h_group.contract import ExactStatus
from obl.obl_train.conventions.h_group.solver import (
    GuardStatus,
    empty_residual_merge_cache,
    enforce_copy_feasibility,
    empty_knowledge_query_cache,
    initialize_solver_state,
    narrow_decision,
    query_cache_lookup,
    query_cache_store,
    residual_cache_lookup,
    residual_cache_store,
    solve_exact_program,
    solve_exact_selected_program,
    solve_knowledge_frame,
    solve_knowledge_queries,
    validate_query_dependencies,
    verify_candidate,
)


def test_every_positive_active_work_window_preserves_the_exact_outcome() -> None:
    """Scheduler fullness backpressures resumable DFS work without dropping it."""

    program = h_group_program.empty_constraint_program(
        replace(
            h_group_manifests.generate_capacity_manifest(2),
            compiler=h_group_manifests.CompilerCapacityManifest(
                table_rows=(1,) * len(h_group_manifests.ProgramTable)
            ),
        )
    )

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
        active_work_window=7,
    )

    assert jax.tree_util.tree_all(jax.tree.map(jnp.array_equal, single, wider))
    with pytest.raises(ValueError, match="active-work window"):
        solve_exact_program(
            program,
            frame_id=jnp.asarray(0, dtype=jnp.int32),
            active_work_window=0,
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


def test_source_applicability_is_part_of_the_exact_diagnosis_signature() -> None:
    """Equal projections do not merge distinct source-application assignments."""

    program = h_group_program.empty_constraint_program(
        h_group_manifests.generate_capacity_manifest(2)
    )
    decisions = program.decisions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.decisions.valid.at[0].set(True),
        kind=program.decisions.kind.at[0].set(
            h_group_program.DecisionKind.SOURCE_TRUST
        ),
        domain_size=program.decisions.domain_size.at[0].set(2),
        domain_mask=program.decisions.domain_mask.at[0].set(3),
        source_id=program.decisions.source_id.at[0].set(0),
    )
    sources = program.sources.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.sources.valid.at[0].set(True),
        source_transition_index=program.sources.source_transition_index.at[0].set(4),
        trust_decision_id=program.sources.trust_decision_id.at[0].set(0),
    )

    result = solve_exact_program(
        program.replace(decisions=decisions, sources=sources),
        frame_id=jnp.asarray(0, dtype=jnp.int32),
    )

    assert int(result.retained_interpretation_count) == 2
    assert int(result.diagnoses.count) == 2
    assert sorted(
        bool(value) for value in result.diagnoses.source_applicable[:2, 0].tolist()
    ) == [False, True]
    assert not bool(jnp.any(result.diagnoses.rule_follow_mask))
    assert not bool(jnp.any(result.diagnoses.rule_violation_mask))
    assert not bool(jnp.any(result.diagnoses.output_active))
    jax.clear_caches()


def _correlated_three_value_program():
    """Build two semantic signatures across three exact physical residuals."""

    program = h_group_program.empty_constraint_program(
        h_group_manifests.generate_capacity_manifest(2)
    )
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
    assert forward.diagnoses.guard_decision_domain[follow_index, :2, 0].tolist() == [
        1,
        2,
    ]
    assert int(forward.diagnoses.guard_decision_domain[violation_index, 0, 0]) == 4
    assert int(forward.diagnoses.signature_hash[follow_index]) == int(
        forward.diagnoses.signature_hash[violation_index]
    )
    assert not bool(forward.consensus_rule_follow_mask[0, 0])
    assert not bool(forward.consensus_rule_violation_mask[0, 0])
    assert bool(forward.final_violation_mask[0])
    assert jax.tree_util.tree_all(jax.tree.map(jnp.array_equal, forward, reverse))
    jax.clear_caches()


def test_selected_exact_executable_has_parity_without_diagnosis_storage() -> None:
    """Selected semantics match full aggregation and omit diagnostic structures."""

    program = _correlated_three_value_program()
    full = solve_exact_program(program, frame_id=jnp.asarray(0))
    selected = solve_exact_selected_program(program, frame_id=jnp.asarray(0))

    assert not hasattr(selected, "diagnoses")
    assert not hasattr(selected, "consensus_output_active")
    for field in (
        "rule_follow_mask",
        "rule_violation_mask",
        "final_follow_mask",
        "final_violation_mask",
        "output_active",
        "output_identity_mask",
    ):
        assert jnp.array_equal(getattr(selected, field), getattr(full, field))
    jax.clear_caches()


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


def test_trusted_and_untrusted_compatible_signatures_are_both_retained() -> None:
    """Source trust is diagnosis provenance, never an explanation ranking."""

    program = h_group_program.empty_constraint_program(
        h_group_manifests.generate_capacity_manifest(2)
    )
    decisions = program.decisions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.decisions.valid.at[0].set(True),
        kind=program.decisions.kind.at[0].set(
            h_group_program.DecisionKind.SOURCE_TRUST
        ),
        domain_size=program.decisions.domain_size.at[0].set(2),
        domain_mask=program.decisions.domain_mask.at[0].set(3),
        source_id=program.decisions.source_id.at[0].set(0),
    )
    sources = program.sources.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.sources.valid.at[0].set(True),
        literal=program.sources.literal.at[0].set(False),
        source_transition_index=program.sources.source_transition_index.at[0].set(4),
        trust_decision_id=program.sources.trust_decision_id.at[0].set(0),
    )
    licenses = program.action_licenses.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.action_licenses.valid.at[0].set(True),
        positive=program.action_licenses.positive.at[0].set(True),
        action_id=program.action_licenses.action_id.at[0].set(0),
        classifier_id=program.action_licenses.classifier_id.at[0].set(0),
        source_id=program.action_licenses.source_id.at[0].set(0),
        kind=program.action_licenses.kind.at[0].set(h_group_program.LicenseKind.FOLLOW),
    )

    result = solve_exact_program(
        program.replace(
            decisions=decisions,
            sources=sources,
            action_licenses=licenses,
        ),
        frame_id=jnp.asarray(0, dtype=jnp.int32),
    )

    assert bool(result.satisfiable)
    assert int(result.exact_status) == ExactStatus.EXACT_RELAXED
    assert int(result.minimum_relaxed_source_count) == 0
    assert int(result.retained_interpretation_count) == 2
    assert int(result.diagnoses.count) == 2
    trusted = int(jnp.argmax(result.diagnoses.rule_follow_mask[:, 0, 0]))
    untrusted = 1 - trusted
    assert not bool(result.diagnoses.relaxed_source_valid[trusted, 4])
    assert bool(result.diagnoses.relaxed_source_valid[untrusted, 4])
    assert result.relaxed_source_transition_index[
        result.relaxed_source_valid
    ].tolist() == [4]
    jax.clear_caches()


def test_source_cost_never_removes_a_compatible_interpretation() -> None:
    """Minimum-cost and higher-cost source worlds all widen exact diagnoses."""

    program = h_group_program.empty_constraint_program(
        h_group_manifests.generate_capacity_manifest(2)
    )
    decisions = program.decisions.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.decisions.valid.at[:2].set(True),
        kind=program.decisions.kind.at[:2].set(
            h_group_program.DecisionKind.SOURCE_TRUST
        ),
        domain_size=program.decisions.domain_size.at[:2].set(2),
        domain_mask=program.decisions.domain_mask.at[:2].set(3),
        source_id=program.decisions.source_id.at[:2].set(
            jnp.asarray((0, 1), dtype=jnp.int32)
        ),
    )
    sources = program.sources.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.sources.valid.at[:2].set(True),
        source_transition_index=program.sources.source_transition_index.at[:2].set(
            jnp.asarray((2, 5), dtype=jnp.int16)
        ),
        trust_decision_id=program.sources.trust_decision_id.at[:2].set(
            jnp.asarray((0, 1), dtype=jnp.int32)
        ),
    )
    restrictions = program.identity_restrictions.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.identity_restrictions.valid.at[:2].set(True),
        frame_id=program.identity_restrictions.frame_id.at[:2].set(0),
        card_id=program.identity_restrictions.card_id.at[:2].set(0),
        source_id=program.identity_restrictions.source_id.at[:2].set(
            jnp.asarray((0, 1), dtype=jnp.int32)
        ),
        allowed_identity_mask=program.identity_restrictions.allowed_identity_mask.at[
            :2
        ].set(jnp.asarray((1, 2), dtype=jnp.uint32)),
    )
    licenses = program.action_licenses.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.action_licenses.valid.at[:2].set(True),
        positive=program.action_licenses.positive.at[:2].set(True),
        action_id=program.action_licenses.action_id.at[:2].set(
            jnp.asarray((0, 1), dtype=jnp.int32)
        ),
        classifier_id=program.action_licenses.classifier_id.at[:2].set(0),
        source_id=program.action_licenses.source_id.at[:2].set(0),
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
    program = program.replace(
        decisions=decisions,
        sources=sources,
        identity_restrictions=restrictions,
        action_licenses=licenses,
    )

    forward = solve_exact_program(program, frame_id=jnp.asarray(0))
    reverse = solve_exact_program(
        program,
        frame_id=jnp.asarray(0),
        reverse_values=True,
        most_constrained_first=True,
    )

    assert int(forward.minimum_relaxed_source_count) == 1
    assert int(forward.retained_interpretation_count) >= 3
    assert int(forward.diagnoses.count) == 2
    inactive = ~jnp.any(
        forward.diagnoses.rule_follow_mask | forward.diagnoses.rule_violation_mask,
        axis=(1, 2),
    )
    inactive_index = int(jnp.argmax(inactive))
    assert int(forward.diagnoses.guard_clause_count[inactive_index]) == 2
    assert not bool(forward.final_follow_mask[0])
    assert bool(forward.final_violation_mask[1])
    assert forward.relaxed_source_transition_index[
        forward.relaxed_source_valid
    ].tolist() == [2, 5]
    assert jax.tree_util.tree_all(jax.tree.map(jnp.array_equal, forward, reverse))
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


def test_candidate_verification_independently_rechecks_joint_constraints() -> None:
    """A completed assignment is checked against raw cardinality rows."""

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
    program = program.replace(
        identity_restrictions=restrictions,
        cardinalities=cardinalities,
    )
    satisfying = (
        jnp.full((50,), -1, dtype=jnp.int8)
        .at[:2]
        .set(jnp.asarray((0, 1), dtype=jnp.int8))
    )
    violating = satisfying.at[1].set(0)

    assert bool(verify_candidate(program, jnp.asarray(0, dtype=jnp.int32), satisfying))
    assert not bool(
        verify_candidate(program, jnp.asarray(0, dtype=jnp.int32), violating)
    )


def test_candidate_verification_rejects_an_incorrect_query_answer() -> None:
    """Candidate verification independently rechecks exact query decisions."""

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
    candidate = (
        jnp.full((50,), -1, dtype=jnp.int8)
        .at[:3]
        .set(jnp.asarray((0, 1, 1), dtype=jnp.int8))
    )
    correct_state = solve_knowledge_queries(program, initialize_solver_state(program))

    assert not bool(
        verify_candidate(
            program,
            jnp.asarray(0, dtype=jnp.int32),
            candidate,
            incorrect_state,
        )
    )
    assert bool(
        verify_candidate(
            program,
            jnp.asarray(0, dtype=jnp.int32),
            candidate,
            correct_state,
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
        answer=jnp.asarray(True),
    )

    exact_hit, exact_answer = query_cache_lookup(
        cache,
        kind=jnp.asarray(h_group_program.KnowledgeQueryKind.POSSIBLE, dtype=jnp.uint8),
        frame_id=jnp.asarray(3, dtype=jnp.int32),
        card_id=jnp.asarray(4, dtype=jnp.int32),
        identity_mask=jnp.asarray(8, dtype=jnp.uint32),
        decision_domains=state.decision_domains,
    )
    different_context = state.decision_domains.at[0].set(1)
    context_hit, _ = query_cache_lookup(
        cache,
        kind=jnp.asarray(h_group_program.KnowledgeQueryKind.POSSIBLE, dtype=jnp.uint8),
        frame_id=jnp.asarray(3, dtype=jnp.int32),
        card_id=jnp.asarray(4, dtype=jnp.int32),
        identity_mask=jnp.asarray(8, dtype=jnp.uint32),
        decision_domains=different_context,
    )
    full_cache = query_cache_store(
        cache,
        kind=jnp.asarray(h_group_program.KnowledgeQueryKind.KNOWN, dtype=jnp.uint8),
        frame_id=jnp.asarray(3, dtype=jnp.int32),
        card_id=jnp.asarray(4, dtype=jnp.int32),
        identity_mask=jnp.asarray(8, dtype=jnp.uint32),
        decision_domains=state.decision_domains,
        answer=jnp.asarray(False),
    )
    full_hit, _ = query_cache_lookup(
        full_cache,
        kind=jnp.asarray(h_group_program.KnowledgeQueryKind.KNOWN, dtype=jnp.uint8),
        frame_id=jnp.asarray(3, dtype=jnp.int32),
        card_id=jnp.asarray(4, dtype=jnp.int32),
        identity_mask=jnp.asarray(8, dtype=jnp.uint32),
        decision_domains=state.decision_domains,
    )

    assert bool(exact_hit) and bool(exact_answer)
    assert not bool(context_hit)
    assert not bool(full_hit)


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
        source_cost=jnp.asarray(1, dtype=jnp.int16),
    )
    collision_domains = state.decision_domains.at[0].set(1)

    exact_hit = residual_cache_lookup(
        cache,
        residual_hash=jnp.asarray(7, dtype=jnp.uint32),
        decision_domains=state.decision_domains,
        source_cost=jnp.asarray(1, dtype=jnp.int16),
    )
    collision_hit = residual_cache_lookup(
        cache,
        residual_hash=jnp.asarray(7, dtype=jnp.uint32),
        decision_domains=collision_domains,
        source_cost=jnp.asarray(1, dtype=jnp.int16),
    )
    full = residual_cache_store(
        cache,
        residual_hash=jnp.asarray(9, dtype=jnp.uint32),
        decision_domains=collision_domains,
        source_cost=jnp.asarray(2, dtype=jnp.int16),
    )

    assert bool(exact_hit)
    assert not bool(collision_hit)
    assert int(jnp.sum(full.valid)) == 1

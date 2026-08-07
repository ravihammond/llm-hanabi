"""Behavior tests for the fused, diagnosis-free multi-root exact solver."""

from __future__ import annotations

from dataclasses import replace

import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group import _runtime_shapes as runtime_shapes, program
from obl.obl_train.conventions.h_group.contract import (
    MAX_ACTIONS,
    MAX_TRANSITIONS,
    NUM_CLASSIFIERS,
)
from obl.obl_train.conventions.h_group.solver import solve_exact_multi_root


def _two_root_branching_program() -> program.GuardedTemporalConstraintProgram:
    """Return two roots whose action facts differ over one shared decision."""

    table_rows = [1] * len(runtime_shapes.ProgramTable)
    table_rows[runtime_shapes.ProgramTable.DECISIONS] = 1
    table_rows[runtime_shapes.ProgramTable.GUARDS] = 2
    table_rows[runtime_shapes.ProgramTable.KNOWLEDGE_FRAMES] = 4
    table_rows[runtime_shapes.ProgramTable.IDENTITY_RESTRICTIONS] = 4
    table_rows[runtime_shapes.ProgramTable.ACTION_LICENSES] = 4
    shape = replace(
        runtime_shapes.retained_runtime_shape(
            2, runtime_shapes.RetainedProjection.SELECTED
        ),
        compiler=runtime_shapes.CompilerShape(
            table_rows=tuple(table_rows),
        ),
    )
    empty = program.empty_constraint_program(shape)
    decisions = empty.decisions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=empty.decisions.valid.at[0].set(True),
        kind=empty.decisions.kind.at[0].set(program.DecisionKind.BRANCH),
        domain_size=empty.decisions.domain_size.at[0].set(2),
        domain_mask=empty.decisions.domain_mask.at[0].set(jnp.uint32(3)),
    )
    guards = empty.guards.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=empty.guards.valid.at[:2].set(True),
        decision_id=empty.guards.decision_id.at[:2].set(0),
        allowed_value_mask=empty.guards.allowed_value_mask.at[:2].set(
            jnp.asarray([1, 2], dtype=jnp.uint32)
        ),
    )
    frames = empty.knowledge_frames.replace(
        count=jnp.asarray(4, dtype=jnp.int32),
        valid=empty.knowledge_frames.valid.at[:4].set(True),
        kind=empty.knowledge_frames.kind.at[:4].set(
            jnp.asarray(
                [
                    program.KnowledgeFrameKind.ONTIC,
                    program.KnowledgeFrameKind.ONTIC,
                    program.KnowledgeFrameKind.CURRENT_ACTOR,
                    program.KnowledgeFrameKind.CURRENT_ACTOR,
                ],
                dtype=jnp.uint8,
            )
        ),
        boundary=empty.knowledge_frames.boundary.at[:4].set(
            jnp.asarray([0, 1, 0, 1], dtype=jnp.int16)
        ),
        observer_player=empty.knowledge_frames.observer_player.at[:4].set(
            jnp.asarray([1, 1, 0, 0], dtype=jnp.int8)
        ),
    )
    restrictions = empty.identity_restrictions.replace(
        count=jnp.asarray(4, dtype=jnp.int32),
        valid=empty.identity_restrictions.valid.at[:4].set(True),
        frame_id=empty.identity_restrictions.frame_id.at[:4].set(
            jnp.arange(4, dtype=jnp.int32)
        ),
        card_id=empty.identity_restrictions.card_id.at[:4].set(0),
        # The immutable outer observer supports Identity 0, while the
        # historical actor supports only Identity 1 at the same boundaries.
        allowed_identity_mask=empty.identity_restrictions.allowed_identity_mask.at[
            :4
        ].set(jnp.asarray([1, 1, 2, 2], dtype=jnp.uint32)),
    )
    licenses = empty.action_licenses.replace(
        count=jnp.asarray(4, dtype=jnp.int32),
        valid=empty.action_licenses.valid.at[:4].set(True),
        positive=empty.action_licenses.positive.at[:4].set(True),
        root_boundary=empty.action_licenses.root_boundary.at[:4].set(
            jnp.asarray([0, 0, 1, 1], dtype=jnp.int16)
        ),
        action_id=empty.action_licenses.action_id.at[:4].set(
            jnp.asarray([0, 0, 1, 1], dtype=jnp.int32)
        ),
        classifier_id=empty.action_licenses.classifier_id.at[:4].set(0),
        guard_id=empty.action_licenses.guard_id.at[:4].set(
            jnp.asarray([0, 1, 0, 1], dtype=jnp.int32)
        ),
        physical_predicate_count=(
            empty.action_licenses.physical_predicate_count.at[:4].set(1)
        ),
        physical_card_ids=empty.action_licenses.physical_card_ids.at[:4, 0].set(0),
        physical_identity_masks=(
            empty.action_licenses.physical_identity_masks.at[:4, 0].set(jnp.uint32(1))
        ),
        kind=empty.action_licenses.kind.at[:4].set(
            jnp.asarray(
                [
                    program.LicenseKind.FOLLOW,
                    program.LicenseKind.VIOLATION,
                    program.LicenseKind.VIOLATION,
                    program.LicenseKind.VIOLATION,
                ],
                dtype=jnp.uint8,
            )
        ),
    )
    return empty.replace(
        decisions=decisions,
        guards=guards,
        knowledge_frames=frames,
        identity_restrictions=restrictions,
        action_licenses=licenses,
    )


@pytest.mark.jax
def test_fused_multi_root_solve_preserves_root_specific_universal_facts() -> None:
    """Root facts use outer worlds, not conflicting historical-actor worlds."""

    compiled = _two_root_branching_program()
    legal = jnp.zeros((2, MAX_ACTIONS), dtype=jnp.bool_)
    legal = legal.at[0, 0].set(True).at[1, 1].set(True)

    result = solve_exact_multi_root(
        compiled,
        outer_observer=jnp.asarray(1, dtype=jnp.int8),
        root_valid=jnp.asarray([True, True]),
        root_boundary=jnp.asarray([0, 1], dtype=jnp.int16),
        root_actor=jnp.asarray([0, 0], dtype=jnp.int8),
        root_legal_action_mask=legal,
        root_source_transition_mask=jnp.zeros(
            (2, MAX_TRANSITIONS),
            dtype=jnp.bool_,
        ),
        disabled_source_transitions=jnp.zeros(
            (MAX_TRANSITIONS,),
            dtype=jnp.bool_,
        ),
    )

    assert result.root_valid.tolist() == [True, True]
    assert result.satisfiable.tolist() == [True, True]
    assert result.universal_final_violation.tolist() == [False, True]
    expected_rules = jnp.zeros((2, NUM_CLASSIFIERS), dtype=jnp.bool_)
    expected_rules = expected_rules.at[1, 0].set(True)
    assert jnp.array_equal(result.universal_rule_violation_mask, expected_rules)
    work = result.knowledge_work
    assert int(work.decision_choice_attempts) == 2
    assert int(work.immediately_inconsistent_choices) == 0
    assert int(work.completed_residuals) == 2
    assert int(work.per_decision_choice_attempts[0]) == 2
    assert int(work.per_decision_feasible_children[0]) == 2
    assert int(work.per_decision_completed_residuals[0]) == 2
    assert int(work.semantic_cells_attempted) > 0
    assert int(work.semantic_cells_verified) <= int(work.semantic_cells_attempted)

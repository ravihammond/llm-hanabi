"""Typed Guarded Temporal Constraint Program schema tests."""

from __future__ import annotations

from dataclasses import fields

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train import hsm


def test_program_has_one_typed_table_per_accepted_concept() -> None:
    """Joint semantic relations are represented without a universal row table."""

    manifest = hsm.generate_capacity_manifest(3)
    program = hsm.empty_constraint_program(manifest)
    table_fields = tuple(field.name for field in fields(program))

    assert table_fields == (
        "decisions",
        "guards",
        "knowledge_frames",
        "identity_restrictions",
        "knowledge_queries",
        "cardinalities",
        "focused_interpretations",
        "play_connections",
        "play_prerequisites",
        "witnesses",
        "obligations",
        "progress",
        "action_licenses",
        "sources",
        "evidence_availability",
        "provenance",
        "output_contributions",
    )
    assert [member.name for member in hsm.DecisionKind] == [
        "IDENTITY",
        "BRANCH",
        "WITNESS",
        "OWNER",
        "PROGRESS",
        "SOURCE_TRUST",
    ]
    assert [member.name for member in hsm.KnowledgeFrameKind] == [
        "ONTIC",
        "PRE_ACTION",
        "COUNTERFACTUAL_POST_CLUE",
        "CURRENT_ACTOR",
    ]
    assert [member.name for member in hsm.KnowledgeQueryKind] == [
        "POSSIBLE",
        "KNOWN",
    ]
    table_types = {type(getattr(program, field.name)) for field in fields(program)}
    assert len(table_types) == len(hsm.ProgramTable)
    assert all(table_type.__name__ != "UniversalRowTable" for table_type in table_types)


def test_empty_program_is_a_numeric_canonically_padded_pytree() -> None:
    """Every unused row is invalid with zero values or guarded sentinels."""

    manifest = hsm.generate_capacity_manifest(2)
    program = hsm.empty_constraint_program(manifest)

    hsm.validate_constraint_program(program, manifest)
    leaves = jax.tree_util.tree_leaves(program)
    assert leaves
    assert all(hasattr(leaf, "dtype") and leaf.dtype.kind in "biu" for leaf in leaves)
    for index, table in enumerate(fields(program)):
        storage = getattr(program, table.name)
        assert int(storage.count) == 0
        assert storage.valid.shape == (manifest.compiler.table_rows[index],)
        assert not bool(jnp.any(storage.valid))


def test_maximum_program_reaches_every_final_row_and_validates_references() -> None:
    """The generated maximum shape exercises all rows and child ranges."""

    manifest = hsm.generate_capacity_manifest(2)
    program = hsm.maximum_constraint_program(manifest)

    hsm.validate_constraint_program(program, manifest)
    for index, table_field in enumerate(fields(program)):
        storage = getattr(program, table_field.name)
        capacity = manifest.compiler.table_rows[index]
        assert int(storage.count) == capacity
        assert bool(storage.valid[capacity - 1])


def test_program_validation_rejects_nonprefix_validity() -> None:
    """A hole in a valid prefix is a fatal structural defect."""

    manifest = hsm.generate_capacity_manifest(2)
    program = hsm.maximum_constraint_program(manifest)
    decisions = program.decisions.replace(
        valid=program.decisions.valid.at[0].set(False)
    )

    with pytest.raises(ValueError, match="valid prefix"):
        hsm.validate_constraint_program(program.replace(decisions=decisions), manifest)


def test_program_validation_rejects_noncanonical_padding() -> None:
    """Invalid rows cannot hide data behind their validity bit."""

    manifest = hsm.generate_capacity_manifest(2)
    program = hsm.empty_constraint_program(manifest)
    decisions = program.decisions.replace(
        source_id=program.decisions.source_id.at[-1].set(0)
    )

    with pytest.raises(ValueError, match="canonical padding"):
        hsm.validate_constraint_program(program.replace(decisions=decisions), manifest)


def test_program_validation_rejects_dangling_required_reference() -> None:
    """A valid relation cannot use a sentinel for a required parent."""

    manifest = hsm.generate_capacity_manifest(2)
    program = hsm.maximum_constraint_program(manifest)
    guards = program.guards.replace(
        decision_id=program.guards.decision_id.at[0].set(-1)
    )

    with pytest.raises(ValueError, match="required reference"):
        hsm.validate_constraint_program(program.replace(guards=guards), manifest)


def test_program_validation_rejects_provenance_cycle() -> None:
    """Inherited current evidence cannot form a provenance cycle."""

    manifest = hsm.generate_capacity_manifest(2)
    program = hsm.maximum_constraint_program(manifest)
    provenance = program.provenance.replace(
        parent_count=program.provenance.parent_count.at[0].set(1),
        parent_ids=program.provenance.parent_ids.at[0, 0].set(0),
    )

    with pytest.raises(ValueError, match="acyclic"):
        hsm.validate_constraint_program(
            program.replace(provenance=provenance), manifest
        )


def test_program_validation_rejects_child_slice_overflow() -> None:
    """Ordered prerequisite and witness slices must fit their child tables."""

    manifest = hsm.generate_capacity_manifest(2)
    program = hsm.maximum_constraint_program(manifest)
    connections = program.play_connections.replace(
        prerequisite_start=program.play_connections.prerequisite_start.at[-1].set(
            program.play_prerequisites.valid.shape[0]
        )
    )

    with pytest.raises(ValueError, match="prerequisite child range"):
        hsm.validate_constraint_program(
            program.replace(play_connections=connections), manifest
        )


def test_program_validation_rejects_dangling_joint_relation_reference() -> None:
    """Every required identity, witness, owner, and progress link is checked."""

    manifest = hsm.generate_capacity_manifest(2)
    program = hsm.maximum_constraint_program(manifest)
    prerequisites = program.play_prerequisites.replace(
        identity_decision_id=program.play_prerequisites.identity_decision_id.at[0].set(
            -1
        )
    )

    with pytest.raises(ValueError, match="required reference"):
        hsm.validate_constraint_program(
            program.replace(play_prerequisites=prerequisites), manifest
        )


def test_program_validation_rejects_unknown_numeric_enum() -> None:
    """Typed rows cannot smuggle an unreviewed decision kind into the solver."""

    manifest = hsm.generate_capacity_manifest(2)
    program = hsm.maximum_constraint_program(manifest)
    decisions = program.decisions.replace(kind=program.decisions.kind.at[0].set(255))

    with pytest.raises(ValueError, match="decision kind"):
        hsm.validate_constraint_program(program.replace(decisions=decisions), manifest)

"""Typed Guarded Temporal Constraint Program schema tests."""

from __future__ import annotations

from dataclasses import fields

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group import manifests as h_group_manifests, program as h_group_program


def test_program_has_one_typed_table_per_accepted_concept() -> None:
    """Joint semantic relations are represented without a universal row table."""

    manifest = h_group_manifests.generate_capacity_manifest(3)
    program = h_group_program.empty_constraint_program(manifest)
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
    assert [member.name for member in h_group_program.DecisionKind] == [
        "IDENTITY",
        "BRANCH",
        "WITNESS",
        "OWNER",
        "PROGRESS",
        "SOURCE_TRUST",
    ]
    assert [member.name for member in h_group_program.KnowledgeFrameKind] == [
        "ONTIC",
        "PRE_ACTION",
        "COUNTERFACTUAL_POST_CLUE",
        "CURRENT_ACTOR",
    ]
    assert [member.name for member in h_group_program.KnowledgeQueryKind] == [
        "POSSIBLE",
        "KNOWN",
    ]
    table_types = {type(getattr(program, field.name)) for field in fields(program)}
    assert len(table_types) == len(h_group_manifests.ProgramTable)
    assert all(table_type.__name__ != "UniversalRowTable" for table_type in table_types)


def test_empty_program_is_a_numeric_canonically_padded_pytree() -> None:
    """Every unused row is invalid with zero values or guarded sentinels."""

    manifest = h_group_manifests.generate_capacity_manifest(2)
    program = h_group_program.empty_constraint_program(manifest)

    h_group_program.validate_constraint_program(program, manifest)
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

    manifest = h_group_manifests.generate_capacity_manifest(2)
    program = h_group_program.maximum_constraint_program(manifest)

    h_group_program.validate_constraint_program(program, manifest)
    for index, table_field in enumerate(fields(program)):
        storage = getattr(program, table_field.name)
        capacity = manifest.compiler.table_rows[index]
        assert int(storage.count) == capacity
        assert bool(storage.valid[capacity - 1])


def test_program_validation_rejects_nonprefix_validity() -> None:
    """A hole in a valid prefix is a fatal structural defect."""

    manifest = h_group_manifests.generate_capacity_manifest(2)
    program = h_group_program.maximum_constraint_program(manifest)
    decisions = program.decisions.replace(
        valid=program.decisions.valid.at[0].set(False)
    )

    with pytest.raises(ValueError, match="valid prefix"):
        h_group_program.validate_constraint_program(program.replace(decisions=decisions), manifest)


def test_program_validation_rejects_noncanonical_padding() -> None:
    """Invalid rows cannot hide data behind their validity bit."""

    manifest = h_group_manifests.generate_capacity_manifest(2)
    program = h_group_program.empty_constraint_program(manifest)
    decisions = program.decisions.replace(
        source_id=program.decisions.source_id.at[-1].set(0)
    )

    with pytest.raises(ValueError, match="canonical padding"):
        h_group_program.validate_constraint_program(program.replace(decisions=decisions), manifest)


def test_program_validation_rejects_dangling_required_reference() -> None:
    """A valid relation cannot use a sentinel for a required parent."""

    manifest = h_group_manifests.generate_capacity_manifest(2)
    program = h_group_program.maximum_constraint_program(manifest)
    guards = program.guards.replace(
        decision_id=program.guards.decision_id.at[0].set(-1)
    )

    with pytest.raises(ValueError, match="required reference"):
        h_group_program.validate_constraint_program(program.replace(guards=guards), manifest)


def test_program_validation_rejects_provenance_cycle() -> None:
    """Inherited current evidence cannot form a provenance cycle."""

    manifest = h_group_manifests.generate_capacity_manifest(2)
    program = h_group_program.maximum_constraint_program(manifest)
    provenance = program.provenance.replace(
        parent_count=program.provenance.parent_count.at[0].set(1),
        parent_ids=program.provenance.parent_ids.at[0, 0].set(0),
    )

    with pytest.raises(ValueError, match="acyclic"):
        h_group_program.validate_constraint_program(
            program.replace(provenance=provenance), manifest
        )


def test_program_validation_rejects_child_slice_overflow() -> None:
    """Ordered prerequisite and witness slices must fit their child tables."""

    manifest = h_group_manifests.generate_capacity_manifest(2)
    program = h_group_program.maximum_constraint_program(manifest)
    connections = program.play_connections.replace(
        prerequisite_start=program.play_connections.prerequisite_start.at[-1].set(
            program.play_prerequisites.valid.shape[0]
        )
    )

    with pytest.raises(ValueError, match="prerequisite child range"):
        h_group_program.validate_constraint_program(
            program.replace(play_connections=connections), manifest
        )


def test_program_validation_rejects_dangling_joint_relation_reference() -> None:
    """Every required identity, witness, owner, and progress link is checked."""

    manifest = h_group_manifests.generate_capacity_manifest(2)
    program = h_group_program.maximum_constraint_program(manifest)
    prerequisites = program.play_prerequisites.replace(
        identity_decision_id=program.play_prerequisites.identity_decision_id.at[0].set(
            -1
        )
    )

    with pytest.raises(ValueError, match="required reference"):
        h_group_program.validate_constraint_program(
            program.replace(play_prerequisites=prerequisites), manifest
        )


def test_program_validation_rejects_unknown_numeric_enum() -> None:
    """Typed rows cannot smuggle an unreviewed decision kind into the solver."""

    manifest = h_group_manifests.generate_capacity_manifest(2)
    program = h_group_program.maximum_constraint_program(manifest)
    decisions = program.decisions.replace(kind=program.decisions.kind.at[0].set(255))

    with pytest.raises(ValueError, match="decision kind"):
        h_group_program.validate_constraint_program(program.replace(decisions=decisions), manifest)


@pytest.mark.parametrize(
    ("table_name", "field_name"),
    (
        ("identity_restrictions", "card_id"),
        ("knowledge_queries", "card_id"),
        ("focused_interpretations", "focus_card_id"),
        ("play_connections", "focus_card_id"),
        ("play_prerequisites", "card_id"),
        ("witnesses", "card_id"),
    ),
)
def test_program_validation_rejects_out_of_range_stable_card_references(
    table_name: str, field_name: str
) -> None:
    """Stable Card references must fit the standard 50-card registry."""

    manifest = h_group_manifests.generate_capacity_manifest(2)
    program = h_group_program.maximum_constraint_program(manifest)
    table = getattr(program, table_name)
    invalid_table = table.replace(
        **{field_name: getattr(table, field_name).at[0].set(50)}
    )

    with pytest.raises(ValueError, match="Stable Card ID"):
        h_group_program.validate_constraint_program(
            program.replace(**{table_name: invalid_table}), manifest
        )


@pytest.mark.parametrize(
    ("field_name", "value"), (("boundary", 109), ("observer_player", 2))
)
def test_program_validation_rejects_out_of_range_knowledge_frame_coordinates(
    field_name: str, value: int
) -> None:
    """Knowledge Frames remain within the archive and selected player topology."""

    manifest = h_group_manifests.generate_capacity_manifest(2)
    program = h_group_program.maximum_constraint_program(manifest)
    frames = program.knowledge_frames
    invalid_frames = frames.replace(
        **{field_name: getattr(frames, field_name).at[0].set(value)}
    )

    with pytest.raises(ValueError, match="Knowledge Frame"):
        h_group_program.validate_constraint_program(
            program.replace(knowledge_frames=invalid_frames), manifest
        )


def test_program_validation_rejects_source_availability_before_its_transition() -> None:
    """A source cannot be available before its emitting transition completes."""

    manifest = h_group_manifests.generate_capacity_manifest(2)
    program = h_group_program.maximum_constraint_program(manifest)
    sources = program.sources.replace(
        source_transition_index=program.sources.source_transition_index.at[0].set(1),
        available_from_boundary=program.sources.available_from_boundary.at[0].set(1),
    )

    with pytest.raises(ValueError, match="source availability"):
        h_group_program.validate_constraint_program(program.replace(sources=sources), manifest)


@pytest.mark.parametrize(
    ("domain_size", "domain_mask"),
    ((0, 0), (2, 0), (2, 4), (33, 1)),
)
def test_program_validation_rejects_inconsistent_decision_domains(
    domain_size: int, domain_mask: int
) -> None:
    """Finite decisions have a nonempty mask bounded by their declared domain."""

    manifest = h_group_manifests.generate_capacity_manifest(2)
    program = h_group_program.maximum_constraint_program(manifest)
    decisions = program.decisions.replace(
        domain_size=program.decisions.domain_size.at[0].set(domain_size),
        domain_mask=program.decisions.domain_mask.at[0].set(domain_mask),
    )

    with pytest.raises(ValueError, match="decision domain"):
        h_group_program.validate_constraint_program(program.replace(decisions=decisions), manifest)


@pytest.mark.parametrize(
    ("table_name", "field_name"),
    (
        ("identity_restrictions", "allowed_identity_mask"),
        ("knowledge_queries", "identity_mask"),
        ("cardinalities", "identity_mask"),
        ("play_connections", "focus_identity_mask"),
        ("play_prerequisites", "identity_mask"),
        ("witnesses", "identity_mask"),
    ),
)
def test_program_validation_rejects_identity_masks_outside_the_identity_axis(
    table_name: str, field_name: str
) -> None:
    """Constraint identity masks are nonempty subsets of the 25 identities."""

    manifest = h_group_manifests.generate_capacity_manifest(2)
    program = h_group_program.maximum_constraint_program(manifest)
    table = getattr(program, table_name)
    invalid_table = table.replace(
        **{field_name: getattr(table, field_name).at[0].set(1 << 25)}
    )

    with pytest.raises(ValueError, match="identity mask"):
        h_group_program.validate_constraint_program(
            program.replace(**{table_name: invalid_table}), manifest
        )


@pytest.mark.parametrize(
    ("member_count", "minimum_count", "maximum_count"),
    ((50, 51, 50), (50, 0, 51)),
)
def test_program_validation_rejects_inconsistent_cardinality_bounds(
    member_count: int, minimum_count: int, maximum_count: int
) -> None:
    """Cardinality bounds form an ordered interval within the member set."""

    manifest = h_group_manifests.generate_capacity_manifest(2)
    program = h_group_program.maximum_constraint_program(manifest)
    cardinalities = program.cardinalities.replace(
        member_count=program.cardinalities.member_count.at[0].set(member_count),
        minimum_count=program.cardinalities.minimum_count.at[0].set(minimum_count),
        maximum_count=program.cardinalities.maximum_count.at[0].set(maximum_count),
    )

    with pytest.raises(ValueError, match="cardinality bounds"):
        h_group_program.validate_constraint_program(
            program.replace(cardinalities=cardinalities), manifest
        )


def test_program_validation_rejects_out_of_range_focused_action() -> None:
    """Focused interpretation actions fit the selected topology's action axis."""

    manifest = h_group_manifests.generate_capacity_manifest(2)
    program = h_group_program.maximum_constraint_program(manifest)
    focused = program.focused_interpretations.replace(
        action_id=program.focused_interpretations.action_id.at[0].set(21)
    )

    with pytest.raises(ValueError, match="focused action"):
        h_group_program.validate_constraint_program(
            program.replace(focused_interpretations=focused), manifest
        )


@pytest.mark.parametrize(
    ("kind", "target_index"),
    (
        (h_group_program.OutputKind.CARD_NOTE, 50),
        (h_group_program.OutputKind.PLAY_CONNECTION, 50),
        (h_group_program.OutputKind.OBLIGATION, 50),
        (h_group_program.OutputKind.ACTION_CLASSIFICATION, 21),
        (h_group_program.OutputKind.FOCUSED_MEANING, 21),
        (h_group_program.OutputKind.SEMANTIC_EVIDENCE, 21),
    ),
)
def test_program_validation_rejects_out_of_range_output_targets(
    kind: h_group_program.OutputKind, target_index: int
) -> None:
    """Output contributions fit their fixed HSM Result destination axes."""

    manifest = h_group_manifests.generate_capacity_manifest(2)
    program = h_group_program.maximum_constraint_program(manifest)
    outputs = program.output_contributions.replace(
        kind=program.output_contributions.kind.at[0].set(int(kind)),
        target_index=program.output_contributions.target_index.at[0].set(target_index),
    )

    with pytest.raises(ValueError, match="output target"):
        h_group_program.validate_constraint_program(
            program.replace(output_contributions=outputs), manifest
        )


def test_program_validation_rejects_guard_values_outside_its_decision_domain() -> None:
    """A guard cannot admit a value absent from its referenced decision."""

    manifest = h_group_manifests.generate_capacity_manifest(2)
    program = h_group_program.maximum_constraint_program(manifest)
    guards = program.guards.replace(
        allowed_value_mask=program.guards.allowed_value_mask.at[0].set(4)
    )

    with pytest.raises(ValueError, match="guard value mask"):
        h_group_program.validate_constraint_program(program.replace(guards=guards), manifest)

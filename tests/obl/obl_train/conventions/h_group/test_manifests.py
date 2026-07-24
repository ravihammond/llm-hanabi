"""Generated structural-capacity manifest tests for the canonical HSM."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from obl.obl_train.conventions.h_group import manifests as h_group_manifests, program as h_group_program
from obl.obl_train.conventions.h_group.manifests import (
    COMPILER_MANIFEST,
    PROPAGATOR_MANIFEST,
    CacheCapacities,
    account_pytree_bytes,
    allocate_solver_storage,
    validate_manifest_registry,
    render_capacity_manifest_artifact,
)


@pytest.mark.parametrize(
    ("num_players", "hand_size", "action_count"),
    ((2, 5, 21), (3, 5, 31), (4, 4, 39), (5, 4, 49)),
)
def test_capacity_manifests_cover_every_supported_topology(
    num_players: int,
    hand_size: int,
    action_count: int,
) -> None:
    """Compiler and solver shapes are reproducible topology consequences."""

    manifest = h_group_manifests.generate_capacity_manifest(num_players)

    assert manifest.topology.num_players == num_players
    assert manifest.topology.hand_size == hand_size
    assert manifest.topology.action_count == action_count
    assert len(manifest.compiler.table_rows) == len(h_group_manifests.ProgramTable)
    assert all(rows > 0 for rows in manifest.compiler.table_rows)
    assert (
        manifest.solver.decision_domains
        == manifest.compiler.table_rows[h_group_manifests.ProgramTable.DECISIONS]
    )
    assert manifest.solver.dfs_frames == manifest.solver.decision_domains + 1
    assert manifest.solver.propagation_queue_slots > 0
    assert manifest.solver.trail_entries > 0
    assert manifest.solver.gcc_card_slots == 50
    assert manifest.solver.gcc_identity_slots == 25
    assert manifest.program_bytes.total > 0
    assert manifest.solver_bytes.total > 0


def test_shared_manifest_is_the_elementwise_topology_maximum() -> None:
    """One shared compiled layout safely covers all supported player counts."""

    manifests = tuple(
        h_group_manifests.generate_capacity_manifest(players) for players in range(2, 6)
    )
    shared = h_group_manifests.generate_shared_capacity_manifest()

    assert shared.compiler.table_rows == tuple(
        max(manifest.compiler.table_rows[index] for manifest in manifests)
        for index in range(len(h_group_manifests.ProgramTable))
    )
    assert shared.solver.decision_domains == max(
        manifest.solver.decision_domains for manifest in manifests
    )
    assert shared.solver.propagation_queue_slots >= max(
        manifest.solver.propagation_queue_slots for manifest in manifests
    )


def test_frame_local_relations_cover_every_five_player_knowledge_frame() -> None:
    """Every frame can own restrictions, exact queries, and source availability."""

    manifest = h_group_manifests.generate_capacity_manifest(5)

    assert manifest.compiler.table_rows[h_group_manifests.ProgramTable.IDENTITY_RESTRICTIONS] == (
        109 * 50 + 109 * 5 * 4 * 50 + 49 * 4
    )
    assert (
        manifest.compiler.table_rows[h_group_manifests.ProgramTable.KNOWLEDGE_QUERIES]
        == 109 * 5 * 4 * 50 * 2
    )
    assert (
        manifest.compiler.table_rows[h_group_manifests.ProgramTable.EVIDENCE_AVAILABILITY]
        == 108 * 109 * 5 * 4
    )


@pytest.mark.parametrize("num_players", (1, 6))
def test_manifest_generation_rejects_unsupported_topologies(num_players: int) -> None:
    """A manifest cannot silently assign shapes to nonstandard topologies."""

    with pytest.raises(ValueError, match="two to five"):
        h_group_manifests.generate_capacity_manifest(num_players)


def test_reviewed_sites_have_exactly_one_manifest_entry() -> None:
    """Missing and duplicate compiler or propagator sites fail statically."""

    manifest = h_group_manifests.generate_capacity_manifest(5)
    validate_manifest_registry(COMPILER_MANIFEST, PROPAGATOR_MANIFEST, manifest)

    with pytest.raises(ValueError, match="exactly one compiler"):
        validate_manifest_registry(
            COMPILER_MANIFEST[:-1], PROPAGATOR_MANIFEST, manifest
        )
    with pytest.raises(ValueError, match="exactly one compiler"):
        validate_manifest_registry(
            COMPILER_MANIFEST + (COMPILER_MANIFEST[0],),
            PROPAGATOR_MANIFEST,
            manifest,
        )
    with pytest.raises(ValueError, match="exactly one propagator"):
        validate_manifest_registry(
            COMPILER_MANIFEST,
            PROPAGATOR_MANIFEST[:-1],
            manifest,
        )


def test_manifest_byte_accounting_matches_actual_fixed_shape_pytrees() -> None:
    """Documented dtype bytes are measured from allocated program and solver leaves."""

    manifest = h_group_manifests.generate_capacity_manifest(2)
    program = h_group_program.maximum_constraint_program(manifest)
    solver = allocate_solver_storage(manifest)

    assert account_pytree_bytes(program) == manifest.program_bytes
    assert account_pytree_bytes(solver) == manifest.solver_bytes


@pytest.mark.parametrize(
    "caches",
    (
        CacheCapacities(),
        CacheCapacities(knowledge_queries=1, merges=1, results=1, indexes=1),
        CacheCapacities(knowledge_queries=7, merges=3, results=2, indexes=5),
    ),
)
def test_optional_cache_shapes_do_not_change_correctness_capacities(
    caches: CacheCapacities,
) -> None:
    """Disabled, undersized, and normal caches share the exact uncached bounds."""

    uncached = h_group_manifests.generate_capacity_manifest(4)
    configured = h_group_manifests.generate_capacity_manifest(4, caches=caches)

    assert configured.compiler == uncached.compiler
    assert configured.solver == uncached.solver
    assert configured.program_bytes == uncached.program_bytes
    assert configured.solver_bytes == uncached.solver_bytes
    assert configured.caches == caches


def test_manifest_validation_rejects_unrepresentable_declared_multiplicity() -> None:
    """A child/reference arity cannot exceed its generated table range."""

    manifest = h_group_manifests.generate_capacity_manifest(2)
    invalid = replace(
        COMPILER_MANIFEST[0],
        child_reference_arity=manifest.compiler.table_rows[COMPILER_MANIFEST[0].table]
        + 1,
    )

    with pytest.raises(ValueError, match="reference multiplicity"):
        validate_manifest_registry(
            (invalid,) + COMPILER_MANIFEST[1:],
            PROPAGATOR_MANIFEST,
            manifest,
        )


def test_generated_artifact_is_reproducible_and_documents_each_topology() -> None:
    """The checked-in manifest records row and dtype-byte totals from source."""

    rendered = render_capacity_manifest_artifact()
    artifact = json.loads(rendered)
    checked_in = Path("docs/reference/hsm-capacity-manifests.json").read_text()

    assert rendered == render_capacity_manifest_artifact()
    assert rendered == checked_in
    assert tuple(artifact["topologies"]) == ("2", "3", "4", "5")
    assert tuple(artifact["topologies"]["2"]["compiler_rows"]) == tuple(
        table.name for table in h_group_manifests.ProgramTable
    )
    assert artifact["topologies"]["5"]["program_bytes"]["total"] > 0
    assert artifact["topologies"]["5"]["solver_bytes"]["by_dtype"]["int32"] > 0

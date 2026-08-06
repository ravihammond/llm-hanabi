"""Generated structural-capacity manifest tests for the canonical HSM."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from obl.obl_train.conventions.h_group import (
    manifests as h_group_manifests,
    program as h_group_program,
)
from obl.obl_train.conventions.h_group.manifests import (
    COMPILER_MANIFEST,
    PROPAGATOR_MANIFEST,
    CacheCapacities,
    account_pytree_bytes,
    allocate_correctness_storage,
    allocate_solver_storage,
    validate_manifest_registry,
    render_capacity_manifest_artifact,
)
from obl.obl_train.conventions.h_group.identity import (
    CANONICAL_SEMANTIC_PROGRAM_ID,
)


@pytest.mark.parametrize(
    (
        "num_players",
        "hand_size",
        "action_count",
        "max_transitions",
        "max_boundaries",
    ),
    (
        (2, 5, 21, 89, 90),
        (3, 5, 31, 80, 81),
        (4, 4, 39, 79, 80),
        (5, 4, 49, 72, 73),
    ),
)
def test_capacity_manifests_cover_every_supported_topology(
    num_players: int,
    hand_size: int,
    action_count: int,
    max_transitions: int,
    max_boundaries: int,
) -> None:
    """Compiler and solver shapes are reproducible topology consequences."""

    manifest = h_group_manifests.generate_capacity_manifest(num_players)

    assert manifest.topology.num_players == num_players
    assert manifest.topology.hand_size == hand_size
    assert manifest.topology.action_count == action_count
    assert manifest.topology.max_transitions == max_transitions
    assert manifest.topology.max_boundaries == max_boundaries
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
        h_group_manifests.generate_capacity_manifest(
            players,
            output_mode=h_group_manifests.OutputMode.SELECTED_ACTION,
        )
        for players in range(2, 6)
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


def test_short_history_action_licenses_use_reachable_root_actions() -> None:
    """Short-history guarded rows follow reviewed root and relation bounds."""

    manifest = h_group_manifests.generate_capacity_manifest(
        3,
        output_mode=h_group_manifests.OutputMode.FULL_DIAGNOSTIC,
        target_boundary=7,
        evidence_boundary=7,
    )

    assert manifest.compiler.table_rows[
        h_group_manifests.ProgramTable.ACTION_LICENSES
    ] == 9_189
    assert manifest.compiler.table_rows[
        h_group_manifests.ProgramTable.PREDICATE_FORMULAS
    ] == 400
    assert manifest.compiler.table_rows[
        h_group_manifests.ProgramTable.OUTPUT_CONTRIBUTIONS
    ] == 1_142


def test_conditional_geometry_licenses_cover_every_guarded_rule_delta() -> None:
    """One selected clue can fork every rule for each hand-slot condition."""

    assert h_group_manifests.conditional_geometry_action_license_count(5) == 90
    assert h_group_manifests.conditional_geometry_action_license_count(4) == 72


def test_frame_local_relations_cover_every_five_player_knowledge_frame() -> None:
    """Every frame can own restrictions, exact queries, and source availability."""

    manifest = h_group_manifests.generate_capacity_manifest(5)

    ontic_restrictions = 73 * 50
    observer_restrictions = 73 * 5 * 4 * 50
    # Every historical root retains one accepted clue, while only the current
    # root can expose all forty clue actions.
    counterfactual_clue_restrictions = (72 + 40) * 4
    assert manifest.compiler.table_rows[
        h_group_manifests.ProgramTable.IDENTITY_RESTRICTIONS
    ] == (ontic_restrictions + observer_restrictions + counterfactual_clue_restrictions)
    assert (
        manifest.compiler.table_rows[h_group_manifests.ProgramTable.KNOWLEDGE_QUERIES]
        == 73 * 5 * 4 * 50 * 2
    )
    assert (
        manifest.compiler.table_rows[
            h_group_manifests.ProgramTable.EVIDENCE_AVAILABILITY
        ]
        == 72 * 73 * 5 * 4
    )


def test_unreachable_history_superset_requires_the_explicit_generator() -> None:
    """The legacy 108/109 archive shape cannot masquerade as reachable play."""

    reachable = h_group_manifests.generate_capacity_manifest(2)
    superset = (
        h_group_manifests.generate_unreachable_history_superset_capacity_manifest()
    )

    assert (reachable.topology.max_transitions, reachable.topology.max_boundaries) == (
        89,
        90,
    )
    assert (superset.topology.max_transitions, superset.topology.max_boundaries) == (
        108,
        109,
    )


def test_manifest_identity_and_static_executable_key_cover_every_static_contract() -> (
    None
):
    """Output, workload, scheduling, and instrumentation cannot share a key."""

    full = h_group_manifests.generate_capacity_manifest(
        3,
        output_mode=h_group_manifests.OutputMode.FULL_DIAGNOSTIC,
    )
    selected = h_group_manifests.generate_capacity_manifest(
        3,
        output_mode=h_group_manifests.OutputMode.SELECTED_ACTION,
    )
    workload = h_group_manifests.WorkloadShape(batch_size=8, lane_count=4)
    scheduler = h_group_manifests.SchedulerShape(active_work_window=1)
    key = h_group_manifests.build_static_executable_key(
        selected,
        workload=workload,
        scheduler=scheduler,
        instrumentation_mode=h_group_manifests.InstrumentationMode.DISABLED,
    )

    assert full.manifest_id.startswith("hsm-capacity-v3:sha256:")
    assert len(full.manifest_id.rsplit(":", 1)[1]) == 64
    assert full.manifest_id != selected.manifest_id
    assert key.topology_id == "standard-hanabi-3p"
    assert key.semantic_program_id == CANONICAL_SEMANTIC_PROGRAM_ID
    assert key.semantic_program_id.startswith("sha256:")
    assert len(key.semantic_program_id) == len("sha256:") + 64
    assert key.output_mode is h_group_manifests.OutputMode.SELECTED_ACTION
    assert key.workload == workload
    assert key.scheduler == scheduler
    assert key.instrumentation_mode is h_group_manifests.InstrumentationMode.DISABLED
    assert key.capacity_manifest_id == selected.manifest_id


def test_scheduler_shape_enforces_the_reviewed_static_work_arena_ceiling() -> None:
    """The 32-lane compiled arena is accepted and no wider shape is implicit."""

    maximum = h_group_manifests.SchedulerShape(
        active_work_window=h_group_manifests.MAX_ACTIVE_WORK_WINDOW
    )

    assert maximum.active_work_window == h_group_manifests.MAX_ACTIVE_WORK_WINDOW == 32
    with pytest.raises(ValueError, match="reviewed static ceiling"):
        h_group_manifests.SchedulerShape(active_work_window=33)


def test_selected_action_manifest_omits_every_diagnostic_structure() -> None:
    """The policy fast path carries witnesses, never diagnostic payload tables."""

    selected = h_group_manifests.generate_capacity_manifest(
        4,
        output_mode=h_group_manifests.OutputMode.SELECTED_ACTION,
    )
    full = h_group_manifests.generate_capacity_manifest(
        4,
        output_mode=h_group_manifests.OutputMode.FULL_DIAGNOSTIC,
    )

    assert selected.correctness.diagnoses == 0
    assert selected.correctness.materialized_diagnoses == 0
    assert selected.correctness.guard_clauses_per_diagnosis == 0
    assert selected.correctness.full_signatures == 0
    assert selected.correctness.symbolic_diagnosis_guards == 0
    assert selected.correctness.consensus_rows == 0
    assert selected.correctness.diagnostic_payload_rows == 0
    assert full.correctness.diagnoses > 0
    assert full.correctness.materialized_diagnoses == 96
    assert full.correctness.guard_clauses_per_diagnosis == 512
    assert full.correctness.full_signatures == 96
    assert full.correctness.diagnoses > full.correctness.full_signatures
    assert full.correctness.symbolic_diagnosis_guards == 96 * 512 * 50
    assert full.correctness.symbolic_diagnosis_guards < full.correctness.diagnoses
    assert full.correctness.consensus_rows > 0
    assert full.correctness.diagnostic_payload_rows > 0
    assert full.fixed_device_feasible is False
    assert selected.fixed_device_feasible is True


def test_static_executable_key_rejects_noncanonical_program_identity() -> None:
    """A cache key cannot name a program other than the numeric result program."""

    manifest = h_group_manifests.generate_capacity_manifest(2)

    with pytest.raises(ValueError, match="canonical SHA-256"):
        h_group_manifests.build_static_executable_key(
            manifest,
            semantic_program_id="level-1",
            workload=h_group_manifests.WorkloadShape(batch_size=1, lane_count=1),
            scheduler=h_group_manifests.SchedulerShape(active_work_window=1),
            instrumentation_mode=h_group_manifests.InstrumentationMode.DISABLED,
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
    """Every byte total is measured from an actually allocated numeric pytree."""

    for output_mode in h_group_manifests.OutputMode:
        manifest = h_group_manifests.generate_capacity_manifest(
            2,
            output_mode=output_mode,
        )
        program = h_group_program.maximum_constraint_program(manifest)
        solver = allocate_solver_storage(manifest)
        correctness = allocate_correctness_storage(
            manifest.topology,
            output_mode,
            manifest.correctness,
        )

        assert account_pytree_bytes(program) == manifest.program_bytes
        assert account_pytree_bytes(solver) == manifest.solver_bytes
        assert account_pytree_bytes(correctness) == manifest.correctness_bytes


def test_full_storage_owns_exact_bounded_guards_and_both_outcome_branches() -> None:
    """The 96×512 guard decision is real storage, not scalar arithmetic."""

    manifest = h_group_manifests.generate_capacity_manifest(
        5,
        output_mode=h_group_manifests.OutputMode.FULL_DIAGNOSTIC,
    )
    storage = allocate_correctness_storage(
        manifest.topology,
        manifest.output_mode,
        manifest.correctness,
    )

    assert storage.output.diagnoses.valid.shape == (96,)
    assert storage.output.diagnoses.physical_guard.valid.shape == (96, 512)
    assert storage.output.diagnoses.physical_guard.card_valid.shape == (96, 512, 50)
    assert storage.output.diagnoses.physical_guard.identity_domain_mask.shape == (
        96,
        512,
        50,
    )
    assert storage.failure.capacity_manifest_id.shape == (32,)
    assert storage.failure.unsatisfiable_core.valid.shape == (89,)
    assert storage.failure.invariant_failure.valid.ndim == 1
    assert storage.work_arena_active.shape == (32,)
    assert storage.work_arena_base_depth.shape == (32,)
    assert storage.work_arena_depth.shape == (32,)
    assert storage.work_arena_decision_domains.shape == (
        32,
        manifest.solver.decision_domains,
    )
    assert storage.work_arena_guard_status.shape == (
        32,
        manifest.correctness.guard_rows,
    )
    assert storage.work_arena_consistent.shape == (32,)
    assert storage.work_arena_cursor.shape == (
        32,
        manifest.solver.decision_domains,
    )
    assert storage.work_arena_trail_domain.shape == (
        32,
        manifest.solver.decision_domains,
    )
    assert storage.work_arena_peak_active.shape == ()
    assert storage.work_arena_fork_count.shape == ()
    assert storage.work_arena_backpressure_count.shape == ()
    assert manifest.correctness.diagnoses > 32
    assert manifest.correctness_bytes.total < 250_000_000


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
    assert configured.correctness == uncached.correctness
    assert configured.program_bytes == uncached.program_bytes
    assert configured.solver_bytes == uncached.solver_bytes
    assert configured.correctness_bytes == uncached.correctness_bytes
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
    assert artifact["schema_version"] == 3
    assert tuple(artifact["topologies"]) == ("2", "3", "4", "5")
    two_player = artifact["topologies"]["2"]["full-diagnostic"]
    selected = artifact["topologies"]["2"]["selected-action"]
    assert two_player["topology"]["max_transitions"] == 89
    assert two_player["topology"]["max_boundaries"] == 90
    assert set(two_player["compiler_rows"]) == {
        table.name for table in h_group_manifests.ProgramTable
    }
    assert two_player["manifest_id"].startswith("hsm-capacity-v3:sha256:")
    assert selected["correctness"]["diagnoses"] == 0
    assert (
        artifact["unreachable_history_superset"]["topology"]["max_transitions"] == 108
    )
    assert artifact["unreachable_history_superset"]["topology"]["max_boundaries"] == 109
    assert artifact["topologies"]["5"]["full-diagnostic"]["program_bytes"]["total"] > 0
    assert (
        artifact["topologies"]["5"]["full-diagnostic"]["solver_bytes"]["by_dtype"][
            "int32"
        ]
        > 0
    )


def test_generated_coverage_report_accounts_for_all_reviewed_structures() -> None:
    """A checked-in generated report detects an uncovered correctness family."""

    rendered = h_group_manifests.render_capacity_manifest_coverage_report()
    report = json.loads(rendered)
    checked_in = Path("docs/reference/hsm-capacity-manifest-coverage.json").read_text()

    assert rendered == checked_in
    assert report["schema_version"] == 3
    assert report["complete"] is True
    assert set(report["compiler_emission_sites"]) == {
        site.name for site in h_group_manifests.CompilerEmissionSite
    }
    assert set(report["solver_propagator_sites"]) == {
        site.name for site in h_group_manifests.PropagatorSite
    }
    assert set(report["correctness_structures"]) == set(
        h_group_manifests.CorrectnessCapacities.__dataclass_fields__
    )
    assert tuple(report["correctness_structures"]) == (
        h_group_manifests.REQUIRED_CORRECTNESS_STRUCTURES
    )

"""Offline proofs for retained H-Group runtime shapes."""

from __future__ import annotations

import pytest

from obl.obl_train.conventions.h_group.solver.capacities import (
    ProgramTable,
    RetainedProjection,
    retained_runtime_shape,
)
from tests.obl.obl_train.conventions.h_group.capacity_proof_oracle import (
    REVIEWED_EMISSION_SITE_COUNT,
    compiler_row_minima,
    mistaken_action_fixed_point_bounds,
)

_TOPOLOGY_PROOFS = (
    # players, hand, actions including NOOP, transitions, boundaries
    (2, 5, 21, 89, 90),
    (3, 5, 31, 80, 81),
    (4, 4, 39, 79, 80),
    (5, 4, 49, 72, 73),
)


@pytest.mark.parametrize(
    ("players", "hand_size", "action_count", "max_transitions", "max_boundaries"),
    _TOPOLOGY_PROOFS,
)
def test_retained_shapes_cover_maximum_profiler_coordinates(
    players: int,
    hand_size: int,
    action_count: int,
    max_transitions: int,
    max_boundaries: int,
) -> None:
    """Cover each maximum topology coordinate with both retained shapes."""

    selected = retained_runtime_shape(players, RetainedProjection.SELECTED)
    profiler = retained_runtime_shape(players, RetainedProjection.PROFILER)

    assert (
        selected.topology.num_players,
        selected.topology.hand_size,
        selected.topology.action_count,
        selected.topology.max_transitions,
        selected.topology.max_boundaries,
    ) == (players, hand_size, action_count, max_transitions, max_boundaries)
    assert selected.history.target_bound == max_transitions
    assert selected.history.evidence_bound == max_transitions
    assert profiler.history == selected.history
    assert profiler.topology.num_players == players
    assert profiler.topology.max_boundaries == max_boundaries


@pytest.mark.parametrize("players", range(2, 6))
@pytest.mark.parametrize("projection", tuple(RetainedProjection))
def test_offline_proof_covers_each_retained_projection_family(
    players: int,
    projection: RetainedProjection,
) -> None:
    """Retained rows cover independently derived compiler emission domains."""

    retained = retained_runtime_shape(players, projection)
    proven = compiler_row_minima(
        players,
        selected=projection is RetainedProjection.SELECTED,
    )

    assert len(proven) == len(ProgramTable)
    assert all(
        runtime_rows >= proven_rows
        for runtime_rows, proven_rows in zip(
            retained.compiler.table_rows,
            proven,
            strict=True,
        )
    )


def test_offline_proof_accounts_for_every_reviewed_emission_site() -> None:
    """The proof inventory remains complete after manifest deletion."""

    assert REVIEWED_EMISSION_SITE_COUNT == 34


@pytest.mark.parametrize("players", range(2, 6))
def test_mistaken_action_fixed_point_is_bounded_for_each_topology(
    players: int,
) -> None:
    """Prove monotone Source growth and termination without layout contracts."""

    proof = mistaken_action_fixed_point_bounds(players)
    selected = retained_runtime_shape(players, RetainedProjection.SELECTED)
    profiler = retained_runtime_shape(players, RetainedProjection.PROFILER)

    assert proof.accepted_action_bound == selected.topology.max_transitions
    assert proof.retractable_source_bound <= proof.accepted_action_bound
    assert proof.fixed_point_pass_bound == proof.retractable_source_bound + 1
    assert proof.fixed_point_pass_bound <= selected.topology.max_boundaries
    assert proof.fixed_point_pass_bound <= profiler.topology.max_boundaries
    assert proof.dependency_propagation_bound == 6
    assert (
        selected.compiler.table_rows[ProgramTable.SOURCES]
        >= proof.retractable_source_bound
    )
    assert (
        profiler.compiler.table_rows[ProgramTable.SOURCES]
        >= proof.retractable_source_bound
    )

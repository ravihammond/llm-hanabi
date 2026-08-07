"""Offline proofs for retained H-Group runtime shapes."""

from __future__ import annotations

import pytest

from obl.obl_train.conventions.h_group._runtime_shapes import (
    ProgramTable,
    RetainedProjection,
    retained_runtime_shape,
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
def test_private_bounds_cover_both_retained_projection_families(players: int) -> None:
    """Retained numeric bounds cover selected and complete-catalogue work."""

    selected = retained_runtime_shape(players, RetainedProjection.SELECTED)
    profiler = retained_runtime_shape(players, RetainedProjection.PROFILER)

    assert len(selected.compiler.table_rows) == len(ProgramTable)
    assert all(rows > 0 for rows in selected.compiler.table_rows)
    assert all(
        profiler_rows >= selected_rows
        for profiler_rows, selected_rows in zip(
            profiler.compiler.table_rows,
            selected.compiler.table_rows,
            strict=True,
        )
    )

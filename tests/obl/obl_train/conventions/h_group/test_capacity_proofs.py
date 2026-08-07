"""Offline proofs for retained H-Group runtime shapes."""

from __future__ import annotations

import pytest

from obl.obl_train.conventions.h_group._runtime_shapes import (
    RetainedProjection,
    retained_runtime_shape,
)
from obl.obl_train.conventions.h_group.manifests import (
    generate_fixed_profile_catalogue_manifest,
    generate_fixed_selected_action_manifest,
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
def test_offline_generator_proves_each_retained_projection_family(
    players: int,
    projection: RetainedProjection,
) -> None:
    """Prove each retained family feasible without freezing allocator layout."""

    generated = (
        generate_fixed_selected_action_manifest(players)
        if projection is RetainedProjection.SELECTED
        else generate_fixed_profile_catalogue_manifest(players)
    )
    retained = retained_runtime_shape(players, projection)

    proven_geometry = generated.topology
    retained_geometry = retained.topology
    assert (
        retained_geometry.num_players,
        retained_geometry.hand_size,
        retained_geometry.action_count,
        retained_geometry.max_transitions,
        retained_geometry.max_boundaries,
    ) == (
        proven_geometry.num_players,
        proven_geometry.hand_size,
        proven_geometry.action_count,
        proven_geometry.max_transitions,
        proven_geometry.max_boundaries,
    )
    # Runtime rows may grow without changing the private layout contract, but
    # none may fall below its independently generated emission-domain proof.
    assert all(
        runtime_rows >= proven_rows
        for runtime_rows, proven_rows in zip(
            retained.compiler.table_rows,
            generated.compiler.table_rows,
            strict=True,
        )
    )
    assert generated.topology.num_players == players
    assert generated.history.target_bound == generated.topology.max_transitions
    assert generated.history.evidence_bound == generated.topology.max_transitions
    assert generated.correctness.materialized_diagnoses == 0
    assert generated.correctness.diagnostic_payload_rows == 0
    assert generated.fixed_device_feasible

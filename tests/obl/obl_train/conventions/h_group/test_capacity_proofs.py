"""Offline proofs for retained H-Group runtime shapes."""

from __future__ import annotations

from dataclasses import fields

import pytest

from obl.obl_train.conventions.h_group._runtime_shapes import (
    RetainedProjection,
    retained_runtime_shape,
)
from obl.obl_train.conventions.h_group.manifests import (
    generate_fixed_profile_catalogue_manifest,
    generate_fixed_selected_action_manifest,
)
from obl.obl_train.conventions.h_group.profile import ProfileConfig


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
    """Every supported topology has one compact shape at its public boundary."""

    selected = retained_runtime_shape(players, RetainedProjection.SELECTED)
    profiler = retained_runtime_shape(players, RetainedProjection.PROFILER)

    assert tuple(field.name for field in fields(selected)) == (
        "topology",
        "history",
        "compiler",
        "solver",
        "correctness",
        "caches",
    )
    assert selected.topology == profiler.topology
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
    assert selected.correctness.diagnoses == 0
    assert profiler.correctness.diagnoses == 0

    config = ProfileConfig(
        replay_boundary=max_transitions,
        preset_action_ids=(0,) * max_transitions,
        num_players=players,
    )
    assert config.replay_boundary + 1 == max_boundaries


@pytest.mark.parametrize("players", range(2, 6))
@pytest.mark.parametrize("projection", tuple(RetainedProjection))
def test_generated_runtime_rows_match_offline_capacity_proofs(
    players: int,
    projection: RetainedProjection,
) -> None:
    """Retained numeric constants stay equal to the offline proof generator."""

    generated = (
        generate_fixed_selected_action_manifest(players)
        if projection is RetainedProjection.SELECTED
        else generate_fixed_profile_catalogue_manifest(players)
    )
    retained = retained_runtime_shape(players, projection)

    assert retained.topology == generated.topology
    assert retained.history == generated.history
    assert retained.compiler == generated.compiler
    assert retained.solver == generated.solver
    assert retained.correctness == generated.correctness
    assert retained.caches == generated.caches

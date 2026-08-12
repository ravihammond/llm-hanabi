"""Canonical authority-normalization and replay behavior tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group import runtime as h_group_runtime
from obl.obl_train.conventions.h_group.replay.archive import ArchiveReplay
from obl.obl_train.conventions.h_group.replay.normalization import (
    JAXMARLHSMAdapter,
    canonical_transition_from_action_id,
)
from obl.obl_train.conventions.h_group.replay.state import (
    CardZone,
    GroundedRepair,
    ReplayBoundaryRef,
)
from tests.obl.obl_train.conventions.h_group.replay_fixtures import (
    ReplayScenarioBuilder,
)


def _standard_deck() -> list[tuple[int, int]]:
    return [
        (color, rank)
        for color in range(5)
        for rank, copies in enumerate((3, 2, 2, 2, 1))
        for _ in range(copies)
    ]


@pytest.mark.parametrize("action_id", (0, 5, 10, 15))
def test_canonical_action_normalization_matches_under_jit(action_id: int) -> None:
    """Eager and transformed calls expose identical canonical transition facts."""

    history = ReplayScenarioBuilder().initialize_history(
        generation_id=34,
        deck_order=_standard_deck(),
        num_players=2,
    )

    eager = canonical_transition_from_action_id(history.archive, action_id)
    transformed = jax.jit(canonical_transition_from_action_id)(
        history.archive,
        jnp.asarray(action_id, dtype=jnp.int32),
    )

    assert jax.tree_util.tree_all(jax.tree.map(jnp.array_equal, eager, transformed))


def test_replay_preserves_stable_card_ids_across_slots_and_zones() -> None:
    """Stable Card IDs retain registry identity from deck birth through play."""

    replay = ArchiveReplay()
    builder = ReplayScenarioBuilder(replay)
    history = builder.initialize_history(
        generation_id=33,
        deck_order=_standard_deck(),
        num_players=2,
    )
    boundary_zero = replay.replay_boundary(
        history.archive,
        ReplayBoundaryRef(
            generation_id=jnp.asarray(33, dtype=jnp.uint32),
            boundary=jnp.asarray(0, dtype=jnp.int16),
        ),
    )

    # Stable Card 0 starts in player zero's oldest slot. Stable Card 10 is the
    # next physical deck entry and has not yet been born into the registry.
    assert int(boundary_zero.hand_card_ids[0, 0]) == 0
    assert int(boundary_zero.card_zone[0]) == CardZone.HAND
    assert not bool(boundary_zero.card_valid[10])
    assert int(boundary_zero.card_zone[10]) == CardZone.UNBORN

    after_play = jax.jit(JAXMARLHSMAdapter(replay).record_action_archive)(
        history.archive,
        jnp.asarray(5, dtype=jnp.int32),
    )
    boundary_one = replay.replay_boundary(
        after_play,
        ReplayBoundaryRef(
            generation_id=jnp.asarray(33, dtype=jnp.uint32),
            boundary=jnp.asarray(1, dtype=jnp.int16),
        ),
    )

    # The played card keeps ID 0 in the Firework zone, the replacement keeps
    # its deterministic deck identity as ID 10, and surviving IDs shift slots
    # without being renumbered.
    assert int(boundary_one.card_zone[0]) == CardZone.FIREWORK
    assert bool(boundary_one.card_valid[10])
    assert int(boundary_one.card_zone[10]) == CardZone.HAND
    assert boundary_one.hand_card_ids[0].tolist() == [1, 2, 3, 4, 10]
    assert int(boundary_one.generation_id) == 33
    assert int(boundary_one.boundary) == 1

    discard = canonical_transition_from_action_id(after_play, 0)
    after_discard = replay.record_transition(after_play, discard)
    boundary_two = replay.replay_boundary(
        after_discard,
        ReplayBoundaryRef(
            generation_id=jnp.asarray(33, dtype=jnp.uint32),
            boundary=jnp.asarray(2, dtype=jnp.int16),
        ),
    )
    discarded_card_id = int(after_discard.transition_card_id[1])
    assert discarded_card_id == 5
    assert int(boundary_two.card_zone[discarded_card_id]) == CardZone.DISCARD


def test_replay_admits_only_physically_consistent_grounded_repairs() -> None:
    """Grounded restrictions are generation-scoped and physically validated."""

    replay = ArchiveReplay()
    history = ReplayScenarioBuilder(replay).initialize_history(
        generation_id=6,
        deck_order=_standard_deck(),
        num_players=2,
    )
    identity = 0  # The worked standard Deck Order begins with red rank one.
    repair = GroundedRepair(
        generation_id=jnp.asarray(6, dtype=jnp.uint32),
        available_from_boundary=jnp.asarray(0, dtype=jnp.int16),
        card_id=jnp.asarray(0, dtype=jnp.int8),
        allowed_identity_mask=jnp.asarray(1 << identity, dtype=jnp.uint32),
        excluded_identity_mask=jnp.asarray(0, dtype=jnp.uint32),
    )

    repaired = replay.admit_grounded_repair(history.archive, repair)
    outcome = h_group_runtime.evaluate_h_group_selected_action(
        h_group_runtime.HGroupLaneState(archive=repaired),
        selected_action_id=jnp.asarray(5, dtype=jnp.int8),
        num_players=2,
    )

    assert bool(outcome.follows)
    assert not bool(outcome.violates)
    with pytest.raises(ValueError, match="inconsistent empty domain"):
        replay.admit_grounded_repair(
            history.archive,
            repair.replace(
                allowed_identity_mask=jnp.asarray(
                    1 << ((identity + 1) % 25), dtype=jnp.uint32
                )
            ),
        )

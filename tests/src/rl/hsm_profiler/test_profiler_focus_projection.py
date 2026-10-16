# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Resolve supplied alternative references without generating clue meanings."""

import jax
import numpy as np
import pytest

from rl.conventions.h_group import game_topology
from rl.hsm_profiler import snapshot
from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.hsm_profiler import profiler_projection_test_support


def _moved_focus_boundary():
    """Move an original focus through a genuine discard by its own player.

    Returns:
        Real authority, returned tracker state and the current actor's legality.
    """
    # Alice's truthful clue spends a token, allowing Bob to discard the card
    # between the supplied originals. His remaining cards compact normally.
    game = scenario_support.Scenario(3, {
        0: (0, 5, 10, 15, 20),
        1: (1, 6, 11, 16, 21),
        2: (2, 7, 12, 17, 22),
    }, draws=(4,))
    assert game.state.hand_card_ids[0, 1].tolist() == [5, 6, 7, 8, 9]
    for action in (10, 1):
        result = game.advance(action)
        assert result.capacity_overflow.tolist() == [False]
        assert result.unresolved.tolist() == [False]

    # Original9 now occupies slot3 rather than its dealt slot4. The new R5 is
    # original15, and the actual authority and returned registry agree on Bob.
    authority = jax.tree.map(lambda value: value[0], game.authority)
    assert int(authority.cur_player_idx.argmax()) == 2
    assert game.state.hand_card_ids[0, 1].tolist() == [5, 7, 8, 9, 15]
    physical = np.asarray(authority.player_hands).reshape((3, 5, 25))
    assert physical[1].argmax(axis=-1).tolist() == [1, 11, 16, 21, 4]
    legal = game.environment.get_legal_moves(authority)[game.environment.agents[2]]
    assert bool(legal[15])
    return authority, game.state, legal


@pytest.mark.jax
def test_snapshot_resolves_every_supplied_focus_as_one_current_reference() -> None:
    """Resolve both original alternatives at their actual current hand positions."""
    # Real moves shift one original focus while the other retains its old slot.
    # Both remain in Bob's hand; the replacement cannot inherit either reference.
    topology = game_topology.Topology.standard(3)
    authority, state, legal = _moved_focus_boundary()

    # Only this supplied consumer input has two columns. The current numerical
    # producer stays singleton; this is not a multi-focus generation claim.
    profiled = profiler_projection_test_support.projection_profile(topology)
    references = np.full((1, topology.action_count, 2), -1, np.int32)
    references[0, 15] = [9, 5]
    evidence = profiled.evidence._replace(focus_card_ids=references)
    projected = snapshot.project_snapshot(
        authority, state, profiled._replace(evidence=evidence), legal, 2,
    )
    assert projected["actions"][15]["focus"] == [
        {"card_id": 5, "seat": 1, "hand_slot": 0},
        {"card_id": 9, "seat": 1, "hand_slot": 3},
    ]
    assert projected["actions"][11]["focus"] == []

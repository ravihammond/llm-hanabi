# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Generate clue meaning identities from genuine public game histories."""

import numpy as np
import pytest

from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    catalogue_for,
    inspect_boundary as _inspect_boundary,
)


@pytest.fixture(scope="module")
def catalogue():
    """Share the actual three-player inspector across reachable public histories.

    Returns:
        A compiled public profiler operation with cards and actions as runtime inputs.
    """
    # Both numerical owners reuse the same adapter and compiled runtime geometry.
    return catalogue_for(3)


@pytest.fixture(scope="module")
def rank_one_boundary():
    """Keep the immutable boundary returned by one genuine accepted clue history.

    Returns:
        Actual tracker state, authority and original Bob card ID after six moves.
    """
    # Bob's original B1 receives genuine trusted rank-one evidence before inspection.
    game = scenario_support.Scenario(3, {
        0: (5, 2, 8, 13, 18),
        1: (6, 20, 4, 9, 14),
        2: (10, 3, 16, 17, 22),
    })
    bob_card = int(game.state.hand_card_ids[0, 1, 1])
    clue = game.advance(20)
    assert clue.follows.tolist() == [True]
    assert clue.violations.tolist() == [False]
    assert clue.capacity_overflow.tolist() == [False]
    assert clue.unresolved.tolist() == [False]

    # The remaining real actions advance public stacks and return the turn to Alice.
    for action in (20, 5, 5, 25, 29):
        update = game.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
    return game.state, game.authority, bob_card


@pytest.fixture(scope="module")
def rank_one_snapshot(catalogue, rank_one_boundary):
    """Inspect the shared real boundary once for its requested clue answers.

    Args:
        catalogue: Shared public production inspector for three players.
        rank_one_boundary: Immutable current records returned by a genuine history.

    Returns:
        Actual canonical projection and the original Bob card ID.
    """
    # The calculation receives actual returned records, not supplied answer masks.
    state, batched_authority, bob_card = rank_one_boundary
    return _inspect_boundary(state, batched_authority, catalogue, 6), bob_card


@pytest.mark.jax
def test_report_generates_ordinary_rank_one_meaning_from_public_history(
    rank_one_snapshot,
) -> None:
    """Produce an immediate B1 meaning from a real accepted rank-one clue.

    Args:
        rank_one_snapshot: Actual inspection of the shared accepted clue history.
    """
    # The original card keeps its public clue; the producer supplies only immediate Play.
    projected, bob_card = rank_one_snapshot
    card = projected["hands"][1]["cards"][1]
    assert card["card_id"] == bob_card
    assert card["literal_clued"] is True
    assert card["literal_clues"]["ranks"] == [1]
    assert projected["actions"][14]["meaning_identities"] == {
        "immediate_play": ["B1"],
    }


@pytest.mark.jax
def test_report_generates_two_save_beside_immediate_and_delayed_play(
    rank_one_snapshot,
) -> None:
    """Generate separate Two Saves while retaining immediate and connected Plays.

    Args:
        rank_one_snapshot: Actual inspection of the shared accepted clue history.
    """
    # Alice inspects Bob's rank-two Chop using his genuinely clued original one.
    projected, _ = rank_one_snapshot
    meanings = projected["actions"][21]["meaning_identities"]
    assert meanings == {
        "immediate_play": ["Y2", "G2"],
        "delayed_play": ["R2", "W2", "B2"],
        "two_save": ["R2", "B2"],
    }

    # Cathy's off-Chop W2 prevents a White Two Save without removing connected W2.
    assert "W2" not in meanings["two_save"]
    assert "W2" in meanings["delayed_play"]


@pytest.mark.jax
def test_report_generates_five_save_from_genuine_rank_four_supplier(catalogue):
    """Produce Five Saves beside immediate and delayed Plays from a real supplier.

    Args:
        catalogue: Shared public production inspector for three-player histories.
    """
    # Exact draws permit the public stacks while original Y5 and B4 stay in Bob's hand.
    draws = (1, 6, 11, 16, 3, 2, 7, 12, 21, 8, 13, 17, 1, 22, 16, 21, 15)
    actions = (5, 8, 7, 7, 25, 8, 8, 9, 8, 8, 9, 9,
               8, 9, 9, 8, 25, 9, 8, 25, 20, 23, 20, 20)
    game = scenario_support.Scenario(3, {
        0: (0, 5, 10, 15, 20),
        1: (9, 23, 0, 5, 10),
        2: (0, 5, 10, 15, 20),
    }, draws=draws)
    focus = int(game.state.hand_card_ids[0, 1, 0])
    supplier = int(game.state.hand_card_ids[0, 1, 1])

    # Only the rank-four clue supplies the role premise; all events retain complete status.
    for boundary, action in enumerate(actions):
        update = game.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
        if boundary == 21:
            assert update.follows.tolist() == [True]
            assert update.violations.tolist() == [False]
    projected = _inspect_boundary(game.state, game.authority, catalogue, len(actions))

    # The original known four supports every delayed color independently of Five Save.
    bob = projected["hands"][1]["cards"]
    assert [bob[0]["card_id"], bob[1]["card_id"]] == [focus, supplier]
    assert bob[1]["literal_clues"]["ranks"] == [4]
    assert projected["board"]["fireworks"] == {"R": 3, "Y": 4, "G": 4, "W": 3, "B": 3}
    assert projected["actions"][24]["meaning_identities"] == {
        "immediate_play": ["Y5", "G5"],
        "delayed_play": ["R5", "W5", "B5"],
        "five_save": ["R5", "W5", "B5"],
    }


@pytest.mark.jax
def test_report_generates_only_the_publicly_critical_save_identities(catalogue):
    """Keep Critical Saves separate from ordinary delayed three connections.

    Args:
        catalogue: Shared public production inspector for three-player histories.
    """
    # Genuine discards remove one R3 and B3 while Bob's original two stays retained.
    draws = (6, 2, 11, 22, 15, 16, 3, 18, 23)
    actions = (5, 8, 7, 7, 25, 8, 21, 4, 8, 8, 20, 20, 3, 20, 20)
    game = scenario_support.Scenario(3, {
        0: (0, 5, 10, 15, 20),
        1: (7, 21, 0, 5, 10),
        2: (0, 5, 10, 15, 20),
    }, draws=draws)
    focus = int(game.state.hand_card_ids[0, 1, 0])
    supplier = int(game.state.hand_card_ids[0, 1, 1])

    # The required rank-two clue is accepted with all five ones already played.
    for boundary, action in enumerate(actions):
        update = game.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
        if boundary == 6:
            assert update.follows.tolist() == [True]
            assert update.violations.tolist() == [False]
    projected = _inspect_boundary(game.state, game.authority, catalogue, len(actions))

    # White3 keeps its connected meaning; only the last remaining R3/B3 copies are critical.
    bob = projected["hands"][1]["cards"]
    assert [bob[0]["card_id"], bob[1]["card_id"]] == [focus, supplier]
    assert bob[1]["literal_clues"]["ranks"] == [2]
    assert projected["board"]["fireworks"] == {"R": 1, "Y": 2, "G": 2, "W": 1, "B": 1}
    assert projected["board"]["discards"] == ["R3", "B3"]
    assert projected["actions"][22]["meaning_identities"] == {
        "immediate_play": ["Y3", "G3"],
        "delayed_play": ["R3", "W3", "B3"],
        "critical_save": ["R3", "B3"],
    }


@pytest.mark.jax
def test_report_reuses_both_original_established_connection_stages(catalogue):
    """Reuse a known one and its waiting two without inventing a new Prompt.

    Args:
        catalogue: Shared public production inspector for three-player histories.
    """
    # Negative color clues and genuine trusted rank clues establish the original pair.
    game = scenario_support.Scenario(3, {
        0: (3, 8, 13, 18, 23),
        1: (0, 1, 4, 9, 14),
        2: (2, 8, 13, 19, 24),
    })
    first, second = map(int, game.state.hand_card_ids[0, 1, :2])
    actions = (11, 24, 17, 20, 28, 26)
    for boundary, action in enumerate(actions):
        update = game.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
        if boundary in (3, 5):
            assert update.follows.tolist() == [True]
            assert update.violations.tolist() == [False]

    # The retained Red2 alternative names the original Red1 as an established Play stage.
    routes = game.state.clues.play_routes
    alive = np.asarray(routes.alive[0, 0, 5])
    red_two = np.flatnonzero(alive & (np.asarray(routes.identities[0, 0, 5]) == 1))
    assert len(red_two) == 1
    index = (0, 0, 5, int(red_two[0]), 0)
    assert int(routes.candidate_ids[index + (0,)]) == first
    assert int(routes.stage_identity_masks[index]) == 1
    assert int(routes.stage_roles[index]) == 1  # Declared Play stage, not Prompt/Finesse.

    # With empty stacks, the next Red3 must reuse both existing stages in order.
    projected = _inspect_boundary(game.state, game.authority, catalogue, len(actions))
    bob = projected["hands"][1]["cards"]
    assert [bob[0]["card_id"], bob[1]["card_id"]] == [first, second]
    assert "R1" in bob[0]["meanings"]["play"]
    assert "R2" in bob[1]["meanings"]["play"]
    assert bob[1]["ready"]["play"] == []
    action = projected["actions"][27]
    assert action["meaning_identities"] == {"delayed_play": ["R3"]}
    assert action["direct_route"] is True
    assert action["prompt_route"] is False
    assert action["finesse_route"] is False

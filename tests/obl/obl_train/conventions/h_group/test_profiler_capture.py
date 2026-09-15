"""Capture complete seeded decision prefixes as semantic game documents."""

import dataclasses
import json

import numpy as np
import pytest

from tests.obl.obl_train.conventions.h_group.profiler_test_support import (
    boundary_config,
)


@pytest.mark.jax
def test_capture_records_one_exact_seeded_prefix() -> None:
    """Record both decision boundaries and the original shuffled layout."""
    from obl.obl_train.conventions.h_group.profiler import capture

    # One real play is legal even when it is not endorsed by a convention.
    config = dataclasses.replace(
        boundary_config(num_players=2), turn=1, preset_actions=(5,)
    )
    game = capture.capture_game(config)
    assert set(game) == {
        "num_players",
        "game_seed",
        "deck_order",
        "seat_order",
        "actions",
        "boundaries",
    }
    assert game["num_players"] == 2
    assert game["game_seed"] == 0
    assert game["actions"] == [5]
    assert len(game["deck_order"]) == 50
    assert sorted(game["seat_order"]) == [0, 1]

    # The complete deck starts with the physical cards already dealt to hands.
    opening, after = game["boundaries"]
    assert [opening["boundary"], after["boundary"]] == [0, 1]
    assert after["observer_seat"] == (opening["observer_seat"] + 1) % 2
    assert game["deck_order"][:10] == [
        card["physical_identity"]
        for hand in opening["hands"]
        for card in hand["cards"]
    ]
    encoded = json.dumps(game)
    assert "capacity_overflow" not in encoded
    assert "timings" not in encoded
    assert "bytes" not in encoded


@pytest.mark.parametrize("turn, actions", [(0, (5,)), (2, (5,))])
def test_capture_requires_the_exact_completed_action_count(turn, actions):
    """Reject incomplete or excessive history before constructing a runtime.

    Args:
        turn: Requested reviewed boundary.
        actions: History whose length differs from that boundary.
    """
    from obl.obl_train.conventions.h_group.profiler import capture

    # A reviewed prefix cannot silently truncate actions or fill missing turns.
    config = dataclasses.replace(
        boundary_config(num_players=2), turn=turn, preset_actions=actions
    )
    with pytest.raises(ValueError, match="--turn must equal"):
        capture.capture_game(config)


@pytest.mark.jax
def test_replay_rejects_illegal_actions_and_a_terminal_final_boundary():
    """Retain completed decision snapshots without approving a terminal state."""
    from obl.obl_train.conventions.h_group.profiler import capture
    from obl.obl_train.conventions.h_group.profiler.runtime import (
        BoundaryRuntime,
    )

    # Invalid recorded moves fail after the opening snapshot without changing it.
    runtime = BoundaryRuntime(boundary_config(num_players=2), measure=False)
    for invalid in (0, 20, True):
        runtime.reset(0)
        boundaries = capture.replay_boundaries(runtime, (invalid,))
        opening, selected = next(boundaries)
        assert opening["boundary"] == 0 and selected is None
        with pytest.raises(ValueError, match="illegal or NOOP"):
            next(boundaries)
        assert runtime.played_actions == ()

    # Construct a real seeded trajectory with three failed plays and no altered state.
    actions = []
    for _ in range(3):
        actor = int(np.argmax(runtime.authority.cur_player_idx))
        cards = np.asarray(runtime.authority.player_hands[actor]).reshape(
            5, 25
        )
        slot = next(
            slot for slot, card in enumerate(cards) if card.argmax() % 5 > 0
        )
        action = runtime.topology.hand_size + slot
        runtime.advance(action)
        actions.append(action)
    assert runtime.terminal

    # Replay visits boundaries zero through two, then refuses post-game boundary three.
    runtime.reset(0)
    boundaries = capture.replay_boundaries(runtime, actions)
    records = [next(boundaries) for _ in range(3)]
    assert [record[0]["boundary"] for record in records] == [0, 1, 2]
    assert all(
        set(selected) == {"follows", "violations"}
        for _, selected in records[1:]
    )
    with pytest.raises(ValueError, match="after game-over"):
        next(boundaries)

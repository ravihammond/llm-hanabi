"""Capture complete seeded decision prefixes as semantic game documents."""

import dataclasses
import json

import numpy as np
import pytest

from tests.src.rl.hsm_profiler.profiler_test_support import (
    boundary_config,
)


class _CaptureRuntime:
    """Track fresh replay state without compiling convention operations."""

    created = []

    def __init__(self, config, *, measure):
        """Start one runtime for the requested player count.

        Args:
            config: Initial game settings.
            measure: Whether capture requested timing measurements.
        """
        # Record construction separately from later resets of the same runtime.
        assert measure is False
        self.config = config
        self.reset_seeds = []
        self.played_actions = ()
        self.state = 0
        self.created.append(self)

    def reset(self, seed):
        """Discard the previous game, including a partially failed replay.

        Args:
            seed: Resolved seed for the next independent game.
        """
        # Match the runtime contract by clearing history and game state together.
        self.config = dataclasses.replace(self.config, seed=seed, game_index=0)
        self.reset_seeds.append(seed)
        self.played_actions = ()
        self.state = 0

    def snapshot(self):
        """Return the visible state at the current replay boundary.

        Returns:
            The boundary number and accumulated game state.
        """
        # Keep snapshots independent so later actions cannot rewrite earlier ones.
        return {"boundary": len(self.played_actions), "state": self.state}

    def advance(self, action):
        """Advance state, allowing one action to simulate calculation failure.

        Args:
            action: Action identifier to append to the current history.

        Returns:
            The selected action's classification.

        Raises:
            RuntimeError: The test action fails after changing replay state.
        """
        # A failed replay deliberately leaves both history and state dirty.
        self.played_actions += (action,)
        self.state += action
        if action == 99:
            raise RuntimeError("replay failed")
        return {"follows": True}


def _capture_identity(runtime):
    """Read the fake runtime's initial identity through the normal capture seam.

    Args:
        runtime: Fresh runtime selected by capture.

    Returns:
        The resolved seed and requested player count.
    """
    # Identity must be read before any previous or current game's action remains.
    assert runtime.played_actions == ()
    assert runtime.state == 0
    return {
        "game_seed": runtime.config.seed + runtime.config.game_index,
        "num_players": runtime.config.num_players,
    }


def test_capture_reuses_runtime_with_fresh_state_after_failed_replay(monkeypatch):
    """Reuse compilation per player count without sharing captured game state.

    Args:
        monkeypatch: Fixture replacing the expensive compilation boundary.
    """
    from rl.hsm_profiler import capture

    # Exercise the real capture and replay functions around a lightweight runtime.
    monkeypatch.setattr(_CaptureRuntime, "created", [])
    monkeypatch.setattr(capture, "BoundaryRuntime", _CaptureRuntime)
    monkeypatch.setattr(capture, "game_identity", _capture_identity)
    config = dataclasses.replace(
        boundary_config(num_players=2),
        seed=4,
        game_index=3,
        turn=1,
        preset_actions=(5,),
    )
    runtimes = {}
    first = capture.capture_game(config, runtimes=runtimes)
    assert first["game_seed"] == 7
    assert first["boundaries"] == [
        {"boundary": 0, "state": 0},
        {"boundary": 1, "state": 5},
    ]

    # A different topology needs its own compiled runtime.
    other = capture.capture_game(
        dataclasses.replace(config, num_players=3), runtimes=runtimes
    )
    assert other["num_players"] == 3
    assert len(_CaptureRuntime.created) == 2

    # Failed replay must not contaminate the next game using the same runtime.
    with pytest.raises(RuntimeError, match="replay failed"):
        capture.capture_game(
            dataclasses.replace(config, seed=8, preset_actions=(99,)),
            runtimes=runtimes,
        )
    recovered = capture.capture_game(
        dataclasses.replace(config, seed=10), runtimes=runtimes
    )
    assert recovered["game_seed"] == 13
    assert recovered["actions"] == [5]
    assert recovered["boundaries"] == first["boundaries"]
    assert runtimes[2].reset_seeds == [11, 13]
    assert len(_CaptureRuntime.created) == 2

    # Ordinary single captures still create an independent runtime by default.
    standalone = capture.capture_game(config)
    assert standalone == first
    assert len(_CaptureRuntime.created) == 3


@pytest.mark.jax
def test_capture_records_one_exact_seeded_prefix() -> None:
    """Record both decision boundaries and the original shuffled layout."""
    from rl.hsm_profiler import capture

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
        card["physical_identity"] for hand in opening["hands"] for card in hand["cards"]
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
    from rl.hsm_profiler import capture

    # A reviewed prefix cannot silently truncate actions or fill missing turns.
    config = dataclasses.replace(
        boundary_config(num_players=2), turn=turn, preset_actions=actions
    )
    with pytest.raises(ValueError, match="--turn must equal"):
        capture.capture_game(config)


@pytest.mark.jax
def test_replay_rejects_illegal_actions_and_a_terminal_final_boundary():
    """Retain completed decision snapshots without approving a terminal state."""
    from rl.hsm_profiler import capture
    from rl.hsm_profiler.runtime import (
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
        cards = np.asarray(runtime.authority.player_hands[actor]).reshape(5, 25)
        slot = next(slot for slot, card in enumerate(cards) if card.argmax() % 5 > 0)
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
        set(selected) == {"follows", "violations"} for _, selected in records[1:]
    )
    with pytest.raises(ValueError, match="after game-over"):
        next(boundaries)

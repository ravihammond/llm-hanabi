"""Existing WillFlame actions scenarios."""

import io
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
BOT_ENGINE = (
    ROOT / "third_party" / "willflame-bot" / "src" / "conventions" / "h-group.js"
)

pytestmark = pytest.mark.jax


def test_run_eval_reports_action_context_for_bot_crash(monkeypatch, tmp_path) -> None:
    """Verify run eval reports action context for bot crash.

    Args:
        monkeypatch: Pytest fixture for restoring patched dependencies.
        tmp_path: Temporary directory supplied by pytest.
    """

    # Raise at bot action selection and assert that the original game and actor context
    # survives.
    from willflame_interface import eval_driver

    FakeState = _make_crash_context_state()

    FakeEnv = _make_crash_context_env(FakeState)

    FakePolicy = _make_crash_context_policy()

    FakeClient = _make_crash_context_client(eval_driver)

    monkeypatch.setattr(eval_driver, "HanabiEnv", lambda *args, **kwargs: FakeEnv())
    monkeypatch.setattr(eval_driver, "WillFlameClient", FakeClient)
    monkeypatch.setattr(
        eval_driver, "_build_policy", lambda *args, **kwargs: FakePolicy()
    )
    monkeypatch.setattr(eval_driver, "extract_deck_order", lambda state: [(0, 0)] * 50)

    with pytest.raises(eval_driver.WillFlameGameCrash) as exc_info:
        eval_driver.run_eval(
            policy_config=tmp_path / "policy.yaml",
            bot_url="ws://127.0.0.1:12345",
            num_games=1,
            policy_seat=0,
            strict=True,
        )

    message = str(exc_info.value)
    assert "game=0" in message
    assert "turn=0" in message
    assert "actor=1" in message
    assert "adapter returned error" in message


def test_run_eval_excludes_bot_action_timeout_and_continues(
    monkeypatch, tmp_path
) -> None:
    """Verify run eval excludes bot action timeout and continues.

    Args:
        monkeypatch: Pytest fixture for restoring patched dependencies.
        tmp_path: Temporary directory supplied by pytest.
    """

    # Timeout on the first bot request, then complete the next game with fresh scenario
    # state.
    from willflame_interface import eval_driver

    FakeState = _make_timeout_state()

    FakeEnv = _make_timeout_env(FakeState)

    FakePolicy = _make_timeout_policy()

    FakeClient = _make_timeout_client()

    monkeypatch.setattr(eval_driver, "HanabiEnv", lambda *args, **kwargs: FakeEnv())
    monkeypatch.setattr(eval_driver, "WillFlameClient", FakeClient)
    monkeypatch.setattr(
        eval_driver, "_build_policy", lambda *args, **kwargs: FakePolicy()
    )
    monkeypatch.setattr(eval_driver, "extract_deck_order", lambda state: [(0, 0)] * 50)

    result = eval_driver.run_eval(
        policy_config=tmp_path / "policy.yaml",
        bot_url="ws://127.0.0.1:12345",
        num_games=2,
        policy_seat=0,
        output_path=tmp_path / "results.json",
    )

    assert result.crash_count == 1
    assert result.completed_games == 1
    assert result.mean == 2.0


def test_run_eval_does_not_exclude_local_bridge_error_as_bot_crash(
    monkeypatch, tmp_path
) -> None:
    """Verify run eval does not exclude local bridge error as bot crash.

    Args:
        monkeypatch: Pytest fixture for restoring patched dependencies.
        tmp_path: Temporary directory supplied by pytest.
    """

    # Raise a local action-conversion error and verify that it propagates instead of
    # counting as a bot crash.
    from willflame_interface import eval_driver

    FakeState = _make_bridge_error_state()

    FakeEnv = _make_bridge_error_env(FakeState)

    FakePolicy = _make_bridge_error_policy()

    FakeClient = _make_bridge_error_client()

    monkeypatch.setattr(eval_driver, "HanabiEnv", lambda *args, **kwargs: FakeEnv())
    monkeypatch.setattr(eval_driver, "WillFlameClient", FakeClient)
    monkeypatch.setattr(
        eval_driver, "_build_policy", lambda *args, **kwargs: FakePolicy()
    )
    monkeypatch.setattr(eval_driver, "extract_deck_order", lambda state: [(0, 0)] * 50)
    monkeypatch.setattr(
        eval_driver,
        "jax_action_to_bot",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            ValueError("bridge desynchronised")
        ),
    )

    output_path = tmp_path / "results.json"
    with pytest.raises(ValueError, match="bridge desynchronised"):
        eval_driver.run_eval(
            policy_config=tmp_path / "policy.yaml",
            bot_url="ws://127.0.0.1:12345",
            num_games=1,
            policy_seat=0,
            output_path=output_path,
        )

    assert not output_path.exists()


def test_run_eval_excludes_adapter_notify_error_and_continues(
    monkeypatch, tmp_path
) -> None:
    """Verify run eval excludes adapter notify error and continues.

    Args:
        monkeypatch: Pytest fixture for restoring patched dependencies.
        tmp_path: Temporary directory supplied by pytest.
    """

    # Raise during adapter notification and check that the next scheduled game still
    # completes.
    from willflame_interface import eval_driver

    FakeState = _make_notify_error_state()

    FakeEnv = _make_notify_error_env(FakeState)

    FakePolicy = _make_notify_error_policy()

    FakeClient = _make_notify_error_client(eval_driver)

    monkeypatch.setattr(eval_driver, "HanabiEnv", lambda *args, **kwargs: FakeEnv())
    monkeypatch.setattr(eval_driver, "WillFlameClient", FakeClient)
    monkeypatch.setattr(
        eval_driver, "_build_policy", lambda *args, **kwargs: FakePolicy()
    )
    monkeypatch.setattr(eval_driver, "extract_deck_order", lambda state: [(0, 0)] * 50)
    monkeypatch.setattr(
        eval_driver,
        "jax_action_to_bot",
        lambda *args, **kwargs: {"type": 2, "target": 1, "value": 0},
    )

    result = eval_driver.run_eval(
        policy_config=tmp_path / "policy.yaml",
        bot_url="ws://127.0.0.1:12345",
        num_games=2,
        policy_seat=0,
        output_path=tmp_path / "results.json",
    )

    assert result.crash_count == 1
    assert result.completed_games == 1
    assert result.mean == 1.0


def test_play_one_game_ticks_policy_hidden_state_on_bot_and_policy_turns(
    monkeypatch,
) -> None:
    """Verify play one game ticks policy hidden state on bot and policy turns.

    Args:
        monkeypatch: Pytest fixture for restoring patched dependencies.
    """

    # Record both turns so the carry advances on the bot turn before the trained policy
    # acts.
    from willflame_interface import eval_driver

    FakeState = _make_hidden_state_state()

    FakeEnv = _make_hidden_state_env(FakeState)

    FakePolicy = _make_hidden_state_policy()

    request_actors = []
    notified_actors = []

    FakeClient = _make_hidden_state_client(request_actors, notified_actors)

    env = FakeEnv()
    policy = FakePolicy()

    monkeypatch.setattr(eval_driver, "WillFlameClient", FakeClient)
    monkeypatch.setattr(eval_driver, "extract_deck_order", lambda state: [(0, 0)] * 50)

    result = eval_driver._play_one_game(
        game_index=0,
        rng=eval_driver.jax.random.PRNGKey(0),
        env=env,
        policy=policy,
        bot_url="ws://127.0.0.1:12345",
        policy_seat=0,
        level=1,
        action_selection="greedy",
        verbose=False,
    )

    assert [call["turn"] for call in policy.calls] == [0, 1]
    assert [call["hidden_state"] for call in policy.calls] == [0, 1]
    assert request_actors == [1]
    assert notified_actors == [1, 0]
    assert env.actions == [
        {"agent_0": 20, "agent_1": 10},
        {"agent_0": 10, "agent_1": 20},
    ]
    assert result.turns == 2
    assert result.score == 2


def _make_crash_context_state():
    """Build a fresh crash context state class for this scenario.

    Returns:
        Fresh scenario class retaining the original local dependencies.
    """

    # Create a fresh local class so its original scenario state and dependencies remain
    # isolated.
    class FakeState:
        terminal = False
        cur_player_idx = np.asarray([0, 1])
        fireworks = [[0]]
        out_of_lives = False

    return FakeState


def _make_crash_context_env(FakeState):
    """Build a fresh crash context env class for this scenario.

    Args:
        FakeState: Fresh state class for this scenario.

    Returns:
        Fresh scenario class retaining the original local dependencies.
    """

    # Create a fresh local class so its original scenario state and dependencies remain
    # isolated.
    class FakeEnv:
        agents = ["agent_0", "agent_1"]
        num_moves = 21

        def reset(self, rng):
            """Return the scenario initial observations and state.

            Args:
                rng: JAX key at the current evaluation phase.

            Returns:
                Initial observations and a fresh scenario state.
            """

            # Return a fresh scenario state so one game cannot reuse another game
            # terminal state.
            return {"agent_0": [0], "agent_1": [0]}, FakeState()

        def get_legal_moves(self, state):
            """Return the scenario legal-action masks.

            Args:
                state: Current unbatched environment state.

            Returns:
                Scenario legal-action masks indexed by agent name.
            """

            # Expose the same action-mask width as the scenario environment.
            return {"agent_0": [1] * self.num_moves, "agent_1": [1] * self.num_moves}

    return FakeEnv


def _make_crash_context_policy():
    """Build a fresh crash context policy class for this scenario.

    Returns:
        Fresh scenario class retaining the original local dependencies.
    """

    # Create a fresh local class so its original scenario state and dependencies remain
    # isolated.
    class FakePolicy:
        def initialize_hidden_state(self):
            """Return the scenario initial recurrent policy state.

            Returns:
                Initial recurrent state prescribed by this scenario.
            """

            # Use the original carry value so the scenario observes unchanged policy
            # initialization.
            return None

        def act(self, obs, done, legal_moves, rng, hidden_state, eval_mode):
            """Record or return the scenario policy action and recurrent state.

            Args:
                obs: Current observations keyed by environment agent.
                done: Whether the previous transition ended the game.
                legal_moves: Legal-action masks keyed by environment agent.
                rng: JAX key at the current evaluation phase.
                hidden_state: Policy recurrent state carried between turns.
                eval_mode: Action selection mode supplied to the policy.

            Returns:
                Scenario actions and the corresponding recurrent state.
            """

            # Preserve the scenario action and carry behavior on both bot and policy
            # turns.
            return [0, 0], hidden_state

    return FakePolicy


def _make_crash_context_client(eval_driver):
    """Build a fresh crash context client class for this scenario.

    Args:
        eval_driver: Evaluation module used by this scenario.

    Returns:
        Fresh scenario class retaining the original local dependencies.
    """

    # Create a fresh local class so its original scenario state and dependencies remain
    # isolated.
    class FakeClient:
        def __init__(self, url):
            """Initialize the scenario object with its original state.

            Args:
                url: Bot endpoint supplied to the fake client.
            """

            # The fake client accepts the URL without establishing a real connection.
            pass

        def __enter__(self):
            """Return this scenario client when entering its context.

            Returns:
                This scenario client.
            """

            # Use this same fake client throughout the game context.
            return self

        def __exit__(self, exc_type, exc, traceback):
            """Preserve the scenario context exit behavior.

            Args:
                exc_type: Exception type supplied by the context manager protocol.
                exc: Original adapter exception.
                traceback: Traceback supplied by the context manager protocol.

            Returns:
                False so context exceptions propagate.
            """

            # Leave exceptions visible to the driver and the scenario assertions.
            return False

        def start_game(self, **kwargs):
            """Accept the original scenario game initialization request.

            Args:
                kwargs: Keyword arguments passed through the existing test seam.
            """

            # Accept initialization without opening a socket or running the external
            # bot.
            pass

        def request_action(self):
            """Return or raise the bot response prescribed by this scenario.

            """

            # Keep the original response or failure sequence used to exercise this
            # adapter boundary.
            raise eval_driver.WillFlameAdapterError("adapter returned error")

    return FakeClient


def _make_timeout_state():
    """Build a fresh timeout state class for this scenario.

    Returns:
        Fresh scenario class retaining the original local dependencies.
    """

    # Create a fresh local class so its original scenario state and dependencies remain
    # isolated.
    class FakeState:
        def __init__(self) -> None:
            """Initialize the scenario object with its original state.

            """

            # Initialize the state fields read or asserted by this scenario.
            self.terminal = False
            self.cur_player_idx = np.asarray([0, 1])
            self.fireworks = [[2]]
            self.out_of_lives = False

    return FakeState


def _make_timeout_env(FakeState):
    """Build a fresh timeout env class for this scenario.

    Args:
        FakeState: Fresh state class for this scenario.

    Returns:
        Fresh scenario class retaining the original local dependencies.
    """

    # Create a fresh local class so its original scenario state and dependencies remain
    # isolated.
    class FakeEnv:
        agents = ["agent_0", "agent_1"]
        num_moves = 21

        def reset(self, rng):
            """Return the scenario initial observations and state.

            Args:
                rng: JAX key at the current evaluation phase.

            Returns:
                Initial observations and a fresh scenario state.
            """

            # Return a fresh scenario state so one game cannot reuse another game
            # terminal state.
            return {"agent_0": [0], "agent_1": [0]}, FakeState()

        def get_legal_moves(self, state):
            """Return the scenario legal-action masks.

            Args:
                state: Current unbatched environment state.

            Returns:
                Scenario legal-action masks indexed by agent name.
            """

            # Expose the same action-mask width as the scenario environment.
            return {"agent_0": [1] * self.num_moves, "agent_1": [1] * self.num_moves}

        def step_env(self, key, state, actions):
            """Apply the transition prescribed by the existing scenario.

            Args:
                key: Environment step key supplied by the driver.
                state: Current unbatched environment state.
                actions: Environment actions indexed by agent name.

            Returns:
                Scenario observations, state, rewards, done flags, and info.
            """

            # Apply the original scripted transition and done flags without a real game
            # backend.
            state.terminal = True

            return {"agent_0": [0], "agent_1": [0]}, state, {}, {"__all__": False}, {}

    return FakeEnv


def _make_timeout_policy():
    """Build a fresh timeout policy class for this scenario.

    Returns:
        Fresh scenario class retaining the original local dependencies.
    """

    # Create a fresh local class so its original scenario state and dependencies remain
    # isolated.
    class FakePolicy:
        def initialize_hidden_state(self):
            """Return the scenario initial recurrent policy state.

            Returns:
                Initial recurrent state prescribed by this scenario.
            """

            # Use the original carry value so the scenario observes unchanged policy
            # initialization.
            return None

        def act(self, obs, done, legal_moves, rng, hidden_state, eval_mode):
            """Record or return the scenario policy action and recurrent state.

            Args:
                obs: Current observations keyed by environment agent.
                done: Whether the previous transition ended the game.
                legal_moves: Legal-action masks keyed by environment agent.
                rng: JAX key at the current evaluation phase.
                hidden_state: Policy recurrent state carried between turns.
                eval_mode: Action selection mode supplied to the policy.

            Returns:
                Scenario actions and the corresponding recurrent state.
            """

            # Preserve the scenario action and carry behavior on both bot and policy
            # turns.
            return [0, 0], hidden_state

    return FakePolicy


def _make_timeout_client():
    """Build a fresh timeout client class for this scenario.

    Returns:
        Fresh scenario class retaining the original local dependencies.
    """

    # Create a fresh local class so its original scenario state and dependencies remain
    # isolated.
    class FakeClient:
        attempts = 0

        def __init__(self, url):
            """Initialize the scenario object with its original state.

            Args:
                url: Bot endpoint supplied to the fake client.
            """

            # The fake client accepts the URL without establishing a real connection.
            pass

        def __enter__(self):
            """Return this scenario client when entering its context.

            Returns:
                This scenario client.
            """

            # Use this same fake client throughout the game context.
            return self

        def __exit__(self, exc_type, exc, traceback):
            """Preserve the scenario context exit behavior.

            Args:
                exc_type: Exception type supplied by the context manager protocol.
                exc: Original adapter exception.
                traceback: Traceback supplied by the context manager protocol.

            Returns:
                False so context exceptions propagate.
            """

            # Leave exceptions visible to the driver and the scenario assertions.
            return False

        def start_game(self, **kwargs):
            """Accept the original scenario game initialization request.

            Args:
                kwargs: Keyword arguments passed through the existing test seam.
            """

            # Accept initialization without opening a socket or running the external
            # bot.
            pass

        def request_action(self):
            """Return or raise the bot response prescribed by this scenario.

            Returns:
                Bot action prescribed for the current scenario step.
            """

            # Keep the original response or failure sequence used to exercise this
            # adapter boundary.
            type(self).attempts += 1
            if type(self).attempts == 1:
                raise TimeoutError("timed out in 10.0s")

            return {"type": 4, "target": 1, "value": 0}

        def notify_action(self, *, actor, action):
            """Record or raise the adapter notification prescribed by this scenario.

            Args:
                actor: Seat taking the current action.
                action: Action expressed in the bot protocol.

            Returns:
                Scenario acknowledgement of the notification.
            """

            # Preserve the scenario notification response or failure after the
            # environment step.
            return {"type": "action-applied"}

    return FakeClient


def _make_bridge_error_state():
    """Build a fresh bridge error state class for this scenario.

    Returns:
        Fresh scenario class retaining the original local dependencies.
    """

    # Create a fresh local class so its original scenario state and dependencies remain
    # isolated.
    class FakeState:
        terminal = False
        cur_player_idx = np.asarray([1, 0])
        fireworks = [[0]]
        out_of_lives = False

    return FakeState


def _make_bridge_error_env(FakeState):
    """Build a fresh bridge error env class for this scenario.

    Args:
        FakeState: Fresh state class for this scenario.

    Returns:
        Fresh scenario class retaining the original local dependencies.
    """

    # Create a fresh local class so its original scenario state and dependencies remain
    # isolated.
    class FakeEnv:
        agents = ["agent_0", "agent_1"]
        num_moves = 21

        def reset(self, rng):
            """Return the scenario initial observations and state.

            Args:
                rng: JAX key at the current evaluation phase.

            Returns:
                Initial observations and a fresh scenario state.
            """

            # Return a fresh scenario state so one game cannot reuse another game
            # terminal state.
            return {"agent_0": [0], "agent_1": [0]}, FakeState()

        def get_legal_moves(self, state):
            """Return the scenario legal-action masks.

            Args:
                state: Current unbatched environment state.

            Returns:
                Scenario legal-action masks indexed by agent name.
            """

            # Expose the same action-mask width as the scenario environment.
            return {"agent_0": [1] * self.num_moves, "agent_1": [1] * self.num_moves}

    return FakeEnv


def _make_bridge_error_policy():
    """Build a fresh bridge error policy class for this scenario.

    Returns:
        Fresh scenario class retaining the original local dependencies.
    """

    # Create a fresh local class so its original scenario state and dependencies remain
    # isolated.
    class FakePolicy:
        def initialize_hidden_state(self):
            """Return the scenario initial recurrent policy state.

            Returns:
                Initial recurrent state prescribed by this scenario.
            """

            # Use the original carry value so the scenario observes unchanged policy
            # initialization.
            return None

        def act(self, obs, done, legal_moves, rng, hidden_state, eval_mode):
            """Record or return the scenario policy action and recurrent state.

            Args:
                obs: Current observations keyed by environment agent.
                done: Whether the previous transition ended the game.
                legal_moves: Legal-action masks keyed by environment agent.
                rng: JAX key at the current evaluation phase.
                hidden_state: Policy recurrent state carried between turns.
                eval_mode: Action selection mode supplied to the policy.

            Returns:
                Scenario actions and the corresponding recurrent state.
            """

            # Preserve the scenario action and carry behavior on both bot and policy
            # turns.
            return [0, 0], hidden_state

    return FakePolicy


def _make_bridge_error_client():
    """Build a fresh bridge error client class for this scenario.

    Returns:
        Fresh scenario class retaining the original local dependencies.
    """

    # Create a fresh local class so its original scenario state and dependencies remain
    # isolated.
    class FakeClient:
        def __init__(self, url):
            """Initialize the scenario object with its original state.

            Args:
                url: Bot endpoint supplied to the fake client.
            """

            # The fake client accepts the URL without establishing a real connection.
            pass

        def __enter__(self):
            """Return this scenario client when entering its context.

            Returns:
                This scenario client.
            """

            # Use this same fake client throughout the game context.
            return self

        def __exit__(self, exc_type, exc, traceback):
            """Preserve the scenario context exit behavior.

            Args:
                exc_type: Exception type supplied by the context manager protocol.
                exc: Original adapter exception.
                traceback: Traceback supplied by the context manager protocol.

            Returns:
                False so context exceptions propagate.
            """

            # Leave exceptions visible to the driver and the scenario assertions.
            return False

        def start_game(self, **kwargs):
            """Accept the original scenario game initialization request.

            Args:
                kwargs: Keyword arguments passed through the existing test seam.
            """

            # Accept initialization without opening a socket or running the external
            # bot.
            pass

    return FakeClient


def _make_notify_error_state():
    """Build a fresh notify error state class for this scenario.

    Returns:
        Fresh scenario class retaining the original local dependencies.
    """

    # Create a fresh local class so its original scenario state and dependencies remain
    # isolated.
    class FakeState:
        def __init__(self) -> None:
            """Initialize the scenario object with its original state.

            """

            # Initialize the state fields read or asserted by this scenario.
            self.terminal = False
            self.cur_player_idx = np.asarray([1, 0])
            self.fireworks = [[1]]
            self.out_of_lives = False

    return FakeState


def _make_notify_error_env(FakeState):
    """Build a fresh notify error env class for this scenario.

    Args:
        FakeState: Fresh state class for this scenario.

    Returns:
        Fresh scenario class retaining the original local dependencies.
    """

    # Create a fresh local class so its original scenario state and dependencies remain
    # isolated.
    class FakeEnv:
        agents = ["agent_0", "agent_1"]
        num_moves = 21

        def reset(self, rng):
            """Return the scenario initial observations and state.

            Args:
                rng: JAX key at the current evaluation phase.

            Returns:
                Initial observations and a fresh scenario state.
            """

            # Return a fresh scenario state so one game cannot reuse another game
            # terminal state.
            return {"agent_0": [0], "agent_1": [0]}, FakeState()

        def get_legal_moves(self, state):
            """Return the scenario legal-action masks.

            Args:
                state: Current unbatched environment state.

            Returns:
                Scenario legal-action masks indexed by agent name.
            """

            # Expose the same action-mask width as the scenario environment.
            return {"agent_0": [1] * self.num_moves, "agent_1": [1] * self.num_moves}

        def step_env(self, key, state, actions):
            """Apply the transition prescribed by the existing scenario.

            Args:
                key: Environment step key supplied by the driver.
                state: Current unbatched environment state.
                actions: Environment actions indexed by agent name.

            Returns:
                Scenario observations, state, rewards, done flags, and info.
            """

            # Apply the original scripted transition and done flags without a real game
            # backend.
            state.terminal = True

            return {"agent_0": [0], "agent_1": [0]}, state, {}, {"__all__": False}, {}

    return FakeEnv


def _make_notify_error_policy():
    """Build a fresh notify error policy class for this scenario.

    Returns:
        Fresh scenario class retaining the original local dependencies.
    """

    # Create a fresh local class so its original scenario state and dependencies remain
    # isolated.
    class FakePolicy:
        def initialize_hidden_state(self):
            """Return the scenario initial recurrent policy state.

            Returns:
                Initial recurrent state prescribed by this scenario.
            """

            # Use the original carry value so the scenario observes unchanged policy
            # initialization.
            return None

        def act(self, obs, done, legal_moves, rng, hidden_state, eval_mode):
            """Record or return the scenario policy action and recurrent state.

            Args:
                obs: Current observations keyed by environment agent.
                done: Whether the previous transition ended the game.
                legal_moves: Legal-action masks keyed by environment agent.
                rng: JAX key at the current evaluation phase.
                hidden_state: Policy recurrent state carried between turns.
                eval_mode: Action selection mode supplied to the policy.

            Returns:
                Scenario actions and the corresponding recurrent state.
            """

            # Preserve the scenario action and carry behavior on both bot and policy
            # turns.
            return [0, 0], hidden_state

    return FakePolicy


def _make_notify_error_client(eval_driver):
    """Build a fresh notify error client class for this scenario.

    Args:
        eval_driver: Evaluation module used by this scenario.

    Returns:
        Fresh scenario class retaining the original local dependencies.
    """

    # Create a fresh local class so its original scenario state and dependencies remain
    # isolated.
    class FakeClient:
        attempts = 0

        def __init__(self, url):
            """Initialize the scenario object with its original state.

            Args:
                url: Bot endpoint supplied to the fake client.
            """

            # The fake client accepts the URL without establishing a real connection.
            pass

        def __enter__(self):
            """Return this scenario client when entering its context.

            Returns:
                This scenario client.
            """

            # Use this same fake client throughout the game context.
            return self

        def __exit__(self, exc_type, exc, traceback):
            """Preserve the scenario context exit behavior.

            Args:
                exc_type: Exception type supplied by the context manager protocol.
                exc: Original adapter exception.
                traceback: Traceback supplied by the context manager protocol.

            Returns:
                False so context exceptions propagate.
            """

            # Leave exceptions visible to the driver and the scenario assertions.
            return False

        def start_game(self, **kwargs):
            """Accept the original scenario game initialization request.

            Args:
                kwargs: Keyword arguments passed through the existing test seam.
            """

            # Accept initialization without opening a socket or running the external
            # bot.
            pass

        def notify_action(self, *, actor, action):
            """Record or raise the adapter notification prescribed by this scenario.

            Args:
                actor: Seat taking the current action.
                action: Action expressed in the bot protocol.

            Returns:
                Scenario acknowledgement of the notification.
            """

            # Preserve the scenario notification response or failure after the
            # environment step.
            type(self).attempts += 1
            if type(self).attempts == 1:
                raise eval_driver.WillFlameAdapterError(
                    "bot engine crashed while applying action"
                )

            return {"type": "action-applied"}

    return FakeClient


def _make_hidden_state_state():
    """Build a fresh hidden state state class for this scenario.

    Returns:
        Fresh scenario class retaining the original local dependencies.
    """

    # Create a fresh local class so its original scenario state and dependencies remain
    # isolated.
    class FakeState:
        def __init__(self, *, actor: int, terminal: bool = False) -> None:
            """Initialize the scenario object with its original state.

            Args:
                actor: Seat taking the current action.
                terminal: Whether this fake state represents a completed game.
            """

            # Initialize the state fields read or asserted by this scenario.
            self.terminal = terminal
            self.cur_player_idx = np.asarray(
                [1 if seat == actor else 0 for seat in range(2)]
            )
            self.fireworks = [[1, 1]]
            self.out_of_lives = False

    return FakeState


def _make_hidden_state_env(FakeState):
    """Build a fresh hidden state env class for this scenario.

    Args:
        FakeState: Fresh state class for this scenario.

    Returns:
        Fresh scenario class retaining the original local dependencies.
    """

    # Create a fresh local class so its original scenario state and dependencies remain
    # isolated.
    class FakeEnv:
        agents = ["agent_0", "agent_1"]
        num_moves = 21

        def __init__(self) -> None:
            """Initialize the scenario object with its original state.

            """

            # Initialize the state fields read or asserted by this scenario.
            self.step_calls = 0
            self.actions = []

        def reset(self, rng):
            """Return the scenario initial observations and state.

            Args:
                rng: JAX key at the current evaluation phase.

            Returns:
                Initial observations and a fresh scenario state.
            """

            # Return a fresh scenario state so one game cannot reuse another game
            # terminal state.
            return self._obs(0), FakeState(actor=1)

        def get_legal_moves(self, state):
            """Return the scenario legal-action masks.

            Args:
                state: Current unbatched environment state.

            Returns:
                Scenario legal-action masks indexed by agent name.
            """

            # Expose the same action-mask width as the scenario environment.
            return {
                "agent_0": np.ones(self.num_moves, dtype=np.int32),
                "agent_1": np.ones(self.num_moves, dtype=np.int32),
            }

        def step_env(self, key, state, actions):
            """Apply the transition prescribed by the existing scenario.

            Args:
                key: Environment step key supplied by the driver.
                state: Current unbatched environment state.
                actions: Environment actions indexed by agent name.

            Returns:
                Scenario observations, state, rewards, done flags, and info.
            """

            # Apply the original scripted transition and done flags without a real game
            # backend.
            self.actions.append(actions)
            self.step_calls += 1
            if self.step_calls == 1:
                return self._obs(1), FakeState(actor=0), {}, {"__all__": False}, {}

            return (
                self._obs(2),
                FakeState(actor=0, terminal=True),
                {},
                {"__all__": True},
                {},
            )

        def _obs(self, turn: int):
            """Return the scenario observations for the specified turn.

            Args:
                turn: Zero-based turn index used in failure diagnostics.

            Returns:
                Scenario observations indexed by agent name.
            """

            # Encode the turn in each observation so policy call order remains
            # observable.
            return {
                "agent_0": np.asarray([turn], dtype=np.int32),
                "agent_1": np.asarray([turn], dtype=np.int32),
            }

    return FakeEnv


def _make_hidden_state_policy():
    """Build a fresh hidden state policy class for this scenario.

    Returns:
        Fresh scenario class retaining the original local dependencies.
    """

    # Create a fresh local class so its original scenario state and dependencies remain
    # isolated.
    class FakePolicy:
        def __init__(self) -> None:
            """Initialize the scenario object with its original state.

            """

            # Initialize the state fields read or asserted by this scenario.
            self.calls = []

        def initialize_hidden_state(self):
            """Return the scenario initial recurrent policy state.

            Returns:
                Initial recurrent state prescribed by this scenario.
            """

            # Use the original carry value so the scenario observes unchanged policy
            # initialization.
            return 0

        def act(self, obs, done, legal_moves, rng, hidden_state, eval_mode):
            """Record or return the scenario policy action and recurrent state.

            Args:
                obs: Current observations keyed by environment agent.
                done: Whether the previous transition ended the game.
                legal_moves: Legal-action masks keyed by environment agent.
                rng: JAX key at the current evaluation phase.
                hidden_state: Policy recurrent state carried between turns.
                eval_mode: Action selection mode supplied to the policy.

            Returns:
                Scenario actions and the corresponding recurrent state.
            """

            # Preserve the scenario action and carry behavior on both bot and policy
            # turns.
            self.calls.append(
                {
                    "turn": int(np.asarray(obs["agent_0"])[0]),
                    "done": done,
                    "hidden_state": hidden_state,
                    "eval_mode": eval_mode,
                }
            )

            return [10, 10], hidden_state + 1

    return FakePolicy


def _make_hidden_state_client(request_actors, notified_actors):
    """Build a fresh hidden state client class for this scenario.

    Args:
        request_actors: List recording requested bot actors in this scenario.
        notified_actors: List recording notified actors in this scenario.

    Returns:
        Fresh scenario class retaining the original local dependencies.
    """

    # Create a fresh local class so its original scenario state and dependencies remain
    # isolated.
    class FakeClient:
        def __init__(self, url):
            """Initialize the scenario object with its original state.

            Args:
                url: Bot endpoint supplied to the fake client.
            """

            # The fake client accepts the URL without establishing a real connection.
            pass

        def __enter__(self):
            """Return this scenario client when entering its context.

            Returns:
                This scenario client.
            """

            # Use this same fake client throughout the game context.
            return self

        def __exit__(self, exc_type, exc, traceback):
            """Preserve the scenario context exit behavior.

            Args:
                exc_type: Exception type supplied by the context manager protocol.
                exc: Original adapter exception.
                traceback: Traceback supplied by the context manager protocol.

            Returns:
                False so context exceptions propagate.
            """

            # Leave exceptions visible to the driver and the scenario assertions.
            return False

        def start_game(self, **kwargs):
            """Accept the original scenario game initialization request.

            Args:
                kwargs: Keyword arguments passed through the existing test seam.
            """

            # Accept initialization without opening a socket or running the external
            # bot.
            pass

        def request_action(self):
            """Return or raise the bot response prescribed by this scenario.

            Returns:
                Bot action prescribed for the current scenario step.
            """

            # Keep the original response or failure sequence used to exercise this
            # adapter boundary.
            request_actors.append(1)

            return {"type": 2, "target": 0, "value": 0}

        def notify_action(self, *, actor, action):
            """Record or raise the adapter notification prescribed by this scenario.

            Args:
                actor: Seat taking the current action.
                action: Action expressed in the bot protocol.

            Returns:
                Scenario acknowledgement of the notification.
            """

            # Preserve the scenario notification response or failure after the
            # environment step.
            notified_actors.append(actor)

            return {"type": "action-applied"}

    return FakeClient

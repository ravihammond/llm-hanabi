"""Existing WillFlame lifecycle scenarios."""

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

ROOT = Path(__file__).resolve().parents[2]
BOT_ENGINE = (
    ROOT / "third_party" / "willflame-bot" / "src" / "conventions" / "h-group.js"
)

pytestmark = pytest.mark.jax


def test_run_eval_terminates_spawned_adapter_on_game_error(
    monkeypatch, tmp_path
) -> None:
    """Verify run eval terminates spawned adapter on game error.

    Args:
        monkeypatch: Pytest fixture for restoring patched dependencies.
        tmp_path: Temporary directory supplied by pytest.
    """

    # Raise during gameplay after startup and check graceful adapter cleanup without an
    # artifact.
    from willflame_interface import eval_driver

    FakeProcess = _make_game_error_process()

    process = FakeProcess()
    output_path = tmp_path / "results.json"

    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())
    monkeypatch.setattr(eval_driver, "_free_port", lambda: 43210)
    monkeypatch.setattr(eval_driver, "_spawn_adapter", lambda *args, **kwargs: process)
    monkeypatch.setattr(eval_driver, "_wait_for_server", lambda *args, **kwargs: None)

    def raise_from_game(*args, **kwargs):
        """Raise the game error prescribed by the cleanup scenario.

        Args:
            args: Positional arguments passed through the existing test seam.
            kwargs: Keyword arguments passed through the existing test seam.
        """

        # Raise after adapter startup to exercise the existing outer cleanup path.
        raise RuntimeError("game failed")

    monkeypatch.setattr(eval_driver, "_play_one_game", raise_from_game)

    with pytest.raises(RuntimeError, match="game failed"):
        eval_driver.run_eval(
            policy_config=tmp_path / "policy.yaml",
            num_games=1,
            policy_seat=0,
            output_path=output_path,
        )

    assert process.terminated
    assert not process.killed
    assert not output_path.exists()


def test_run_eval_terminates_spawned_adapter_after_success(
    monkeypatch, tmp_path
) -> None:
    """Verify run eval terminates spawned adapter after success.

    Args:
        monkeypatch: Pytest fixture for restoring patched dependencies.
        tmp_path: Temporary directory supplied by pytest.
    """

    # Complete the scripted game and verify that the adapter process is terminated
    # normally.
    from willflame_interface import eval_driver

    FakeProcess = _make_success_process()

    process = FakeProcess()

    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())
    monkeypatch.setattr(eval_driver, "_free_port", lambda: 43210)
    monkeypatch.setattr(eval_driver, "_spawn_adapter", lambda *args, **kwargs: process)
    monkeypatch.setattr(eval_driver, "_wait_for_server", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        eval_driver,
        "_play_one_game",
        lambda **kwargs: eval_driver.GameResult(
            game_index=kwargs["game_index"],
            policy_seat=0,
            bot_seat=1,
            score=13,
            bombed=False,
            turns=30,
        ),
    )

    result = eval_driver.run_eval(
        policy_config=tmp_path / "policy.yaml",
        num_games=1,
        policy_seat=0,
        output_path=tmp_path / "results.json",
    )

    assert result.adapter_pid == 12345
    assert process.terminated
    assert not process.killed


def test_run_eval_terminates_spawned_adapter_on_startup_error(
    monkeypatch, tmp_path
) -> None:
    """Verify run eval terminates spawned adapter on startup error.

    Args:
        monkeypatch: Pytest fixture for restoring patched dependencies.
        tmp_path: Temporary directory supplied by pytest.
    """

    # Fail the listener wait and preserve both shutdown behavior and captured startup
    # diagnostics.
    from willflame_interface import eval_driver

    FakeProcess = _make_startup_error_process()

    process = FakeProcess()

    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())
    monkeypatch.setattr(eval_driver, "_free_port", lambda: 43210)
    monkeypatch.setattr(eval_driver, "_spawn_adapter", lambda *args, **kwargs: process)
    monkeypatch.setattr(
        eval_driver,
        "_wait_for_server",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            TimeoutError("adapter did not start")
        ),
    )

    with pytest.raises(RuntimeError) as exc_info:
        eval_driver.run_eval(
            policy_config=tmp_path / "policy.yaml",
            num_games=1,
            policy_seat=0,
        )

    assert "adapter did not start" in str(exc_info.value)
    assert "adapter stderr" in str(exc_info.value)
    assert process.terminated
    assert not process.killed


def _make_game_error_process():
    """Build a fresh game error process class for this scenario.

    Returns:
        Fresh scenario class retaining the original local dependencies.
    """

    # Create a fresh local class so its original scenario state and dependencies remain
    # isolated.
    class FakeProcess:
        def __init__(self) -> None:
            """Initialize the scenario object with its original state.

            """

            # Initialize the state fields read or asserted by this scenario.
            self.terminated = False
            self.killed = False

        def terminate(self) -> None:
            """Record the requested process termination.

            """

            # Record graceful shutdown so the scenario can distinguish it from a forced
            # kill.
            self.terminated = True

        def wait(self, timeout=None) -> int:
            """Return the process exit status prescribed by this scenario.

            Args:
                timeout: Maximum time to wait, in seconds.

            Returns:
                The scenario process exit status.
            """

            # The fake process has already exited; no real subprocess wait occurs.
            return 0

        def kill(self) -> None:
            """Record the requested forced process termination.

            """

            # Record whether the driver escalated shutdown to a forced kill.
            self.killed = True

    return FakeProcess


def _make_success_process():
    """Build a fresh success process class for this scenario.

    Returns:
        Fresh scenario class retaining the original local dependencies.
    """

    # Create a fresh local class so its original scenario state and dependencies remain
    # isolated.
    class FakeProcess:
        pid = 12345

        def __init__(self) -> None:
            """Initialize the scenario object with its original state.

            """

            # Initialize the state fields read or asserted by this scenario.
            self.terminated = False
            self.killed = False

        def terminate(self) -> None:
            """Record the requested process termination.

            """

            # Record graceful shutdown so the scenario can distinguish it from a forced
            # kill.
            self.terminated = True

        def wait(self, timeout=None) -> int:
            """Return the process exit status prescribed by this scenario.

            Args:
                timeout: Maximum time to wait, in seconds.

            Returns:
                The scenario process exit status.
            """

            # The fake process has already exited; no real subprocess wait occurs.
            return 0

        def kill(self) -> None:
            """Record the requested forced process termination.

            """

            # Record whether the driver escalated shutdown to a forced kill.
            self.killed = True

    return FakeProcess


def _make_startup_error_process():
    """Build a fresh startup error process class for this scenario.

    Returns:
        Fresh scenario class retaining the original local dependencies.
    """

    # Create a fresh local class so its original scenario state and dependencies remain
    # isolated.
    class FakeProcess:
        def __init__(self) -> None:
            """Initialize the scenario object with its original state.

            """

            # Initialize the state fields read or asserted by this scenario.
            self.terminated = False
            self.killed = False
            self.stdout = io.StringIO("adapter stdout\n")
            self.stderr = io.StringIO("adapter stderr\n")

        def terminate(self) -> None:
            """Record the requested process termination.

            """

            # Record graceful shutdown so the scenario can distinguish it from a forced
            # kill.
            self.terminated = True

        def wait(self, timeout=None) -> int:
            """Return the process exit status prescribed by this scenario.

            Args:
                timeout: Maximum time to wait, in seconds.

            Returns:
                The scenario process exit status.
            """

            # The fake process has already exited; no real subprocess wait occurs.
            return 0

        def kill(self) -> None:
            """Record the requested forced process termination.

            """

            # Record whether the driver escalated shutdown to a forced kill.
            self.killed = True

    return FakeProcess

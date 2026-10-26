from __future__ import annotations

import json
import os
import re
import time
import warnings
from pathlib import Path
from urllib.request import urlopen

import pytest
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect


def _descriptor(launch_url: str) -> dict:
    """Read the public terminal descriptor from its browser bootstrap.

    Args:
        launch_url: Scenario value for launch url.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the descriptor behavior used by this scenario.
    with urlopen(launch_url, timeout=2) as response:
        html = response.read().decode()
    assignment = re.search(r"window\.name=(.*);location\.replace", html)
    assert assignment is not None
    return json.loads(json.loads(assignment.group(1)))


def _replay(connection) -> tuple[dict, bytes, dict]:
    """Receive one complete transcript replay and its boundary metadata.

    Args:
        connection: Scenario value for connection.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the replay behavior used by this scenario.
    while True:
        message = connection.recv(timeout=2)
        if isinstance(message, str):
            start = json.loads(message)
            if start["type"] == "replay-start":
                break
    output = bytearray()
    while True:
        message = connection.recv(timeout=2)
        if isinstance(message, str):
            return start, bytes(output), json.loads(message)
        output.extend(message)


def _receive_until(connection, marker: bytes) -> bytes:
    """Collect terminal output through the requested byte marker.

    Args:
        connection: Scenario value for connection.
        marker: Scenario value for marker.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the receive until behavior used by this scenario.
    output = bytearray()
    while marker not in output:
        message = connection.recv(timeout=2)
        if isinstance(message, bytes):
            output.extend(message)
    return bytes(output)


def _receive_until_pattern(connection, pattern: bytes, initial: bytes = b"") -> bytes:
    """Extend a transcript until it contains the requested output pattern.

    Args:
        connection: Scenario value for connection.
        pattern: Scenario value for pattern.
        initial: Scenario value for initial.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the receive until pattern behavior used by this scenario.
    output = bytearray(initial)
    while re.search(pattern, output) is None:
        message = connection.recv(timeout=2)
        if isinstance(message, bytes):
            output.extend(message)
    return bytes(output)


def test_profiler_terminal_starts_turn_zero_in_an_interactive_shell(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Initial output proves execution rather than echoing the queued command.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the profiler terminal starts turn zero in an interactive shell scenario and
    # check its observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    monkeypatch.setenv("ZDOTDIR", str(tmp_path))
    target = "http://127.0.0.1:1212/join/local-human"
    with BrowserTerminal(repository_root=tmp_path, profiler=True) as terminal:
        terminal.reset_sessions()
        terminal.start_session(0, ("printf", "\\002%s\\003", "__TURN_ZERO__"))
        descriptor = _descriptor(terminal.launch_url(target))
        with connect(
            descriptor["endpoint"],
            origin="http://127.0.0.1:1212",
            proxy=None,
            compression=None,
        ) as connection:
            start, replay, end = _replay(connection)
            completed = b"\x02__TURN_ZERO__\x03"
            if completed not in replay:
                replay += _receive_until(connection, completed)

    assert descriptor["mode"] == "hsm-profiler"
    assert start == {"type": "replay-start", "generation": 1, "boundary": 0}
    assert end == {"type": "replay-end", "generation": 1, "boundary": 0}
    assert completed in replay


def test_profiler_terminal_switches_between_concurrent_persistent_sessions(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Navigation selects retained shells while their commands run independently.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the profiler terminal switches between concurrent persistent sessions
    # scenario and check its observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    monkeypatch.setenv("ZDOTDIR", str(tmp_path))
    target = "http://127.0.0.1:1212/join/local-human"
    with BrowserTerminal(repository_root=tmp_path, profiler=True) as terminal:
        terminal.reset_sessions()
        terminal.start_session(
            0,
            ("sh", "-c", "printf __ZERO_RUNNING__; sleep 30"),
        )
        terminal.start_session(1, ("printf", "__ONE_READY__"))
        descriptor = _descriptor(terminal.launch_url(target))
        with connect(
            descriptor["endpoint"],
            origin="http://127.0.0.1:1212",
            proxy=None,
            compression=None,
        ) as connection:
            _, zero_replay, _ = _replay(connection)
            if b"__ZERO_RUNNING__" not in zero_replay:
                zero_replay += _receive_until(connection, b"__ZERO_RUNNING__")
            connection.send(
                json.dumps({"type": "select-boundary", "boundary": 1}),
            )
            start, one_replay, end = _replay(connection)
            if b"__ONE_READY__" not in one_replay:
                one_replay += _receive_until(connection, b"__ONE_READY__")
            connection.send(b"printf __INPUT_ONE__\n")
            one_live = _receive_until(connection, b"__INPUT_ONE__")
            connection.send(
                json.dumps({"type": "select-boundary", "boundary": 0}),
            )
            _, revisited_zero, _ = _replay(connection)

    assert b"__ZERO_RUNNING__" in zero_replay
    assert start == {"type": "replay-start", "generation": 1, "boundary": 1}
    assert end == {"type": "replay-end", "generation": 1, "boundary": 1}
    assert b"__ONE_READY__" in one_replay
    assert b"__INPUT_ONE__" in one_live
    assert b"__ZERO_RUNNING__" in revisited_zero


def test_profiler_terminal_reset_replaces_same_numbered_sessions(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Restart replaces a boundary's process and transcript with a new generation.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the profiler terminal reset replaces same numbered sessions scenario and
    # check its observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    monkeypatch.setenv("ZDOTDIR", str(tmp_path))
    target = "http://127.0.0.1:1212/join/local-human"
    with BrowserTerminal(repository_root=tmp_path, profiler=True) as terminal:
        terminal.reset_sessions()
        terminal.start_session(
            0,
            ("sh", "-c", "printf __OLD_JOB__%s $$; sleep 30"),
        )
        descriptor = _descriptor(terminal.launch_url(target))
        with connect(
            descriptor["endpoint"],
            origin="http://127.0.0.1:1212",
            proxy=None,
            compression=None,
        ) as connection:
            _, old_output, _ = _replay(connection)
            old_output = _receive_until_pattern(
                connection,
                rb"__OLD_JOB__[0-9]+",
                old_output,
            )
            match = re.search(rb"__OLD_JOB__([0-9]+)", old_output)
            assert match is not None
            old_pid = int(match.group(1))

            terminal.reset_sessions()
            reset = json.loads(connection.recv(timeout=2))
            terminal.start_session(0, ("printf", "__NEW_ATTEMPT__"))
            start, new_output, _ = _replay(connection)
            if b"__NEW_ATTEMPT__" not in new_output:
                new_output += _receive_until(connection, b"__NEW_ATTEMPT__")

    assert reset == {"type": "profiler-reset", "generation": 2}
    assert start == {"type": "replay-start", "generation": 2, "boundary": 0}
    assert b"__NEW_ATTEMPT__" in new_output
    assert b"__OLD_JOB__" not in new_output
    try:
        os.kill(old_pid, 0)
    except ProcessLookupError:
        pass
    else:
        raise AssertionError(f"old profiler job {old_pid} survived reset")


def test_profiler_terminal_answers_unavailable_boundaries_with_latest_floor(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Missing reports select the latest available earlier boundary.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the profiler terminal answers unavailable boundaries with latest floor
    # scenario and check its observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    monkeypatch.setenv("ZDOTDIR", str(tmp_path))
    target = "http://127.0.0.1:1212/join/local-human"
    with BrowserTerminal(repository_root=tmp_path, profiler=True) as terminal:
        terminal.reset_sessions()
        for turn in range(3):
            terminal.start_session(turn, ("printf", f"__TURN_{turn}__"))
        descriptor = _descriptor(terminal.launch_url(target))
        with connect(
            descriptor["endpoint"],
            origin="http://127.0.0.1:1212",
            proxy=None,
            compression=None,
        ) as connection:
            _replay(connection)
            connection.send(
                json.dumps({"type": "select-boundary", "boundary": 2}),
            )
            _replay(connection)
            connection.send(
                json.dumps({"type": "select-boundary", "boundary": 4}),
            )
            fallback, _, _ = _replay(connection)
            terminal.start_session(3, ("printf", "__TURN_3__"))
            improved, _, _ = _replay(connection)

    assert fallback == {
        "type": "replay-start",
        "generation": 1,
        "boundary": 2,
    }
    assert improved == {
        "type": "replay-start",
        "generation": 1,
        "boundary": 3,
    }


def test_profiler_terminal_does_not_show_a_future_boundary_without_a_floor(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """A requested early boundary cannot expose a later report.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the profiler terminal does not show a future boundary without a floor
    # scenario and check its observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    monkeypatch.setenv("ZDOTDIR", str(tmp_path))
    target = "http://127.0.0.1:1212/join/local-human"
    with BrowserTerminal(repository_root=tmp_path, profiler=True) as terminal:
        terminal.reset_sessions()
        terminal.start_session(1, ("printf", "__TURN_1__"))
        descriptor = _descriptor(terminal.launch_url(target))
        with connect(
            descriptor["endpoint"],
            origin="http://127.0.0.1:1212",
            proxy=None,
            compression=None,
        ) as connection:
            initial, output, _ = _replay(connection)
            connection.send(json.dumps({"type": "select-boundary", "boundary": 0}))
            unavailable, _, _ = _replay(connection)
            connection.send(json.dumps({"type": "select-boundary", "boundary": 1}))
            selected, _, _ = _replay(connection)

    assert initial["boundary"] == 0
    assert b"__TURN_1__" not in output
    assert unavailable["boundary"] == 0
    assert selected["boundary"] == 1


def test_profiler_terminal_keeps_failed_commands_interactive_and_resizes_all(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Command failure leaves an interactive shell with the current terminal size.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the profiler terminal keeps failed commands interactive and resizes all
    # scenario and check its observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    monkeypatch.setenv("ZDOTDIR", str(tmp_path))
    target = "http://127.0.0.1:1212/join/local-human"
    with BrowserTerminal(repository_root=tmp_path, profiler=True) as terminal:
        terminal.reset_sessions()
        terminal.start_session(
            0,
            ("sh", "-c", "printf __FAILED_COMMAND__; exit 7"),
        )
        terminal.start_session(1, ("printf", "__SECOND_COMMAND__"))
        descriptor = _descriptor(terminal.launch_url(target))
        with connect(
            descriptor["endpoint"],
            origin="http://127.0.0.1:1212",
            proxy=None,
            compression=None,
        ) as connection:
            _replay(connection)
            connection.send(
                json.dumps({"type": "resize", "rows": 37, "cols": 101}),
            )
            connection.send(b"printf __ZERO_SIZE__; stty size\n")
            zero = _receive_until(connection, b"__ZERO_SIZE__37 101")
            connection.send(
                json.dumps({"type": "select-boundary", "boundary": 1}),
            )
            _replay(connection)
            connection.send(b"printf __ONE_SIZE__; stty size\n")
            one = _receive_until(connection, b"__ONE_SIZE__37 101")

    assert b"__ZERO_SIZE__37 101" in zero
    assert b"__ONE_SIZE__37 101" in one


def test_profiler_terminal_reconnects_to_hidden_output_without_rerunning(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Reconnection restores output produced while another terminal was selected.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the profiler terminal reconnects to hidden output without rerunning scenario
    # and check its observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    monkeypatch.setenv("ZDOTDIR", str(tmp_path))
    target = "http://127.0.0.1:1212/join/local-human"
    with BrowserTerminal(repository_root=tmp_path, profiler=True) as terminal:
        terminal.reset_sessions()
        terminal.start_session(0, ("printf", "__VISIBLE__"))
        terminal.start_session(
            1,
            (
                "sh",
                "-c",
                "echo executed >> execution.log; sleep 0.1; printf __HIDDEN_ONCE__",
            ),
        )
        descriptor = _descriptor(terminal.launch_url(target))
        with connect(
            descriptor["endpoint"],
            origin="http://127.0.0.1:1212",
            proxy=None,
            compression=None,
        ) as first:
            _replay(first)
            time.sleep(0.2)
            first.send(
                json.dumps({"type": "select-boundary", "boundary": 1}),
            )
            _, hidden, _ = _replay(first)
        with connect(
            descriptor["endpoint"],
            origin="http://127.0.0.1:1212",
            proxy=None,
            compression=None,
        ) as second:
            _, reconnected, _ = _replay(second)

    assert hidden.count(b"__HIDDEN_ONCE__") == 2
    assert reconnected.count(b"__HIDDEN_ONCE__") == 2
    assert (tmp_path / "execution.log").read_text().splitlines() == ["executed"]


def test_profiler_terminal_rejects_invalid_boundary_selection(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Malformed boundary selections close the connection with a protocol error.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the profiler terminal rejects invalid boundary selection scenario and check
    # its observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    monkeypatch.setenv("ZDOTDIR", str(tmp_path))
    target = "http://127.0.0.1:1212/join/local-human"
    with BrowserTerminal(repository_root=tmp_path, profiler=True) as terminal:
        terminal.reset_sessions()
        terminal.start_session(0, ("printf", "__READY__"))
        descriptor = _descriptor(terminal.launch_url(target))
        with connect(
            descriptor["endpoint"],
            origin="http://127.0.0.1:1212",
            proxy=None,
            compression=None,
        ) as connection:
            _replay(connection)
            connection.send(
                json.dumps({"type": "select-boundary", "boundary": True}),
            )
            with pytest.raises(ConnectionClosed) as error:
                connection.recv(timeout=2)

    assert error.value.rcvd is not None
    assert error.value.rcvd.code == 1003


@pytest.mark.jax
def test_profiler_reset_avoids_fork_after_jax_initialization(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """A replacement profiler shell must not fork the JAX parent.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the profiler reset avoids fork after jax initialization scenario and check
    # its observable outcome.

    import jax.numpy as jnp

    from hanabi_live.browser_terminal import BrowserTerminal

    jnp.arange(1).block_until_ready()
    monkeypatch.setenv("ZDOTDIR", str(tmp_path))
    target = "http://127.0.0.1:1212/join/local-human"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with BrowserTerminal(repository_root=tmp_path, profiler=True) as terminal:
            terminal.reset_sessions()
            terminal.start_session(0, ("printf", "__INITIAL__"))
            terminal.reset_sessions()
            terminal.start_session(0, ("printf", "__REPLACEMENT__"))

            descriptor = _descriptor(terminal.launch_url(target))
            with connect(
                descriptor["endpoint"],
                origin="http://127.0.0.1:1212",
                proxy=None,
                compression=None,
            ) as connection:
                start, output, _ = _replay(connection)
                if b"__REPLACEMENT__" not in output:
                    output += _receive_until(connection, b"__REPLACEMENT__")

    assert start == {"type": "replay-start", "generation": 2, "boundary": 0}
    assert b"__REPLACEMENT__" in output
    assert not any(
        item.category is RuntimeWarning and "os.fork() was called" in str(item.message)
        for item in caught
    )

from __future__ import annotations

import json
import os
import re
import signal
import socket
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen

import psutil
import pytest
from websockets.exceptions import (
    ConnectionClosed,
    ConnectionClosedError,
    InvalidStatus,
)
from websockets.sync.client import connect


def _terminal_descriptor(launch_url: str) -> dict:
    """Exercise terminal descriptor at the test boundary.

    Args:
        launch_url: Scenario value for launch url.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the terminal descriptor behavior used by this scenario.
    with urlopen(launch_url, timeout=2) as response:
        html = response.read().decode()
    assignment = re.search(r"window\.name=(.*);location\.replace", html)
    assert assignment is not None
    return json.loads(json.loads(assignment.group(1)))


def _finish_replay(connection) -> bytes:
    """Exercise finish replay at the test boundary.

    Args:
        connection: Scenario value for connection.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the finish replay behavior used by this scenario.
    assert json.loads(connection.recv(timeout=2))["type"] == "replay-start"
    replay = bytearray()
    while True:
        message = connection.recv(timeout=2)
        if isinstance(message, str):
            assert json.loads(message)["type"] == "replay-end"
            return bytes(replay)
        replay.extend(message)


def test_terminal_runtime_wraps_a_local_join_url(tmp_path: Path) -> None:
    """Verify terminal runtime wraps a local join url using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the terminal runtime wraps a local join url scenario and check its observable
    # outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    target = "http://127.0.0.1:1212/join/local-human"
    with BrowserTerminal(repository_root=tmp_path) as terminal:
        launch = urlsplit(terminal.launch_url(target))

    assert launch.scheme == "http"
    assert launch.hostname == "127.0.0.1"
    assert launch.port is not None
    assert launch.path.startswith("/launch/")
    assert parse_qs(launch.query) == {"target": [target]}


def test_terminal_listener_binds_only_to_ipv4_loopback(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify terminal listener binds only to ipv4 loopback using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the terminal listener binds only to ipv4 loopback scenario and check its
    # observable outcome.
    import hanabi_live.browser_terminal as browser_terminal

    real_create_server = socket.create_server
    addresses: list[tuple[str, int]] = []

    def record_create_server(address, *args, **kwargs):
        """Exercise record create server at the test boundary.

        Args:
            address: Scenario value for address.
            args: Positional values forwarded by the caller.
            kwargs: Keyword values forwarded by the caller.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the record create server behavior used by this scenario.
        addresses.append(address)
        return real_create_server(address, *args, **kwargs)

    monkeypatch.setattr(
        browser_terminal.socket,
        "create_server",
        record_create_server,
    )
    with browser_terminal.BrowserTerminal(repository_root=tmp_path):
        pass

    assert addresses == [("127.0.0.1", 0)]


def test_terminal_startup_failure_cleans_up_its_shell(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify terminal startup failure cleans up its shell using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the terminal startup failure cleans up its shell scenario and check its
    # observable outcome.
    import hanabi_live.browser_terminal as browser_terminal

    real_killpg = os.killpg
    killed: list[tuple[int, signal.Signals]] = []

    def fail_to_listen(address):
        """Exercise fail to listen at the test boundary.

        Args:
            address: Scenario value for address.
        """
        # Reproduce the boundary failure that the caller must handle.
        raise OSError("listener failed")

    def record_killpg(pid: int, sent_signal: signal.Signals) -> None:
        """Exercise record killpg at the test boundary.

        Args:
            pid: Scenario value for pid.
            sent_signal: Scenario value for sent signal.
        """
        # Preserve the record killpg behavior used by this scenario.
        killed.append((pid, sent_signal))
        real_killpg(pid, sent_signal)

    monkeypatch.setattr(browser_terminal.socket, "create_server", fail_to_listen)
    monkeypatch.setattr(browser_terminal.os, "killpg", record_killpg)
    terminal = browser_terminal.BrowserTerminal(repository_root=tmp_path)
    try:
        with pytest.raises(OSError, match="listener failed"):
            terminal.start()
        assert any(sent_signal == signal.SIGHUP for _, sent_signal in killed)
    finally:
        terminal.stop()


def test_terminal_spawn_failure_closes_pty_descriptors(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """A failed spawn must release both parent-owned PTY descriptors.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the terminal spawn failure closes pty descriptors scenario and check its
    # observable outcome.

    import hanabi_live.browser_terminal as browser_terminal

    descriptors = os.openpty()

    def fail_spawn(*_args, **_kwargs) -> int:
        """Exercise fail spawn at the test boundary.

        Args:
            _args: Scenario value for args.
            _kwargs: Scenario value for kwargs.
        """
        # Reproduce the boundary failure that the caller must handle.
        raise OSError("spawn failed")

    monkeypatch.setattr(browser_terminal.os, "openpty", lambda: descriptors)
    monkeypatch.setattr(browser_terminal.os, "posix_spawn", fail_spawn)
    terminal = browser_terminal.BrowserTerminal(repository_root=tmp_path)
    try:
        with pytest.raises(OSError, match="spawn failed"):
            terminal.start()
        for descriptor in descriptors:
            with pytest.raises(OSError):
                os.fstat(descriptor)
    finally:
        for descriptor in descriptors:
            try:
                os.close(descriptor)
            except OSError:
                pass


def test_launch_page_transfers_private_descriptor_then_redirects(
    tmp_path: Path,
) -> None:
    """Verify launch page transfers private descriptor then redirects using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the launch page transfers private descriptor then redirects scenario and
    # check its observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    target = "http://localhost:1212/join/local-human"
    with BrowserTerminal(repository_root=tmp_path) as terminal:
        with urlopen(terminal.launch_url(target), timeout=2) as response:
            html = response.read().decode()

    assignment = re.search(r"window\.name=(.*);location\.replace", html)
    assert assignment is not None
    descriptor = json.loads(json.loads(assignment.group(1)))
    assert response.status == 200
    assert descriptor["version"] == 1
    endpoint_pattern = r"ws://127\.0\.0\.1:\d+/terminal/[^/]+"
    assert re.fullmatch(endpoint_pattern, descriptor["endpoint"])
    assert f"location.replace({json.dumps(target)})" in html


def test_launch_page_does_not_leak_or_cache_the_capability(
    tmp_path: Path,
) -> None:
    """Verify launch page does not leak or cache the capability using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the launch page does not leak or cache the capability scenario and check its
    # observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    target = "http://127.0.0.1:1212/join/local-human"
    with BrowserTerminal(repository_root=tmp_path) as terminal:
        with urlopen(terminal.launch_url(target), timeout=2) as response:
            response.read()
            headers = response.headers

    assert headers.get_content_type() == "text/html"
    assert headers["Cache-Control"] == "no-store"
    assert headers["Referrer-Policy"] == "no-referrer"


def test_terminal_rejects_a_traversing_join_target(tmp_path: Path) -> None:
    """Verify terminal rejects a traversing join target using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the terminal rejects a traversing join target scenario and check its
    # observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    with BrowserTerminal(repository_root=tmp_path) as terminal:
        with pytest.raises(ValueError, match="local Hanabi join URL"):
            terminal.launch_url("http://127.0.0.1:1212/join/../admin")


@pytest.mark.parametrize(
    "target",
    [
        "http://127.0.0.1:1212/join/.",
        "http://127.0.0.1:1212/join/%2e%2e",
        "http://127.0.0.1:1212/join/token?terminal=unexpected",
        "http://127.0.0.1:1212/join/token#unexpected",
    ],
)
def test_terminal_rejects_an_ambiguous_join_target(
    tmp_path: Path,
    target: str,
) -> None:
    """Verify terminal rejects an ambiguous join target using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        target: Scenario value for target.
    """
    # Exercise the terminal rejects an ambiguous join target scenario and check its
    # observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    with BrowserTerminal(repository_root=tmp_path) as terminal:
        with pytest.raises(ValueError, match="local Hanabi join URL"):
            terminal.launch_url(target)


def test_launch_page_rejects_a_changed_local_target(tmp_path: Path) -> None:
    """Verify launch page rejects a changed local target using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the launch page rejects a changed local target scenario and check its
    # observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    original = "http://127.0.0.1:1212/join/local-human"
    with BrowserTerminal(repository_root=tmp_path) as terminal:
        launch = terminal.launch_url(original)
        changed = launch.replace("local-human", "another-human")
        with pytest.raises(HTTPError) as error:
            urlopen(changed, timeout=2)

    assert error.value.code == 400


@pytest.mark.parametrize(
    "origin",
    [None, "https://public.example", "http://127.0.0.1:9999"],
)
def test_terminal_socket_rejects_nonlocal_origins(
    tmp_path: Path,
    origin: str | None,
) -> None:
    """Verify terminal socket rejects nonlocal origins using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        origin: Scenario value for origin.
    """
    # Exercise the terminal socket rejects nonlocal origins scenario and check its
    # observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    target = "http://127.0.0.1:1212/join/local-human"
    with BrowserTerminal(repository_root=tmp_path) as terminal:
        descriptor = _terminal_descriptor(terminal.launch_url(target))
        with pytest.raises(InvalidStatus):
            connect(
                descriptor["endpoint"],
                origin=origin,
                proxy=None,
                compression=None,
            )


def test_terminal_socket_rejects_the_wrong_capability(tmp_path: Path) -> None:
    """Verify terminal socket rejects the wrong capability using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the terminal socket rejects the wrong capability scenario and check its
    # observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    target = "http://127.0.0.1:1212/join/local-human"
    with BrowserTerminal(repository_root=tmp_path) as terminal:
        descriptor = _terminal_descriptor(terminal.launch_url(target))
        endpoint = descriptor["endpoint"].rsplit("/", 1)[0] + "/wrong"
        with connect(
            endpoint,
            origin="http://127.0.0.1:1212",
            proxy=None,
            compression=None,
        ) as connection:
            with pytest.raises(ConnectionClosedError) as error:
                connection.recv(timeout=2)

    assert error.value.rcvd is not None
    assert error.value.rcvd.code == 1008


def test_terminal_socket_rejects_a_malformed_resize(tmp_path: Path) -> None:
    """Verify terminal socket rejects a malformed resize using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the terminal socket rejects a malformed resize scenario and check its
    # observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    target = "http://127.0.0.1:1212/join/local-human"
    with BrowserTerminal(repository_root=tmp_path) as terminal:
        descriptor = _terminal_descriptor(terminal.launch_url(target))
        with connect(
            descriptor["endpoint"],
            origin="http://127.0.0.1:1212",
            proxy=None,
            compression=None,
        ) as connection:
            _finish_replay(connection)
            connection.send('{"type":"resize","rows":false,"cols":80}')
            with pytest.raises(ConnectionClosedError) as error:
                connection.recv(timeout=2)

    assert error.value.rcvd is not None
    assert error.value.rcvd.code == 1003


def test_a_new_terminal_client_replaces_the_previous_client(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify a new terminal client replaces the previous client using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the a new terminal client replaces the previous client scenario and check its
    # observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    monkeypatch.setenv("ZDOTDIR", str(tmp_path))
    target = "http://127.0.0.1:1212/join/local-human"
    with BrowserTerminal(repository_root=tmp_path) as terminal:
        descriptor = _terminal_descriptor(terminal.launch_url(target))
        with connect(
            descriptor["endpoint"],
            origin="http://127.0.0.1:1212",
            proxy=None,
            compression=None,
        ) as first:
            _finish_replay(first)
            with connect(
                descriptor["endpoint"],
                origin="http://127.0.0.1:1212",
                proxy=None,
                compression=None,
            ) as second:
                _finish_replay(second)
                with pytest.raises(ConnectionClosed) as error:
                    first.recv(timeout=2)
                second.send(b"printf '\\001__ACTIVE__\\002'\n")
                output = bytearray()
                while b"\x01__ACTIVE__\x02" not in output:
                    message = second.recv(timeout=2)
                    if isinstance(message, bytes):
                        output.extend(message)

    assert error.value.rcvd is not None
    assert error.value.rcvd.reason == "terminal reattached"


def test_shell_is_a_real_inherited_repository_terminal(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify shell is a real inherited repository terminal using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the shell is a real inherited repository terminal scenario and check its
    # observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    monkeypatch.setenv("ZDOTDIR", str(tmp_path))
    monkeypatch.setenv("HANABI_TERMINAL_TEST", "inherited")
    target = "http://127.0.0.1:1212/join/local-human"
    with BrowserTerminal(repository_root=tmp_path) as terminal:
        descriptor = _terminal_descriptor(terminal.launch_url(target))
        with connect(
            descriptor["endpoint"],
            origin="http://127.0.0.1:1212",
            proxy=None,
            compression=None,
        ) as connection:
            _finish_replay(connection)
            command = (
                "printf '__TERM__%s|%s|%s|%s|%s|%s|%s\\n' "
                '"$(test -t 0 && printf yes)" "$PWD" "$HANABI_TERMINAL_TEST" '
                '"$TERM" "$COLORTERM" '
                '"$(case $- in *i*) printf yes;; esac)" '
                '"$(case $0 in -*) printf yes;; esac)"\n'
            )
            connection.send(command.encode())
            output = bytearray()
            while b"__TERM__" not in output or b"truecolor" not in output:
                message = connection.recv(timeout=2)
                if isinstance(message, bytes):
                    output.extend(message)

    expected_parts = [
        f"__TERM__yes|{tmp_path.resolve()}|inherited|",
        "xterm-256color|truecolor|yes|yes",
    ]
    expected = "".join(expected_parts)
    assert expected.encode() in output


def test_browser_resize_changes_the_real_pty_size(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify browser resize changes the real pty size using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the browser resize changes the real pty size scenario and check its
    # observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    monkeypatch.setenv("ZDOTDIR", str(tmp_path))
    target = "http://127.0.0.1:1212/join/local-human"
    with BrowserTerminal(repository_root=tmp_path) as terminal:
        descriptor = _terminal_descriptor(terminal.launch_url(target))
        with connect(
            descriptor["endpoint"],
            origin="http://127.0.0.1:1212",
            proxy=None,
            compression=None,
        ) as connection:
            _finish_replay(connection)
            connection.send(
                json.dumps({"type": "resize", "rows": 37, "cols": 101}),
            )
            connection.send(b"printf '__SIZE__'; stty size\n")
            output = bytearray()
            while b"__SIZE__37 101" not in output:
                message = connection.recv(timeout=2)
                if isinstance(message, bytes):
                    output.extend(message)

    assert b"__SIZE__37 101" in output


def test_browser_resize_notifies_the_foreground_shell(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify browser resize notifies the foreground shell using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the browser resize notifies the foreground shell scenario and check its
    # observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    monkeypatch.setenv("ZDOTDIR", str(tmp_path))
    target = "http://127.0.0.1:1212/join/local-human"
    with BrowserTerminal(repository_root=tmp_path) as terminal:
        descriptor = _terminal_descriptor(terminal.launch_url(target))
        with connect(
            descriptor["endpoint"],
            origin="http://127.0.0.1:1212",
            proxy=None,
            compression=None,
        ) as connection:
            _finish_replay(connection)
            connection.send(
                b"trap 'printf \\\001__WINCH__\\\002' WINCH; "
                b"printf '\\001__READY__\\002'\n",
            )
            output = bytearray()
            while b"\x01__READY__\x02" not in output:
                message = connection.recv(timeout=2)
                if isinstance(message, bytes):
                    output.extend(message)
            connection.send(
                json.dumps({"type": "resize", "rows": 40, "cols": 100}),
            )
            while b"\x01__WINCH__\x02" not in output:
                message = connection.recv(timeout=2)
                if isinstance(message, bytes):
                    output.extend(message)

    assert b"\x01__WINCH__\x02" in output


def test_shell_starts_with_a_usable_terminal_size(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify shell starts with a usable terminal size using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the shell starts with a usable terminal size scenario and check its
    # observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    monkeypatch.setenv("ZDOTDIR", str(tmp_path))
    target = "http://127.0.0.1:1212/join/local-human"
    with BrowserTerminal(repository_root=tmp_path) as terminal:
        descriptor = _terminal_descriptor(terminal.launch_url(target))
        with connect(
            descriptor["endpoint"],
            origin="http://127.0.0.1:1212",
            proxy=None,
            compression=None,
        ) as connection:
            _finish_replay(connection)
            connection.send(b"printf '__INITIAL_SIZE__'; stty size\n")
            output = bytearray()
            while b"__INITIAL_SIZE__24 80" not in output:
                message = connection.recv(timeout=2)
                if isinstance(message, bytes):
                    output.extend(message)

    assert b"__INITIAL_SIZE__24 80" in output


def test_large_terminal_input_reaches_the_shell_without_truncation(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify large terminal input reaches the shell without truncation using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the large terminal input reaches the shell without truncation scenario and
    # check its observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    monkeypatch.setenv("ZDOTDIR", str(tmp_path))
    target = "http://127.0.0.1:1212/join/local-human"
    with BrowserTerminal(repository_root=tmp_path) as terminal:
        descriptor = _terminal_descriptor(terminal.launch_url(target))
        with connect(
            descriptor["endpoint"],
            origin="http://127.0.0.1:1212",
            proxy=None,
            compression=None,
        ) as connection:
            _finish_replay(connection)
            connection.send(
                b"stty -echo -icanon; printf '\\001__READY__\\002'; "
                b"head -c 20000 >/dev/null; stty sane; "
                b"printf '__LAR%s__\\n' GE\n",
            )
            output = bytearray()
            while b"\x01__READY__\x02" not in output:
                message = connection.recv(timeout=2)
                if isinstance(message, bytes):
                    output.extend(message)
            connection.send(b"x" * 20_000)
            while b"__LARGE__" not in output:
                message = connection.recv(timeout=2)
                if isinstance(message, bytes):
                    output.extend(message)

    assert b"__LARGE__" in output


def _replay_after_output(endpoint: str, marker: bytes) -> bytes:
    """Wait for shell output before checking its retained replay.

    Args:
        endpoint: Browser terminal WebSocket endpoint.
        marker: Byte regular expression matching a complete output record.

    Returns:
        Transcript replayed by a fresh connection after the marker was observed.
    """
    # Scheduling may leave output in either the snapshot or its live continuation.
    with connect(
        endpoint, origin="http://127.0.0.1:1212", proxy=None, compression=None
    ) as connection:
        output = bytearray(_finish_replay(connection))
        while re.search(marker, output) is None:
            message = connection.recv(timeout=2)
            if isinstance(message, bytes):
                output.extend(message)

    # The reader writes its transcript before publishing live bytes to the browser.
    with connect(
        endpoint, origin="http://127.0.0.1:1212", proxy=None, compression=None
    ) as connection:
        return _finish_replay(connection)


def test_reload_replays_ansi_and_detached_output_from_the_same_shell(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Retain ANSI output and shell identity across detached execution and reload.

    Args:
        tmp_path: Isolated working and shell startup directory.
        monkeypatch: Environment isolation for shell startup files.
    """
    # Exercise the reload replays ansi and detached output from the same shell scenario and
    # check its observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    monkeypatch.setenv("ZDOTDIR", str(tmp_path))
    target = "http://127.0.0.1:1212/join/local-human"
    with BrowserTerminal(repository_root=tmp_path) as terminal:
        descriptor = _terminal_descriptor(terminal.launch_url(target))
        with connect(
            descriptor["endpoint"],
            origin="http://127.0.0.1:1212",
            proxy=None,
            compression=None,
        ) as connection:
            _finish_replay(connection)
            connection.send(
                b"export TERMINAL_RELOAD=alive; "
                b"printf '__ANSI__\\033[38;2;1;2;3mCOLOR\\033[0m|%s\\n' "
                b"$$; "
                b"sleep 0.1; printf '__DETACHED__%s|%s\\n' "
                b"$TERMINAL_RELOAD $$\n"
            )
        replay = _replay_after_output(
            descriptor["endpoint"], rb"__DETACHED__alive\|[0-9]+\r?\n"
        )

    ansi = b"__ANSI__\x1b[38;2;1;2;3mCOLOR\x1b[0m|"
    assert ansi in replay
    ansi_pid = re.search(rb"__ANSI__.*\|([0-9]+)", replay)
    detached_pid = re.search(rb"__DETACHED__alive\|([0-9]+)", replay)
    assert ansi_pid is not None
    assert detached_pid is not None
    assert ansi_pid.group(1) == detached_pid.group(1)


def test_reconnect_hands_replay_to_live_output_without_a_gap(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify reconnect hands replay to live output without a gap using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the reconnect hands replay to live output without a gap scenario and check
    # its observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    monkeypatch.setenv("ZDOTDIR", str(tmp_path))
    target = "http://127.0.0.1:1212/join/local-human"
    with BrowserTerminal(repository_root=tmp_path) as terminal:
        descriptor = _terminal_descriptor(terminal.launch_url(target))
        with connect(
            descriptor["endpoint"],
            origin="http://127.0.0.1:1212",
            proxy=None,
            compression=None,
        ) as first:
            _finish_replay(first)
            first.send(
                b"for i in {1..60}; do "
                b"printf '\\001__GAP__%02d\\002' $i; "
                b"sleep 0.01; done\n",
            )
            first_output = bytearray()
            while b"\x01__GAP__10\x02" not in first_output:
                message = first.recv(timeout=2)
                if isinstance(message, bytes):
                    first_output.extend(message)
        with connect(
            descriptor["endpoint"],
            origin="http://127.0.0.1:1212",
            proxy=None,
            compression=None,
        ) as second:
            combined = bytearray(_finish_replay(second))
            while b"\x01__GAP__60\x02" not in combined:
                message = second.recv(timeout=2)
                if isinstance(message, bytes):
                    combined.extend(message)

    sequence = re.findall(rb"\x01__GAP__([0-9]{2})\x02", combined)
    assert [int(value) for value in sequence] == list(range(1, 61))


def test_shell_exit_does_not_start_another_shell(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Wait for the original shell to exit before testing terminal reuse.

    Args:
        tmp_path: Isolated working and shell startup directory.
        monkeypatch: Environment isolation for shell startup files.
    """
    from hanabi_live.browser_terminal import BrowserTerminal

    monkeypatch.setenv("ZDOTDIR", str(tmp_path))
    target = "http://127.0.0.1:1212/join/local-human"
    with BrowserTerminal(repository_root=tmp_path) as terminal:
        descriptor = _terminal_descriptor(terminal.launch_url(target))
        with connect(
            descriptor["endpoint"],
            origin="http://127.0.0.1:1212",
            proxy=None,
            compression=None,
        ) as connection:
            _finish_replay(connection)
            connection.send(b"printf '\\001__EXITING__%s\\002' $$; exit\n")
            output = bytearray()
            marker = rb"\x01__EXITING__([0-9]+)\x02"
            while (exiting := re.search(marker, output)) is None:
                message = connection.recv(timeout=2)
                if isinstance(message, bytes):
                    output.extend(message)
        # The known child's exit, rather than its echoed command, gates reconnect.
        try:
            psutil.Process(int(exiting.group(1))).wait(timeout=2)
        except psutil.NoSuchProcess:
            pass
        with connect(
            descriptor["endpoint"],
            origin="http://127.0.0.1:1212",
            proxy=None,
            compression=None,
        ) as connection:
            replay = _finish_replay(connection)
            connection.send(b"printf '__AFTER_EXIT__\\n'\n")
            try:
                message = connection.recv(timeout=0.2)
            except (ConnectionClosed, TimeoutError):
                message = b""

    assert b"__AFTER_EXIT__" not in replay
    assert b"__AFTER_EXIT__" not in message


def test_terminal_shutdown_is_idempotent_and_closes_the_listener(
    tmp_path: Path,
) -> None:
    """Verify terminal shutdown is idempotent and closes the listener using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the terminal shutdown is idempotent and closes the listener scenario and
    # check its observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    terminal = BrowserTerminal(repository_root=tmp_path)
    terminal.start()
    target = "http://127.0.0.1:1212/join/local-human"
    launch = urlsplit(terminal.launch_url(target))

    terminal.stop()
    terminal.stop()

    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", launch.port), timeout=0.2)


def test_terminal_shutdown_closes_an_active_browser_connection(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify terminal shutdown closes an active browser connection using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the terminal shutdown closes an active browser connection scenario and check
    # its observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    monkeypatch.setenv("ZDOTDIR", str(tmp_path))
    target = "http://127.0.0.1:1212/join/local-human"
    terminal = BrowserTerminal(repository_root=tmp_path)
    terminal.start()
    descriptor = _terminal_descriptor(terminal.launch_url(target))
    try:
        with connect(
            descriptor["endpoint"],
            origin="http://127.0.0.1:1212",
            proxy=None,
            compression=None,
        ) as connection:
            _finish_replay(connection)
            terminal.stop()
            with pytest.raises(ConnectionClosed) as error:
                connection.recv(timeout=2)
    finally:
        terminal.stop()

    assert error.value.rcvd is not None
    assert error.value.rcvd.reason == "terminal shutting down"


def test_terminal_shutdown_kills_a_background_shell_job(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify terminal shutdown kills a background shell job using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the terminal shutdown kills a background shell job scenario and check its
    # observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    monkeypatch.setenv("ZDOTDIR", str(tmp_path))
    target = "http://127.0.0.1:1212/join/local-human"
    job_pid: int | None = None
    with BrowserTerminal(repository_root=tmp_path) as terminal:
        descriptor = _terminal_descriptor(terminal.launch_url(target))
        with connect(
            descriptor["endpoint"],
            origin="http://127.0.0.1:1212",
            proxy=None,
            compression=None,
        ) as connection:
            _finish_replay(connection)
            connection.send(b"sleep 30 & printf '__JOB__%s\\n' $!\n")
            output = bytearray()
            while (match := re.search(rb"__JOB__([0-9]+)", output)) is None:
                message = connection.recv(timeout=2)
                if isinstance(message, bytes):
                    output.extend(message)
            job_pid = int(match.group(1))

    assert job_pid is not None
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        try:
            os.kill(job_pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.02)
    else:
        pytest.fail(
            f"background shell job {job_pid} survived terminal shutdown",
        )


def test_terminal_shutdown_force_kills_a_hangup_ignoring_job(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify terminal shutdown force kills a hangup ignoring job using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the terminal shutdown force kills a hangup ignoring job scenario and check
    # its observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    monkeypatch.setenv("ZDOTDIR", str(tmp_path))
    target = "http://127.0.0.1:1212/join/local-human"
    job_pid: int | None = None
    try:
        with BrowserTerminal(repository_root=tmp_path) as terminal:
            descriptor = _terminal_descriptor(terminal.launch_url(target))
            with connect(
                descriptor["endpoint"],
                origin="http://127.0.0.1:1212",
                proxy=None,
                compression=None,
            ) as connection:
                _finish_replay(connection)
                connection.send(
                    b"sh -c 'trap \"\" HUP TERM; exec sleep 30' & "
                    b"printf '\\001__STUBBORN__%s\\002' $!\n",
                )
                output = bytearray()
                marker = rb"\x01__STUBBORN__([0-9]+)\x02"
                while (match := re.search(marker, output)) is None:
                    message = connection.recv(timeout=2)
                    if isinstance(message, bytes):
                        output.extend(message)
                job_pid = int(match.group(1))
        assert job_pid is not None
        with pytest.raises(ProcessLookupError):
            os.kill(job_pid, 0)
    finally:
        if job_pid is not None:
            try:
                os.kill(job_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_terminal_shutdown_finds_jobs_after_the_shell_has_exited(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify terminal shutdown finds jobs after the shell has exited using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the terminal shutdown finds jobs after the shell has exited scenario and
    # check its observable outcome.
    from hanabi_live.browser_terminal import BrowserTerminal

    monkeypatch.setenv("ZDOTDIR", str(tmp_path))
    target = "http://127.0.0.1:1212/join/local-human"
    job_pid: int | None = None
    try:
        with BrowserTerminal(repository_root=tmp_path) as terminal:
            descriptor = _terminal_descriptor(terminal.launch_url(target))
            with connect(
                descriptor["endpoint"],
                origin="http://127.0.0.1:1212",
                proxy=None,
                compression=None,
            ) as connection:
                _finish_replay(connection)
                connection.send(
                    b"sh -c 'trap \"\" HUP TERM; exec sleep 30' & "
                    b"printf '\\001__ORPHAN__%s\\002' $!; exit\n",
                )
                output = bytearray()
                marker = rb"\x01__ORPHAN__([0-9]+)\x02"
                while (match := re.search(marker, output)) is None:
                    message = connection.recv(timeout=2)
                    if isinstance(message, bytes):
                        output.extend(message)
                job_pid = int(match.group(1))
                time.sleep(0.1)
        assert job_pid is not None
        with pytest.raises(ProcessLookupError):
            os.kill(job_pid, 0)
    finally:
        if job_pid is not None:
            try:
                os.kill(job_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

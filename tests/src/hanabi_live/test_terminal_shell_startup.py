"""Verify configured shells through the public browser-terminal connection."""

import json
import os
import signal
import subprocess
from pathlib import Path

import psutil
import pytest
from websockets.sync.client import connect

from hanabi_live.browser_terminal import BrowserTerminal
from tests.src.hanabi_live.test_profiler_worker_terminal import (
    receive_output,
    terminal_endpoint,
)


@pytest.fixture
def shell_configuration(tmp_path: Path, monkeypatch) -> Path:
    """Provide isolated personal configuration without loading the user's files.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the shell configuration behavior used by this scenario.
    monkeypatch.setenv("SHELL", "/bin/zsh")
    monkeypatch.setenv("ZDOTDIR", str(tmp_path))
    monkeypatch.setenv("HSM_PROFILER_SOCKET", "/tmp/startup-fixture.sock")
    monkeypatch.delenv("HANABI_LIVE_TERMINAL", raising=False)
    (tmp_path / ".zshrc").write_text(
        "if [[ ${HANABI_LIVE_TERMINAL:-0} != 1 ]]; then\n"
        '  print initialized >> "$ZDOTDIR/managers.log"\n'
        "fi\n"
        "alias fixture_alias='print alias-kept'\n"
        "PROMPT='%F{green}fixture%f> '\n"
    )
    return tmp_path


@pytest.mark.parametrize("boundary", [None, 0, "worker"])
def test_embedded_shell_skips_managers_and_preserves_configuration(
    shell_configuration: Path, boundary
) -> None:
    """Only embedded shells opt out of expensive personal initialization.

    Args:
        shell_configuration: Scenario value for shell configuration.
        boundary: Scenario value for boundary.
    """
    # Exercise the embedded shell skips managers and preserves configuration scenario and
    # check its observable outcome.
    with BrowserTerminal(
        repository_root=shell_configuration, profiler=boundary is not None
    ) as terminal:
        if boundary is not None:
            terminal.reset_sessions()
            terminal.start_session(boundary, (":",))
        with connect(
            terminal_endpoint(terminal), origin="http://127.0.0.1:1212", proxy=None
        ) as connection:
            if boundary == "worker":
                connection.send(
                    json.dumps({"type": "select-boundary", "boundary": boundary})
                )
            output = receive_output(connection, b"> ")
            connection.send(
                b'print -r -- "embedded=${HANABI_LIVE_TERMINAL:-0};'
                b'alias=$(fixture_alias);socket=$HSM_PROFILER_SOCKET"\n'
            )
            output += receive_output(connection, b"socket=/tmp/startup-fixture.sock")
    assert b"embedded=1;alias=alias-kept;socket=/tmp/startup-fixture.sock" in output
    assert b"\x1b[32mfixture" in output
    assert not (shell_configuration / "managers.log").exists()
    subprocess.run(["/bin/zsh", "-ilc", ":"], check=True, capture_output=True)
    assert (shell_configuration / "managers.log").read_text() == "initialized\n"
    assert "HANABI_LIVE_TERMINAL" not in os.environ


@pytest.mark.parametrize("boundary", [0, "worker"])
def test_initial_command_waits_for_startup_and_executes_once(
    shell_configuration: Path, boundary
) -> None:
    """A command stays invisible until startup finishes, then executes once.

    Args:
        shell_configuration: Scenario value for shell configuration.
        boundary: Scenario value for boundary.
    """
    # Exercise the initial command waits for startup and executes once scenario and check
    # its observable outcome.
    release = shell_configuration / "startup.fifo"
    os.mkfifo(release)
    (shell_configuration / ".zlogin").write_text(
        'print startup-blocked\nread -r release < "$ZDOTDIR/startup.fifo"\n'
    )
    script = shell_configuration / "record-command"
    script.write_text(
        '#!/bin/sh\nprintf "%s\\n" "$1" >> "$2"\nprintf "\\002complete\\003"\n'
    )
    script.chmod(0o700)
    execution_log = shell_configuration / "execution.log"
    argument = "spaces 'quotes' $literal"
    command = (str(script), argument, str(execution_log))
    with BrowserTerminal(
        repository_root=shell_configuration, profiler=True
    ) as terminal:
        terminal.reset_sessions()
        terminal.start_session(boundary, command)
        with connect(
            terminal_endpoint(terminal), origin="http://127.0.0.1:1212", proxy=None
        ) as connection:
            connection.send(
                json.dumps({"type": "select-boundary", "boundary": boundary})
            )
            before_prompt = receive_output(connection, b"startup-blocked")
            assert b"record-command" not in before_prompt
            assert not execution_log.exists()
            with release.open("w") as writer:
                writer.write("continue\n")
            output = receive_output(connection, b"\x02complete\x03")
            assert output.index(b"fixture") < output.index(b"record-command")
            connection.send(b"fixture_alias\n")
            receive_output(connection, b"alias-kept")
    assert execution_log.read_text().splitlines() == [argument]


def _configure_personal_shell(directory: Path) -> None:
    """Create real startup files with completion, history, and a vi-mode hook.

    Args:
        directory: Scenario value for directory.
    """
    # Preserve the configure personal shell behavior used by this scenario.
    for filename, label in (
        (".zshenv", "env"),
        (".zprofile", "profile"),
        (".zlogin", "login"),
    ):
        (directory / filename).write_text(
            f'print {label} >> "$SHELL_FIXTURE_DIRECTORY/order.log"\n'
        )
    (directory / ".zshrc").write_text(
        'print rc >> "$SHELL_FIXTURE_DIRECTORY/order.log"\n'
        "PROMPT='%F{green}fixture%f> '\n"
        'HISTFILE="$SHELL_FIXTURE_DIRECTORY/history"\n'
        "HISTSIZE=100 SAVEHIST=100\nsetopt inc_append_history\n"
        "bindkey -v\n"
        "zle-line-init() { zle -K viins; }\nzle -N zle-line-init\n"
        "autoload -Uz compinit\n"
        'compinit -i -d "$SHELL_FIXTURE_DIRECTORY/completion-cache"\n'
        "_fixture_completion() { compadd -- completion-kept; }\n"
        "compdef _fixture_completion complete_fixture\n"
        'complete_fixture() { printf "\\002completed=%s\\003\\n" "$1"; }\n'
        "alias fixture_alias='printf \"\\002alias-kept\\003\\n\"'\n"
    )


@pytest.mark.parametrize("layout", ["custom", "unset", "redirected"])
def test_commanded_shell_preserves_startup_completion_and_history(
    shell_configuration: Path, monkeypatch, layout: str
) -> None:
    """Initial commands preserve personal startup order and cached completion.

    Args:
        shell_configuration: Scenario value for shell configuration.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        layout: Scenario value for layout.
    """
    # Exercise the commanded shell preserves startup completion and history scenario and
    # check its observable outcome.
    directory = shell_configuration
    if layout == "unset":
        monkeypatch.delenv("ZDOTDIR")
    elif layout == "redirected":
        directory = shell_configuration / "redirected"
        directory.mkdir()
        (shell_configuration / ".zshenv").write_text('ZDOTDIR="$HOME/redirected"\n')
    _configure_personal_shell(directory)
    environment = {
        "HOME": str(shell_configuration),
        "SHELL_FIXTURE_DIRECTORY": str(directory),
    }
    with BrowserTerminal(repository_root=directory, profiler=True) as terminal:
        terminal.reset_sessions()
        terminal.start_session(0, ("fixture_alias",), environment=environment)
        with connect(
            terminal_endpoint(terminal), origin="http://127.0.0.1:1212", proxy=None
        ) as connection:
            receive_output(connection, b"\x02alias-kept\x03")
            cache_time = (directory / "completion-cache").stat().st_mtime_ns
            connection.send(b"complete_fixture comple\t\n")
            receive_output(connection, b"\x02completed=completion-kept\x03")
            connection.send(b'print -r -- "directory=${ZDOTDIR-unset}"\n')
            expected = "unset" if layout == "unset" else str(directory)
            receive_output(connection, f"directory={expected}".encode())
            terminal.start_session(1, ("fixture_alias",), environment=environment)
            connection.send(json.dumps({"type": "select-boundary", "boundary": 1}))
            receive_output(connection, b"\x02alias-kept\x03")
    assert (directory / "completion-cache").stat().st_mtime_ns == cache_time
    expected_order = (
        ["env", "profile", "rc", "login"]
        if layout != "redirected"
        else ["profile", "rc", "login"]
    )
    assert (directory / "order.log").read_text().splitlines() == expected_order * 2
    assert "fixture_alias" in (directory / "history").read_text()


@pytest.mark.parametrize("boundary", [None, 0])
def test_stale_command_transport_cannot_control_a_new_shell(
    shell_configuration: Path, monkeypatch, boundary
) -> None:
    """Inherited startup transport cannot execute a stale command or change home.

    Args:
        shell_configuration: Scenario value for shell configuration.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        boundary: Scenario value for boundary.
    """
    # Exercise the stale command transport cannot control a new shell scenario and check its
    # observable outcome.
    monkeypatch.delenv("ZDOTDIR")
    monkeypatch.setenv("HOME", str(shell_configuration))
    monkeypatch.setenv("HANABI_LIVE_INITIAL_COMMAND", "touch stale-command-ran")
    monkeypatch.setenv("HANABI_LIVE_ORIGINAL_ZDOTDIR", "/missing-old-directory")
    with BrowserTerminal(
        repository_root=shell_configuration, profiler=boundary is not None
    ) as terminal:
        if boundary is not None:
            terminal.reset_sessions()
            terminal.start_session(boundary, ("false",), environment=dict(os.environ))
        with connect(
            terminal_endpoint(terminal), origin="http://127.0.0.1:1212", proxy=None
        ) as connection:
            receive_output(connection, b"> ")
            connection.send(
                b'print -r -- "directory=${ZDOTDIR-unset};'
                b"command=${HANABI_LIVE_INITIAL_COMMAND-unset};"
                b'saved=${HANABI_LIVE_ORIGINAL_ZDOTDIR-unset}"\n'
            )
            receive_output(connection, b"directory=unset;command=unset;saved=unset")
    assert not (shell_configuration / "stale-command-ran").exists()


def test_reset_terminates_a_shell_still_loading_configuration(
    shell_configuration: Path,
) -> None:
    """Restart kills pending startup and runs only the replacement command.

    Args:
        shell_configuration: Scenario value for shell configuration.
    """
    # Exercise the reset terminates a shell still loading configuration scenario and check
    # its observable outcome.
    os.mkfifo(shell_configuration / "startup.fifo")
    login = shell_configuration / ".zlogin"
    login.write_text(
        'print -r -- "blocked=$$"\nread -r release < "$ZDOTDIR/startup.fifo"\n'
    )
    with BrowserTerminal(
        repository_root=shell_configuration, profiler=True
    ) as terminal:
        terminal.reset_sessions()
        terminal.start_session(0, ("touch", "old-command-ran"))
        with connect(
            terminal_endpoint(terminal), origin="http://127.0.0.1:1212", proxy=None
        ) as connection:
            output = receive_output(connection, b"blocked=")
            old_pid = int(output.split(b"blocked=")[1].split()[0])
            terminal.reset_sessions()
            assert not psutil.pid_exists(old_pid)
            login.unlink()
            terminal.start_session(0, ("printf", "\\002replacement\\003"))
            receive_output(connection, b"\x02replacement\x03")
    assert not (shell_configuration / "old-command-ran").exists()


def test_interruption_and_nested_shells_do_not_repeat_initial_command(
    shell_configuration: Path,
) -> None:
    """Ctrl-C returns to a usable shell without rerunning its initial command.

    Args:
        shell_configuration: Scenario value for shell configuration.
    """
    # Exercise the interruption and nested shells do not repeat initial command scenario and
    # check its observable outcome.
    command = (
        "sh",
        "-c",
        'echo run >> execution.log; printf "\\002running\\003"; exec sleep 60',
    )
    with BrowserTerminal(
        repository_root=shell_configuration, profiler=True
    ) as terminal:
        terminal.reset_sessions()
        terminal.start_session(0, command)
        with connect(
            terminal_endpoint(terminal), origin="http://127.0.0.1:1212", proxy=None
        ) as connection:
            receive_output(connection, b"\x02running\x03")
            connection.send(b"\x03")
            receive_output(connection, b"> ")
            connection.send(b'print -r -- "interrupt-status=$?"\n')
            receive_output(connection, b"interrupt-status=130")
            connection.send(b"/bin/zsh -ic 'printf \"\\002nested\\003\"'\n")
            receive_output(connection, b"\x02nested\x03")
            connection.send(b"false\nprint -r -- failure-status=$?\nfixture_alias\n")
            output = receive_output(connection, b"alias-kept")
            assert b"failure-status=1" in output
    assert (shell_configuration / "execution.log").read_text().splitlines() == ["run"]


def test_non_zsh_shell_still_executes_its_initial_command(
    shell_configuration: Path, monkeypatch
) -> None:
    """The existing input pathway remains available for other configured shells.

    Args:
        shell_configuration: Scenario value for shell configuration.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the non zsh shell still executes its initial command scenario and check its
    # observable outcome.
    monkeypatch.setenv("SHELL", "/bin/bash")
    monkeypatch.setenv("HOME", str(shell_configuration))
    with BrowserTerminal(
        repository_root=shell_configuration, profiler=True
    ) as terminal:
        terminal.reset_sessions()
        terminal.start_session(0, ("printf", "\\002bash-ready\\003"))
        with connect(
            terminal_endpoint(terminal), origin="http://127.0.0.1:1212", proxy=None
        ) as connection:
            receive_output(connection, b"\x02bash-ready\x03")
            connection.send(b'printf "directory=%s\\n" "$ZDOTDIR"\n')
            receive_output(connection, f"directory={shell_configuration}".encode())


@pytest.mark.parametrize("already_exited", [False, True])
def test_failed_initial_input_closes_and_reaps_its_shell(
    shell_configuration: Path, monkeypatch, already_exited: bool
) -> None:
    """An operating-system write failure preserves its error and cleans up.

    Args:
        shell_configuration: Scenario value for shell configuration.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        already_exited: Scenario value for already exited.
    """
    # Exercise the failed initial input closes and reaps its shell scenario and check its
    # observable outcome.
    monkeypatch.setenv("SHELL", "/bin/bash")
    monkeypatch.setenv("HOME", str(shell_configuration))
    children, descriptors = [], []
    real_spawn, real_write = os.posix_spawn, os.write

    def record_spawn(*args, **kwargs):
        """Record only the test-owned child created through the real OS seam.

        Args:
            args: Positional values forwarded by the caller.
            kwargs: Keyword values forwarded by the caller.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the record spawn behavior used by this scenario.
        pid = real_spawn(*args, **kwargs)
        children.append(pid)
        return pid

    def fail_initial_write(descriptor, data):
        """Fail terminal input after optionally simulating an exited shell.

        Args:
            descriptor: Scenario value for descriptor.
            data: Scenario value for data.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the fail initial write behavior used by this scenario.
        if not bytes(data).startswith(b"printf"):
            return real_write(descriptor, data)
        descriptors.append(descriptor)
        if already_exited:
            os.killpg(children[0], signal.SIGKILL)
            os.waitpid(children[0], 0)
        raise OSError("initial write failed")

    monkeypatch.setattr(os, "posix_spawn", record_spawn)
    monkeypatch.setattr(os, "write", fail_initial_write)
    try:
        with BrowserTerminal(
            repository_root=shell_configuration, profiler=True
        ) as terminal:
            terminal.reset_sessions()
            with pytest.raises(OSError, match="initial write failed"):
                terminal.start_session(0, ("printf", "ready"))
            assert not psutil.pid_exists(children[0])
            with pytest.raises(OSError):
                os.fstat(descriptors[0])
    finally:
        _clean_failed_startup(children, descriptors)


def _clean_failed_startup(children: list[int], descriptors: list[int]) -> None:
    """Release test-owned resources even when production cleanup is broken.

    Args:
        children: Scenario value for children.
        descriptors: Scenario value for descriptors.
    """
    # Preserve the clean failed startup behavior used by this scenario.
    for pid in children:
        try:
            waited, _ = os.waitpid(pid, os.WNOHANG)
            if not waited:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
        except (ChildProcessError, ProcessLookupError):
            pass
    for descriptor in descriptors:
        try:
            os.close(descriptor)
        except OSError:
            pass

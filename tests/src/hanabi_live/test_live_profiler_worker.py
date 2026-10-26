"""Verify the commands and environment handed to the terminal process boundary."""

from pathlib import Path

import pytest

from hanabi_live.live_hsm_profiler import LiveHsmProfiler
from rl.hsm_profiler import client


class TerminalCommands:
    """Record external shell launches for each replacement attempt."""

    def __init__(self, directory: Path) -> None:
        """Set the socket root and initialize recorded terminal launches.

        Args:
            directory: Temporary root for this terminal’s worker socket directories.
        """

        # Keep the socket root and initialize the terminal’s launch and generation
        # counters.
        self.directory = directory
        self.generation = 0
        self.commands = []
        self.worker_launches = 0
        self.directory_generation = 0

    @property
    def session_directory(self) -> Path:
        """Return this attempt's independent directory.

        Returns:
            Directory allocated to the current terminal generation.
        """

        # Resolve the directory belonging to the current terminal generation.
        return self.directory / str(self.directory_generation)

    def reset_sessions(self, *, preserve_worker=False) -> None:
        """Replace boundary terminals and optionally retain their shared worker.

        Args:
            preserve_worker: Whether the worker and its socket directory survive.
        """
        # The terminal generation changes even when the process directory does not.
        self.generation += 1
        self.commands = [
            entry for entry in self.commands if preserve_worker and entry[0] == "worker"
        ]
        if not preserve_worker:
            self.directory_generation += 1

    def start_session(self, session, command, *, environment=None) -> None:
        """Record the command and child environment crossing the PTY seam.

        Args:
            session: Session identifier distinguishing worker and boundary terminals.
            command: Profiler command arguments passed to the terminal.
            environment: Optional child-process environment passed to the terminal.
        """

        # Record the command and environment before counting worker launches.
        self.commands.append((session, command, environment))
        self.worker_launches += session == "worker"


@pytest.mark.parametrize("seed", (0, 9))
def test_compatible_restart_reuses_worker_and_replaces_attempt(
    monkeypatch, tmp_path, seed
):
    """Reset compatible games through transport while preserving the worker.

    Args:
        monkeypatch: Replacement for the external worker transport.
        tmp_path: Private terminal directory root.
        seed: Same-seed or different-seed replacement game.
    """
    # The transport accepts a reset independently of any game computation.
    resets = []

    def accept_reset(address, **request):
        """Record the reset crossing the worker's external socket seam.

        Args:
            address: Worker socket address receiving the reset request.
            **request: Reset fields forwarded through the external socket seam.

        Returns:
            Accepted reset response carrying the supplied attempt identity.
        """

        # Record the transport request and acknowledge its supplied attempt identity.
        resets.append((address, request))
        return {"accepted": True, "attempt_id": request["attempt_id"]}

    monkeypatch.setattr(client, "request_reset", accept_reset, raising=False)
    terminal = TerminalCommands(tmp_path)
    profiler = LiveHsmProfiler(terminal)
    profiler.start_game({"game": {"game_seed": 0}, "roster_players": [{}] * 5})
    address = str(terminal.session_directory / "hsm.sock")
    opening = terminal.commands[-1][2]
    profiler.restart_game(game_seed=seed)
    assert terminal.worker_launches == 1
    assert str(terminal.session_directory / "hsm.sock") == address
    assert len(resets) == 1 and resets[0][0] == address
    assert resets[0][1]["game_seed"] == seed
    assert resets[0][1]["num_players"] == 5
    replacement = terminal.commands[-1][2]
    assert replacement["HSM_PROFILER_ATTEMPT"] != opening["HSM_PROFILER_ATTEMPT"]
    assert replacement["HSM_PROFILER_ATTEMPT"] == resets[0][1]["attempt_id"]


def test_boundary_commands_keep_reproducible_actions_and_attempt_transport(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Retain reproducible commands while replacing internal attempt identity.

    Args:
        tmp_path: Private terminal directory root.
        monkeypatch: External reset transport substitution.
    """
    # The worker acknowledges resets while boundary commands remain reproducible.
    monkeypatch.setattr(
        client, "request_reset", lambda *args, **kwargs: {"accepted": True}
    )
    terminal = TerminalCommands(tmp_path)
    profiler = LiveHsmProfiler(terminal)
    profiler.start_game({"game": {"game_seed": 0}, "roster_players": [{}] * 5})
    status = {"actions": [{"turn_index": 0, "type": 3, "target": 1, "value": 1}]}
    profiler.observe_status(status)
    profiler.observe_status(status)
    assert [launch[0] for launch in terminal.commands] == ["worker", 0, 1]
    worker, turn_zero, turn_one = terminal.commands
    socket_path = str(terminal.session_directory / "hsm.sock")
    _assert_worker_command(worker, socket_path)
    assert turn_one[1] == (
        "uv",
        "run",
        "hsm-profiler",
        "--inspect-boundary",
        "--preset-actions",
        "28",
        "--num-players",
        "5",
        "--seed",
        "0",
        "--turn",
        "1",
    )
    assert turn_zero[2] == turn_one[2]
    assert turn_zero[2]["HSM_PROFILER_SOCKET"] == socket_path
    assert worker[2] == {"HSM_PROFILER_ATTEMPT": turn_zero[2]["HSM_PROFILER_ATTEMPT"]}
    profiler.restart_game(game_seed=0)
    assert [launch[0] for launch in terminal.commands] == ["worker", 0]
    assert terminal.commands[-1][2] != turn_zero[2]


def _assert_worker_command(worker, socket_path):
    """Require the ordinary worker CLI without an added public attempt option.

    Args:
        worker: Captured external worker process launch.
        socket_path: Stable private worker socket.
    """
    # Attempt identity travels in the environment, keeping this command unchanged.
    assert worker[1] == (
        "uv",
        "run",
        "hsm-profiler",
        "--serve",
        "--socket",
        socket_path,
        "--num-players",
        "5",
        "--seed",
        "0",
    )


def test_failed_worker_is_replaced_with_a_new_socket(monkeypatch, tmp_path):
    """Recover a confirmed worker failure without reusing its terminal or socket.

    Args:
        monkeypatch: External reset transport substitution.
        tmp_path: Private terminal directory root.
    """

    # A stopped worker cannot acknowledge the replacement game.
    def refuse_reset(*args, **kwargs):
        """Model a refused connection at the worker's external transport.

        Args:
            *args: Positional arguments accepted by the substituted boundary.
            **kwargs: Keyword arguments accepted by the substituted boundary.
        """

        # Simulate the failed worker transport so orchestration must replace its
        # process.
        raise ConnectionRefusedError("worker exited")

    monkeypatch.setattr(client, "request_reset", refuse_reset)
    terminal = TerminalCommands(tmp_path)
    profiler = LiveHsmProfiler(terminal)
    profiler.start_game({"game": {"game_seed": 0}, "roster_players": [{}] * 5})
    previous = terminal.session_directory
    profiler.restart_game(game_seed=9)
    assert terminal.worker_launches == 2
    assert terminal.session_directory != previous
    assert [entry[0] for entry in terminal.commands] == ["worker", 0]
    assert terminal.commands[0][1][-1] == "9"


def test_topology_change_replaces_worker_without_resetting_it(monkeypatch, tmp_path):
    """Use a new worker when the required executable shapes change.

    Args:
        monkeypatch: External reset transport substitution.
        tmp_path: Private terminal directory root.
    """

    # A topology change must launch matching shapes instead of resetting old ones.
    def unexpected_reset(*args, **kwargs):
        """Reject a reset request to the incompatible external worker.

        Args:
            *args: Positional arguments accepted by the substituted boundary.
            **kwargs: Keyword arguments accepted by the substituted boundary.
        """

        # Reject a reset call when the changed topology requires a new worker.
        raise AssertionError("incompatible worker received reset")

    monkeypatch.setattr(client, "request_reset", unexpected_reset)
    terminal = TerminalCommands(tmp_path)
    profiler = LiveHsmProfiler(terminal)
    profiler.start_game({"game": {"game_seed": 0}, "roster_players": [{}] * 5})
    previous = terminal.session_directory
    profiler.start_game({"game": {"game_seed": 0}, "roster_players": [{}] * 4})
    assert terminal.worker_launches == 2
    assert terminal.session_directory != previous
    command = terminal.commands[0][1]
    assert command[command.index("--num-players") + 1] == "4"

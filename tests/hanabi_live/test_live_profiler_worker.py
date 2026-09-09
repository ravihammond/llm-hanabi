"""Verify the commands and environment handed to the terminal process boundary."""

from pathlib import Path

from hanabi_live.live_hsm_profiler import LiveHsmProfiler


class TerminalCommands:
    """Record external shell launches for each replacement attempt."""

    def __init__(self, directory: Path) -> None:
        """Set the socket root and initialize recorded terminal launches."""
        self.directory = directory
        self.generation = 0
        self.commands = []

    @property
    def session_directory(self) -> Path:
        """Return this attempt's independent directory."""
        return self.directory / str(self.generation)

    def reset_sessions(self) -> None:
        """Replace the attempt's terminal sessions."""
        self.generation += 1
        self.commands.clear()

    def start_session(self, session, command, *, environment=None) -> None:
        """Record the command and child environment crossing the PTY seam."""
        self.commands.append((session, command, environment))


def test_each_attempt_launches_one_worker_and_connects_complete_turn_commands(
    tmp_path: Path,
) -> None:
    """Retain reproducible commands while sharing only their worker connection."""
    terminal = TerminalCommands(tmp_path)
    profiler = LiveHsmProfiler(terminal)
    profiler.start_game({"game": {"game_seed": 0}, "roster_players": [{}] * 5})
    status = {"actions": [{"turn_index": 0, "type": 3, "target": 1, "value": 1}]}
    profiler.observe_status(status)
    profiler.observe_status(status)
    assert [launch[0] for launch in terminal.commands] == ["worker", 0, 1]
    worker, turn_zero, turn_one = terminal.commands
    socket_path = str(terminal.session_directory / "hsm.sock")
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
    assert turn_zero[2] == turn_one[2] == {"HSM_PROFILER_SOCKET": socket_path}
    profiler.restart_game(game_seed=0)
    assert [launch[0] for launch in terminal.commands] == ["worker", 0]
    assert terminal.commands[-1][2] != turn_zero[2]

"""Child entry point for a browser-terminal login shell."""

from __future__ import annotations

import fcntl
import os
import shlex
import sys
import termios
from pathlib import Path
from typing import NoReturn


def shell_environment(
    shell: str,
    overrides: dict[str, str] | None,
    initial_command: tuple[str, ...],
) -> dict[str, str]:
    """Build an inherited environment with launch-owned command transport.

    Args:
        shell: Configured interactive shell executable.
        overrides: Environment additions for this terminal.
        initial_command: Command to execute at the first prompt, if any.

    Returns:
        Child environment with reserved startup variables replaced.
    """
    environment = os.environ.copy()
    environment.update(TERM="xterm-256color", COLORTERM="truecolor")
    environment.update(overrides or {})
    environment.pop("HANABI_LIVE_INITIAL_COMMAND", None)
    environment.pop("HANABI_LIVE_ORIGINAL_ZDOTDIR", None)
    if initial_command and Path(shell).name == "zsh":
        environment["HANABI_LIVE_INITIAL_COMMAND"] = shlex.join(initial_command)
    return environment


def _prepare_initial_command() -> None:
    """Route a commanded zsh through the packaged startup hook."""
    if "HANABI_LIVE_INITIAL_COMMAND" not in os.environ:
        return
    original_directory = os.environ.pop("ZDOTDIR", None)
    if original_directory is not None:
        os.environ["HANABI_LIVE_ORIGINAL_ZDOTDIR"] = original_directory
    os.environ["ZDOTDIR"] = str(Path(__file__).with_name("shell_startup"))


def main() -> NoReturn:
    """Enter the repository and replace this process with the login shell."""

    repository_root, shell = sys.argv[1:]
    os.chdir(repository_root)
    os.environ["HANABI_LIVE_TERMINAL"] = "1"
    _prepare_initial_command()
    # macOS requires explicit terminal acquisition after the spawn file actions.
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)
    login_name = f"-{Path(shell).name}"
    os.execvpe(shell, [login_name], os.environ)


if __name__ == "__main__":
    main()

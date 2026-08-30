"""Installed entry point for local Hanabi.live sessions."""

from __future__ import annotations

import sys
import webbrowser
from collections.abc import Sequence
from pathlib import Path

from hanabi_live import cli
from hanabi_live.browser_terminal import BrowserTerminal


def main(argv: Sequence[str] | None = None) -> int:
    """Run the existing Hanabi.live CLI."""

    arguments = list(sys.argv[1:] if argv is None else argv)
    terminal_enabled = "--terminal" in arguments
    if terminal_enabled and "--no-browser" in arguments:
        print(
            "error: --terminal cannot be used with --no-browser",
            file=sys.stderr,
        )
        return 2
    if terminal_enabled:
        terminal_flag = "--terminal"
        while terminal_flag in arguments:
            arguments.remove(terminal_flag)
        first = arguments[0] if arguments else None
        if first is not None and not first.startswith("-") and first != "play":
            print(
                "error: --terminal is only available for play",
                file=sys.stderr,
            )
            return 2
        if not arguments:
            arguments = ["play"]
    terminal_help = "--help" in arguments or "-h" in arguments
    if terminal_enabled and not terminal_help:
        with BrowserTerminal(repository_root=_repository_root()) as terminal:
            original_open = webbrowser.open
            terminal_opened = False

            def open_local_terminal(url: str, *args, **kwargs):
                nonlocal terminal_opened
                if not terminal_opened:
                    try:
                        url = terminal.launch_url(url)
                    except ValueError:
                        pass
                    else:
                        terminal_opened = True
                return original_open(url, *args, **kwargs)

            webbrowser.open = open_local_terminal
            try:
                return _run_cli(arguments)
            finally:
                webbrowser.open = original_open
    return _run_cli(arguments)


def _run_cli(arguments: Sequence[str]) -> int:
    """Delegate to the legacy CLI and append play-only terminal help."""

    try:
        return cli.main(arguments)
    except SystemExit:
        if "--help" in arguments or "-h" in arguments:
            first = arguments[0] if arguments else None
            if first in {"play", "--help", "-h"}:
                print("  --terminal            open a local browser terminal")
        raise


def _repository_root() -> Path:
    """Return the source repository that owns the installed command."""

    return Path(__file__).resolve().parents[2]

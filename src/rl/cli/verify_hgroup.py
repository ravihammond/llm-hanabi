"""Run approved H-Group games in player-count and seed order."""

import argparse
import re
from pathlib import Path

from rl.hgroup_verifier import command


def _game_order(path: Path) -> tuple[int, int, str]:
    """Sort seed-players-actions filenames numerically, with other names last."""
    match = re.match(r"([0-9]+)-([2-5])(?:-|$)", path.stem)
    if match is None:
        return 6, 0, path.name
    seed, players = match.groups()
    return int(players), int(seed), path.name


class _GamePath(type(Path())):
    """Use the platform's concrete Path so globbed children inherit the game order."""

    def __lt__(self, other):
        if not isinstance(other, _GamePath):
            return super().__lt__(other)
        return _game_order(self) < _game_order(other)


def main(argv: list[str] | None = None) -> int:
    """Run the protected suite once, using its normal reporting and runtime cache."""
    parser = argparse.ArgumentParser(description=command.__doc__)
    parser.add_argument(
        "--ignore-fields",
        nargs="+",
        action="extend",
        default=[],
        metavar="FIELD",
        help="Ignore exact, case-sensitive JSON keys at every nesting level; repeatable.",
    )
    args = parser.parse_args(argv)
    return command.run_suite(
        _GamePath(command.GAMES_DIRECTORY), ignored_fields=frozenset(args.ignore_fields)
    )

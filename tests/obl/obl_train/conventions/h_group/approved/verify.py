"""Replay approved H-Group prefixes without changing their expectations."""

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
import traceback
from typing import Any, TextIO

if __package__:
    from .comparison import (
        MISSING,
        Mismatch,
        compare_value,
        format_value,
        is_scalar_list,
    )
else:
    from comparison import (
        MISSING,
        Mismatch,
        compare_value,
        format_value,
        is_scalar_list,
    )

GAMES_DIRECTORY = Path(__file__).resolve().parent / "games"


@dataclass
class Diagnostic:
    """Keep a field difference beside its decision-boundary context."""

    mismatch: Mismatch
    boundary: int | None = None
    observer: int | None = None
    context: dict | None = None


@dataclass
class GameResult:
    """Retain earlier differences even when a later replay operation fails."""

    name: str
    differences: list[Diagnostic] = field(default_factory=list)
    error: str | None = None
    error_detail: str | None = None


def _invalid_constant(value: str) -> None:
    """Reject non-JSON numeric constants in an approved document.

    Args:
        value: Non-finite constant encountered by the JSON decoder.

    Raises:
        ValueError: Approved expectations must be ordinary JSON values.
    """
    # Never coerce malformed numeric expectations into a usable comparison value.
    raise ValueError(f"invalid JSON constant: {value}")


def _read_game(path: Path) -> dict:
    """Read literal expectations and validate only the inputs needed for replay.

    Args:
        path: Approved file opened strictly for reading.

    Returns:
        The original decoded document with no projection or defaults applied.

    Raises:
        ValueError: JSON or the required replay coordinates are malformed.
        OSError: The approved file cannot be read.
    """
    # Interpret no convention data here; every expectation keeps its original type.
    with path.open(encoding="utf-8") as source:
        game = json.load(source, parse_constant=_invalid_constant)
    if type(game) is not dict:
        raise ValueError("game must be a JSON object")
    players, seed, actions = (
        game.get(key) for key in ("num_players", "game_seed", "actions")
    )
    if type(players) is not int or players not in (2, 3, 4, 5):
        raise ValueError("num_players must be an integer from 2 through 5")
    if type(seed) is not int or seed < 0:
        raise ValueError("game_seed must be a non-negative integer")
    if type(actions) is not list or any(
        type(action) is not int for action in actions
    ):
        raise ValueError(
            "actions must be an ordered list of integer action IDs"
        )
    if type(game.get("boundaries")) is not list:
        raise ValueError(
            "boundaries must be a list of approved decision records"
        )
    return game


def _new_runtime(num_players: int, game_seed: int) -> Any:
    """Create one measurement-free runtime for a previously unseen topology.

    Args:
        num_players: Player count selecting fixed compiled shapes.
        game_seed: Seed generating the first actual game for this topology.

    Returns:
        The shared single-game runtime with no approved values supplied to it.
    """
    from llm_hanabi.hsm_profiler.configuration import parse_args
    from obl.obl_train.conventions.h_group.profiler.runtime import (
        BoundaryRuntime,
    )

    # Load the semantic engine only after discovering a valid approved game.
    config = parse_args(
        [
            "--inspect-boundary",
            "--num-players",
            str(num_players),
            "--seed",
            str(game_seed),
        ]
    )
    return BoundaryRuntime(config, measure=False)


def _record_differences(
    result: GameResult,
    expected: Any,
    actual: Any,
    path: str,
    boundary: int | None = None,
    context: dict | None = None,
) -> None:
    """Attach replay coordinates to every exact structured difference.

    Args:
        result: This game's accumulated outcome.
        expected: Literal approved value, including an explicit missing marker.
        actual: Freshly generated value.
        path: Semantic field path within the approved document.
        boundary: Completed action count when comparing a decision record.
        context: Actual boundary record for observer and verbose diagnostics.
    """
    # Store complete values; only the terminal renderer may shorten their display.
    observer = context.get("observer_seat") if context is not None else None
    result.differences.extend(
        Diagnostic(mismatch, boundary, observer, context)
        for mismatch in compare_value(expected, actual, path)
    )


def _selected_expectation(boundary: Any, action_id: int) -> Any:
    """Read the recorded verdict for an action from its approved pre-action state.

    Args:
        boundary: Literal preceding decision record, or a missing marker.
        action_id: The Canonical Action ID actually advanced.

    Returns:
        Literal Follow/Violation fields, or an explicit missing expectation.
    """
    # Locate by canonical ID while preserving malformed or missing flags literally.
    if type(boundary) is not dict or type(boundary.get("actions")) is not list:
        return MISSING
    for action in boundary["actions"]:
        if type(action) is dict and type(action.get("action_id")) is int:
            if action["action_id"] == action_id:
                return {
                    name: action.get(name, MISSING)
                    for name in ("follows", "violations")
                }
    return MISSING


def _replay_game(game: dict, runtime: Any, result: GameResult) -> None:
    """Compare each boundary as it arrives from the shared seeded replay.

    Args:
        game: Unmodified approved document.
        runtime: Freshly reset shared runtime for this game's topology.
        result: Accumulated diagnostics that must survive later replay errors.
    """
    from obl.obl_train.conventions.h_group.profiler.capture import (
        game_identity,
        replay_boundaries,
    )

    # Stored layouts are comparison targets only; the runtime generated its own.
    actual_header = {
        **game_identity(runtime),
        "actions": list(game["actions"]),
    }
    expected_header = {
        key: value for key, value in game.items() if key != "boundaries"
    }
    _record_differences(result, expected_header, actual_header, "")
    approved = game["boundaries"]
    previous = None
    for index, (actual, selected) in enumerate(
        replay_boundaries(runtime, game["actions"])
    ):
        expected = approved[index] if index < len(approved) else MISSING
        _record_differences(
            result, expected, actual, f"boundaries[{index}]", index, actual
        )
        if index:
            action_id = game["actions"][index - 1]
            preceding = (
                approved[index - 1] if index - 1 < len(approved) else MISSING
            )
            _record_differences(
                result,
                _selected_expectation(preceding, action_id),
                selected,
                f"boundaries[{index - 1}].actions[action_id={action_id}].selected",
                index - 1,
                previous,
            )
        previous = actual

    # Expected records beyond the action-derived prefix are extra expectations.
    for index in range(len(game["actions"]) + 1, len(approved)):
        _record_differences(
            result, approved[index], MISSING, f"boundaries[{index}]", index
        )


def _verify_game(
    path: Path, runtimes: dict[int, Any], verbose: bool
) -> GameResult:
    """Verify one game without allowing its failure to stop the remaining corpus.

    Args:
        path: Approved game file.
        runtimes: One reusable runtime per player count for the entire suite.
        verbose: Whether to retain a traceback for an operational failure.

    Returns:
        All completed comparisons and any later operational failure.
    """
    result = GameResult(path.name)
    runtime = None
    try:
        # Only seed and topology configure actual generation; reset every new case.
        game = _read_game(path)
        players, seed = game["num_players"], game["game_seed"]
        if players in runtimes:
            runtime = runtimes[players]
            runtime.reset(seed)
        else:
            runtime = runtimes[players] = _new_runtime(players, seed)
        _replay_game(game, runtime, result)
    except Exception as error:
        # Preserve earlier field differences when a later transition cannot run.
        location = (
            f" at boundary {len(runtime.played_actions)}"
            if runtime is not None
            else ""
        )
        result.error = f"{type(error).__name__}{location}: {error}"
        result.error_detail = traceback.format_exc() if verbose else None
    return result


def _color(text: str, code: str, stream: TextIO) -> str:
    """Color terminal statuses while leaving redirected output plain.

    Args:
        text: Human-readable status or summary.
        code: ANSI foreground color for the status.
        stream: Destination whose terminal capability controls color.

    Returns:
        The status with optional terminal color codes.
    """
    # Logs and redirected files retain the same readable words without escapes.
    return f"\033[{code}m{text}\033[0m" if stream.isatty() else text


def _display_value(value: Any, verbose: bool) -> str:
    """Render values concisely while making full detail available on request.

    Args:
        value: Literal expected or actual semantic value.
        verbose: Whether to retain the complete value in the terminal output.

    Returns:
        JSON notation, shortened only in the normal display.
    """
    # Keep comparisons exact even when a long identity or record display is clipped.
    text = format_value(value)
    return (
        text
        if verbose or is_scalar_list(value) or len(text) <= 180
        else text[:177] + "..."
    )


def _mismatch_count(count: int) -> str:
    """Describe the number of semantic differences consistently.

    Args:
        count: Number of exact field mismatches.

    Returns:
        A readable singular or plural mismatch count.
    """
    # Game lines and the suite summary use the same count wording.
    return f"{count} mismatch{'es' if count != 1 else ''}"


def _print_difference(
    diagnostic: Diagnostic, verbose: bool, stream: TextIO
) -> None:
    """Show the affected decision and both sides of one semantic difference.

    Args:
        diagnostic: Complete structured difference with boundary context.
        verbose: Whether to show full values.
        stream: Terminal or redirected report destination.
    """
    # The game header supplies identity; each field names its precise perspective.
    path = diagnostic.mismatch.path
    context = []
    if diagnostic.boundary is not None:
        context.append(f"boundary {diagnostic.boundary}")
        path = path.removeprefix(f"boundaries[{diagnostic.boundary}].")
    if diagnostic.observer is not None:
        context.append(f"observer seat {diagnostic.observer}")
    print("  " + " · ".join([*context, path]), file=stream)
    print(
        f"    expected {_display_value(diagnostic.mismatch.expected, verbose)}",
        file=stream,
    )
    print(
        f"    actual   {_display_value(diagnostic.mismatch.actual, verbose)}",
        file=stream,
    )


def _print_game(result: GameResult, verbose: bool, stream: TextIO) -> bool:
    """Report one completed game and whether it failed verification.

    Args:
        result: Differences and operational error for this game.
        verbose: Whether to include complete boundary context and tracebacks.
        stream: Destination for the professional, concise result display.

    Returns:
        True if the game has any difference or operational error.
    """
    # Keep all differences visible; operational failures remain distinct from counts.
    failed = bool(result.differences or result.error)
    status = _color(
        "FAIL" if failed else "PASS", "31" if failed else "32", stream
    )
    count = len(result.differences)
    suffix = f" — {_mismatch_count(count)}" if failed else ""
    print(f"{status}  {result.name}{suffix}", file=stream)
    contexts = {}
    for diagnostic in result.differences:
        _print_difference(diagnostic, verbose, stream)
        if verbose and diagnostic.context is not None:
            contexts[diagnostic.boundary] = diagnostic.context
    for boundary, context in contexts.items():
        print(
            f"  actual boundary {boundary}: {format_value(context)}",
            file=stream,
        )
    if result.error:
        print("  " + _color(result.error, "33", stream), file=stream)
        if verbose:
            print(result.error_detail, file=stream)
    return failed


def run_suite(
    directory: Path,
    *,
    verbose: bool = False,
    stream: TextIO | None = None,
) -> int:
    """Verify each approved game while retaining compiled runtime operations.

    Args:
        directory: Directory containing the approved game JSON files.
        verbose: Whether to include surrounding values and replay error details.
        stream: Terminal or redirected destination for concise diagnostics.

    Returns:
        Zero when all discovered games pass, including an empty corpus.
    """
    # Discover reviewed coverage before importing or compiling the semantic engine.
    stream = sys.stdout if stream is None else stream
    games = sorted(directory.glob("*.json"))
    if not games:
        print("0 approved games — no reviewed coverage yet", file=stream)
        return 0
    runtimes = {}
    failed = mismatches = 0
    for path in games:
        result = _verify_game(path, runtimes, verbose)
        failed += _print_game(result, verbose, stream)
        mismatches += len(result.differences)
    summary = f"{len(games) - failed} passed · {failed} failed · {_mismatch_count(mismatches)}"
    print(_color(summary, "31" if failed else "32", stream), file=stream)
    return int(bool(failed))


def main(argv: list[str] | None = None) -> int:
    """Run read-only approved verification through its standalone command.

    Args:
        argv: Optional command arguments; defaults to the current process.

    Returns:
        The complete suite's success or failure exit status.
    """
    # Verification deliberately has no output-file, update, or approval option.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    return run_suite(GAMES_DIRECTORY, verbose=args.verbose)


if __name__ == "__main__":
    raise SystemExit(main())

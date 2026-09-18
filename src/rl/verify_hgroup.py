"""Replay approved H-Group prefixes without changing their expectations."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import dataclass, field
import io
import json
from pathlib import Path
import sys
import traceback
from typing import Any, TextIO
from rl import hgroup_report
from rl.hgroup_source import JsonSource
from rl.hgroup_verbose import print_verbose

from rl.hgroup_comparison import (
    MISSING,
    Mismatch,
    compare_value,
)

GAMES_DIRECTORY = (
    Path(__file__).resolve().parents[2]
    / "tests/obl/obl_train/conventions/h_group/approved/games"
)


@dataclass
class Diagnostic:
    """Keep a field difference beside its decision-boundary context."""

    mismatch: Mismatch
    boundary: int | None = None
    observer: int | None = None
    context: dict | None = None
    selected_action: int | None = None
    selected_result: object = None


@dataclass
class GameResult:
    """Retain earlier differences even when a later replay operation fails."""

    name: str
    differences: list[Diagnostic] = field(default_factory=list)
    error: str | None = None
    error_detail: str | None = None
    game: dict = field(default_factory=dict)
    source: JsonSource | None = None
    actual_header: dict = field(default_factory=dict)
    current_boundaries: dict = field(default_factory=dict)
    completed: int | None = None
    attempted_action: int | None = None
    attempted_boundary: int | None = None


def _invalid_constant(value: str) -> None:
    """Reject non-JSON numeric constants in an approved document.

    Args:
        value: Non-finite constant encountered by the JSON decoder.

    Raises:
        ValueError: Approved expectations must be ordinary JSON values.
    """
    # Never coerce malformed numeric expectations into a usable comparison value.
    raise ValueError(f"invalid JSON constant: {value}")


def _read_game(path: Path) -> tuple[dict, str]:
    """Read literal expectations and validate only the inputs needed for replay.

    Args:
        path: Approved file opened strictly for reading.

    Returns:
        The original decoded document and its unchanged source text.

    Raises:
        ValueError: JSON or the required replay coordinates are malformed.
        OSError: The approved file cannot be read.
    """
    # Interpret no convention data here; every expectation keeps its original type.
    with path.open(encoding="utf-8") as source:
        text = source.read()
    game = json.loads(text, parse_constant=_invalid_constant)
    if type(game) is not dict:
        raise ValueError("game must be a JSON object")
    players, seed, actions = (
        game.get(key) for key in ("num_players", "game_seed", "actions")
    )
    if type(players) is not int or players not in (2, 3, 4, 5):
        raise ValueError("num_players must be an integer from 2 through 5")
    if type(seed) is not int or seed < 0:
        raise ValueError("game_seed must be a non-negative integer")
    if type(actions) is not list or any(type(action) is not int for action in actions):
        raise ValueError("actions must be an ordered list of integer action IDs")
    if type(game.get("boundaries")) is not list:
        raise ValueError("boundaries must be a list of approved decision records")
    return game, text


def _new_runtime(num_players: int, game_seed: int) -> Any:
    """Create one measurement-free runtime for a previously unseen topology.

    Args:
        num_players: Player count selecting fixed compiled shapes.
        game_seed: Seed generating the first actual game for this topology.

    Returns:
        The shared single-game runtime with no approved values supplied to it.
    """
    # Dependency discovery banners are not verification diagnostics. Exceptions
    # and stderr warnings remain available through the normal error reporting.
    with redirect_stdout(io.StringIO()):
        from rl.hsm_profiler.configuration import parse_args
        from rl.conventions.h_group.profiler.runtime import BoundaryRuntime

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
    selected_action: int | None = None,
) -> None:
    """Attach replay coordinates to every exact structured difference.

    Args:
        result: This game's accumulated outcome.
        expected: Literal approved value, including an explicit missing marker.
        actual: Freshly generated value.
        path: Semantic field path within the approved document.
        boundary: Completed action count when comparing a decision record.
        context: Actual boundary record for observer and verbose diagnostics.
        selected_action: Canonical action ID when comparing a selected-step result.
    """
    # Store complete values; terminal formatting cannot change their interpretation.
    observer = context.get("observer_seat") if context is not None else None
    if context is None and isinstance(expected, dict):
        observer = expected.get("observer_seat")
    result.differences.extend(
        Diagnostic(
            mismatch,
            boundary,
            observer,
            context,
            selected_action,
            actual if selected_action is not None else None,
        )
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


def _selected_path(boundary: Any, number: int, action_id: int) -> str:
    """Locate selected expectations by canonical ID, retaining the true array index.

    Args:
        boundary: Approved boundary record containing its action catalogue.
        number: Zero-based decision boundary index.
        action_id: Canonical action identifier.

    Returns:
        Literal selected-action path, or the catalogue parent when the record is absent.
    """
    parent = f"boundaries[{number}].actions"
    if isinstance(boundary, dict) and isinstance(boundary.get("actions"), list):
        for index, action in enumerate(boundary["actions"]):
            if isinstance(action, dict) and type(action.get("action_id")) is int:
                if action["action_id"] == action_id:
                    return f"{parent}[{index}]"
    # No approved record exists: the source link must explicitly identify its parent.
    return parent


def _replay_game(game: dict, runtime: Any, result: GameResult) -> None:
    """Compare each boundary as it arrives from the shared seeded replay.

    Args:
        game: Unmodified approved document.
        runtime: Freshly reset shared runtime for this game's topology.
        result: Accumulated diagnostics that must survive later replay errors.
    """
    from rl.conventions.h_group.profiler.capture import (
        game_identity,
        replay_boundaries,
    )

    result.completed = 0

    # Stored layouts are comparison targets only; the runtime generated its own.
    actual_header = {
        **game_identity(runtime),
        "actions": list(game["actions"]),
    }
    result.actual_header = actual_header
    expected_header = {key: value for key, value in game.items() if key != "boundaries"}
    _record_differences(result, expected_header, actual_header, "")
    approved = game["boundaries"]
    previous = None
    for index, (actual, selected) in enumerate(
        replay_boundaries(runtime, game["actions"])
    ):
        result.current_boundaries[index] = actual
        result.completed = index
        expected = approved[index] if index < len(approved) else MISSING
        _record_differences(
            result, expected, actual, f"boundaries[{index}]", index, actual
        )
        if index:
            action_id = game["actions"][index - 1]
            preceding = approved[index - 1] if index - 1 < len(approved) else MISSING
            _record_differences(
                result,
                _selected_expectation(preceding, action_id),
                selected,
                _selected_path(preceding, index - 1, action_id),
                index - 1,
                previous,
                action_id,
            )
        previous = actual
        result.attempted_action = (
            game["actions"][index] if index < len(game["actions"]) else None
        )
        result.attempted_boundary = index

    # Expected records beyond the action-derived prefix are extra expectations.
    for index in range(len(game["actions"]) + 1, len(approved)):
        _record_differences(
            result, approved[index], MISSING, f"boundaries[{index}]", index
        )


def _verify_game(path: Path, runtimes: dict[int, Any], verbose: bool) -> GameResult:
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
        game, source = _read_game(path)
        result.game = game
        result.source = JsonSource(path, source) if verbose else None
        players, seed = game["num_players"], game["game_seed"]
        if players in runtimes:
            runtime = runtimes[players]
            runtime.reset(seed)
        else:
            runtime = runtimes[players] = _new_runtime(players, seed)
        _replay_game(game, runtime, result)
    except Exception as error:
        # Preserve earlier field differences when a later transition cannot run.
        if runtime is not None and result.completed is not None:
            result.completed = len(runtime.played_actions)
        location = (
            f" at boundary {result.completed}" if result.completed is not None else ""
        )
        result.error = f"{type(error).__name__}{location}: {error}"
        result.error_detail = traceback.format_exc() if verbose else None
    return result


def _print_error(result: GameResult, verbose: bool, stream: TextIO) -> None:
    """Explain incomplete replay separately from convention classifications.

    Args:
        result: Verification result containing recorded and current replay evidence.
        verbose: Whether detailed replay errors are requested.
        stream: Destination receiving the formatted report.
    """

    # Report incomplete replay separately so earlier value differences remain visible.
    title = (
        "Replay incomplete"
        if result.completed is not None
        else "Verification incomplete"
    )
    print(_color(f"ERROR  {title}", "31", stream), file=stream)
    if result.attempted_action is not None:
        players = result.game["num_players"]
        seat = result.attempted_boundary % players
        name = hgroup_report.player_names(players)[seat]
        action = hgroup_report.action_label(result.attempted_action, seat, players)
        label = (
            "Attempted"
            if result.completed == result.attempted_boundary
            else "Last advanced action"
        )
        print(f"{label}: {name} — {action}", file=stream)
    boundary = result.completed if result.completed is not None else "unavailable"
    print(f"Last completed boundary: {boundary}\n{result.error}", file=stream)
    if verbose:
        print(result.error_detail, file=stream)
        if result.completed is not None and not any(
            item.boundary == result.completed for item in result.differences
        ):
            from rl.hgroup_verbose import history, reproduction

            history(result, result.completed, stream)
            reproduction(result, result.completed, stream)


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
    return hgroup_report.color(text, code, stream)


def _difference_count(count: int) -> str:
    """Describe the number of semantic differences consistently.

    Args:
        count: Number of exact field mismatches.

    Returns:
        A readable singular or plural mismatch count.
    """
    # Game lines and the suite summary use the same count wording.
    return f"{count} difference{'s' if count != 1 else ''}"


def _print_game(result: GameResult, verbose: bool, stream: TextIO) -> bool:
    """Report one completed game and whether it failed verification.

    Args:
        result: Differences and operational error for this game.
        verbose: Whether to include source assertions, profiler context, and tracebacks.
        stream: Destination for the professional, concise result display.

    Returns:
        True if the game has any difference or operational error.
    """
    # Keep all differences visible; operational failures remain distinct from counts.
    failed = bool(result.differences or result.error)
    status = _color("FAIL" if failed else "PASS", "31" if failed else "32", stream)
    count = len(result.differences)
    suffix = f" — {_difference_count(count)}" if failed else ""
    print(f"{status}  {result.name}{suffix}", file=stream)
    if not verbose:
        hgroup_report.print_compact(result, stream)
    if verbose:
        print_verbose(result, stream)
    if result.error:
        _print_error(result, verbose, stream)
    return failed


def _print_summary(total, failed, differences, categories, errors, verbose, stream):
    """Show exact suite totals in the requested compact or assertion-runner layout.

    Args:
        total: Total number of approved games examined.
        failed: Number of games that failed verification.
        differences: Total number of exact value differences.
        categories: Counts indexed by exact difference category.
        errors: Number of replay errors.
        verbose: Whether detailed replay errors are requested.
        stream: Destination receiving the formatted report.
    """

    # Preserve the suite totals while selecting the requested report layout.
    status = _color("FAIL" if failed else "PASS", "31" if failed else "32", stream)
    counts = " · ".join(
        f"{categories[name]} {name.lower()}"
        for name in ("ADDED", "REMOVED", "CHANGED", "TYPE")
    )
    print(hgroup_report.SEPARATOR, file=stream)
    if verbose:
        outcome = "Verification failed" if failed else "Verification passed"
        print(f"{status}  {outcome}\n", file=stream)
        print(
            f"Games          {total} total · {total - failed} passed · {failed} failed",
            file=stream,
        )
        print(f"Differences    {differences} total · {counts}", file=stream)
        print(
            f"Replay errors  {errors}\nExit code      {int(bool(failed))}", file=stream
        )
    else:
        print(
            f"{status}  {total - failed} passed · {failed} failed · {_difference_count(differences)} · {errors} replay errors",
            file=stream,
        )
        print(f"      {counts}", file=stream)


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
    print("H-Group verification\n" + hgroup_report.SEPARATOR, file=stream)
    failed = mismatches = 0
    categories = Counter()
    errors = 0
    for path in games:
        result = _verify_game(path, runtimes, verbose)
        failed += _print_game(result, verbose, stream)
        mismatches += len(result.differences)
        categories.update(item.mismatch.category for item in result.differences)
        errors += bool(result.error)
    _print_summary(len(games), failed, mismatches, categories, errors, verbose, stream)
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

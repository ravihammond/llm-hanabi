"""Shared host output for standalone and session profiler commands."""

import json
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from rl.hgroup_verifier import APPROVED_DIRECTORY

from .configuration import ProfilerConfig
from .terminal import present


@dataclass(frozen=True)
class CaptureTarget:
    """Describe where a completed capture will be saved.

    Attributes:
        path: Destination for the complete generated document.
        replace_existing: Whether replacement of this file was selected.
        shorter_path: Shorter approved file to retire after saving.
    """

    path: Path
    replace_existing: bool = False
    shorter_path: Path | None = None


def validate_capture_destination(destination: str | Path) -> Path:
    """Resolve an explicit capture path outside approved storage.

    Args:
        destination: Caller-selected path for a capture document.

    Returns:
        Resolved path outside approved storage, whether new or existing.

    Raises:
        ValueError: The path is inside the protected approval directory.
        IsADirectoryError: The destination is a directory rather than a file.
    """
    # Resolve links before checking where the output will actually be written.
    path = Path(destination).expanduser().resolve()
    if path.is_relative_to(APPROVED_DIRECTORY.resolve()):
        raise ValueError("Capture cannot write into approved storage")
    if path.is_dir():
        raise IsADirectoryError(f"Capture output is a directory: {path}")
    return path


def approved_game_paths() -> list[Path]:
    """List saved approved games in a stable order.

    Returns:
        Sorted JSON paths in the approved games directory.
    """
    # Use the same discovery order for individual and batch capture.
    return sorted((APPROVED_DIRECTORY / "games").glob("*.json"))


def read_capture_config(path: Path, base: ProfilerConfig) -> ProfilerConfig:
    """Read only the saved inputs needed to regenerate a complete game.

    Args:
        path: Saved game document containing the replay inputs.
        base: Invocation settings whose game coordinates will be replaced.

    Returns:
        Configuration using the resolved seed and complete saved action history.

    Raises:
        ValueError: The document or its required replay inputs are invalid.
        OSError: The saved document cannot be read.
    """
    # Old reports and layouts are evidence, not inputs to fresh computation.
    saved = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(saved, dict):
        raise ValueError(f"Invalid saved game document: {path}")
    seed = saved.get("game_seed")
    players = saved.get("num_players")
    actions = saved.get("actions")
    if type(seed) is not int or seed < 0:
        raise ValueError(f"Invalid game_seed in {path}")
    if type(players) is not int or players not in (2, 3, 4, 5):
        raise ValueError(f"Invalid num_players in {path}")
    if not isinstance(actions, list) or any(
        type(action) is not int or action < 0 for action in actions
    ):
        raise ValueError(f"Invalid actions in {path}")

    # The stored seed already includes the original game index.
    return replace(
        base,
        seed=seed,
        game_index=0,
        num_players=players,
        preset_actions=tuple(actions),
        turn=len(actions),
        json_output=None,
        capture_all=False,
        regenerate=False,
    )


def resolve_regeneration_path(config: ProfilerConfig) -> Path:
    """Find the unique approved game matching the requested seed and topology.

    Args:
        config: Requested seed, game index, and player count.

    Returns:
        The matching game's existing path, independent of its filename.

    Raises:
        ValueError: No unique match exists or a saved game's inputs are invalid.
        OSError: A saved document cannot be read.
    """
    # Stored seeds already include the game index; filenames are not metadata.
    seed = config.seed + config.game_index
    matches = []
    for path in approved_game_paths():
        saved = read_capture_config(path, config)
        if (saved.seed, saved.num_players) == (seed, config.num_players):
            matches.append(path)
    identity = f"seed {seed} and {config.num_players} players"
    if not matches:
        raise ValueError(f"No approved game matches {identity}")
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous approved games matching {identity}: "
            + ", ".join(str(path) for path in matches)
        )
    return matches[0]


def resolve_capture_target(config: ProfilerConfig) -> CaptureTarget:
    """Select a capture destination before computing its new document.

    Args:
        config: Validated capture coordinates and optional custom destination.

    Returns:
        Destination and whether an existing document requires replacement.

    Raises:
        ValueError: The destination is protected, covered, or saved input is invalid.
        OSError: A game cannot be read or the destination is already occupied.
    """
    # Custom exports keep their chosen names but cannot enter approved storage.
    if config.json_output is not None:
        path = validate_capture_destination(config.json_output)
        return CaptureTarget(path, replace_existing=path.exists())

    # Scan every candidate so a longer game wins over an earlier exact match.
    seed = config.seed + config.game_index
    actions = config.preset_actions
    exact = None
    shorter = None
    shorter_length = -1
    for path in approved_game_paths():
        saved = read_capture_config(path, config)
        if (saved.seed, saved.num_players) != (seed, config.num_players):
            continue
        history = saved.preset_actions
        if len(history) > len(actions) and history[: len(actions)] == actions:
            raise ValueError(
                f"Cannot capture: {path} already contains the requested actions"
            )
        if history == actions:
            exact = path
        elif actions[: len(history)] == history and len(history) > shorter_length:
            shorter = path
            shorter_length = len(history)

    # An exact saved history keeps its existing filename after confirmation.
    if exact is not None:
        return CaptureTarget(exact, replace_existing=True)

    # A new history receives its canonical seed, player count, and action name.
    parts = [seed, config.num_players, *config.preset_actions]
    path = (
        APPROVED_DIRECTORY / "games" / ("-".join(str(part) for part in parts) + ".json")
    )
    if path.exists():
        raise FileExistsError(f"Capture output already exists: {path}")
    return CaptureTarget(path, shorter_path=shorter)


def _write_new_document(path: Path, serialized: str) -> None:
    """Create one complete JSON document without overwriting an existing file.

    Args:
        path: Destination selected before capture and after prefix validation.
        serialized: Complete JSON prepared before creating the destination.

    Raises:
        OSError: The destination exists or cannot be written.
    """
    # Create the containing directory, then reserve the filename exclusively.
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("x", encoding="utf-8")
    try:
        with stream as opened:
            opened.write(serialized)
    except BaseException:
        # Only remove the file this call created if writing or closing it fails.
        path.unlink()
        raise


def _replace_document(path: Path, serialized: str) -> None:
    """Replace an existing document only after its successor is fully written.

    Args:
        path: Existing destination selected before calculation.
        serialized: Complete JSON prepared before touching the destination.

    Raises:
        OSError: Writing or replacing the document fails.
    """
    # Keep the temporary file on the same filesystem for atomic replacement.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            delete=False,
            prefix=f".{path.name}.",
            suffix=".tmp",
        ) as stream:
            temporary = Path(stream.name)
            stream.write(serialized)

        # Closing the file must succeed before the existing approval changes.
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_capture(document: dict[str, Any], target: CaptureTarget) -> int:
    """Save a complete capture and retire its shorter predecessor.

    Args:
        document: Complete freshly generated game document.
        target: Destination selected before generation.

    Returns:
        Zero after the document has been saved.

    Raises:
        TypeError: The document contains an unsupported JSON value.
        ValueError: The document contains a non-finite number.
        OSError: Saving or retiring the shorter file fails.
    """
    # Prepare every byte before changing an existing approval.
    serialized = json.dumps(document, indent=2, allow_nan=False) + "\n"
    if target.replace_existing:
        _replace_document(target.path, serialized)
    else:
        _write_new_document(target.path, serialized)

    # The earlier approval survives until its complete successor exists.
    if target.shorter_path is not None:
        target.shorter_path.unlink()
    print(f"Saved game to {target.path}")
    return 0


def publish(result: dict[str, Any], destination: str | None) -> int:
    """Write structured output and present the report in the calling terminal.

    Args:
        result: The structured document and its terminal presentation.
        destination: Optional output path for the report document.

    Returns:
        Zero after publishing the requested output.
    """
    # Save an optional report before presenting the same result to the caller.
    if destination is not None:
        Path(destination).expanduser().write_text(
            json.dumps(result["document"], indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    present(result["text"], success=True)
    return 0

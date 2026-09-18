"""Shared host output for standalone and session profiler commands."""

import json
from pathlib import Path
from typing import Any

from .terminal import present

APPROVED_DIRECTORY = (
    Path(__file__).resolve().parents[4]
    / "tests/obl/obl_train/conventions/h_group/approved"
)


def validate_capture_destination(destination: str | Path) -> Path:
    """Resolve an explicit capture path without touching approved expectations.

    Args:
        destination: Caller-selected path for a new capture document.

    Returns:
        Resolved path outside approved storage that does not already exist.

    Raises:
        ValueError: The path is inside the protected approval directory.
        FileExistsError: The path already contains a file or directory.
    """
    # Resolve links before checking where the output will actually be written.
    path = Path(destination).expanduser().resolve()
    if path.is_relative_to(APPROVED_DIRECTORY.resolve()):
        raise ValueError("Capture cannot write into approved storage")
    if path.exists():
        raise FileExistsError(f"Capture output already exists: {path}")
    return path


def _write_new_document(path: Path, serialized: str) -> None:
    """Create one complete JSON document without overwriting an existing file.

    Args:
        path: Destination selected after capture and prefix validation.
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


def _require_unchanged_prefix(
    existing: dict[str, Any], document: dict[str, Any], path: Path
) -> None:
    """Require an extension to preserve the complete previously approved prefix.

    Args:
        existing: Literal document read from the longest approved prefix.
        document: Freshly captured document for the requested trajectory.
        path: Existing file to identify if the comparison fails.

    Raises:
        ValueError: Any previously approved value, type, or field differs.
    """
    # Trim only the newly played actions and boundaries before comparing facts.
    count = len(existing["actions"])
    prefix = {
        **document,
        "actions": document["actions"][:count],
        "boundaries": document["boundaries"][: count + 1],
    }

    # Sorted JSON ignores object key order while distinguishing true, 1 and 1.0.
    if json.dumps(existing, sort_keys=True, allow_nan=False) != json.dumps(
        prefix, sort_keys=True, allow_nan=False
    ):
        raise ValueError(
            f"Approved prefix differs from capture: {path}; files unchanged"
        )


def _save_approved_capture(document: dict[str, Any], serialized: str) -> int:
    """Save a reviewed trajectory or extend its longest unchanged prefix.

    Args:
        document: Complete game generated from its seed and action history.
        serialized: Complete JSON prepared before touching approved storage.

    Returns:
        Zero after saving or finding an existing trajectory that covers it.

    Raises:
        ValueError: Existing approval cannot be read or preserved exactly.
        OSError: Storage cannot be read, written, or the shorter file removed.
    """
    # Find an existing covering trajectory or the longest prefix we can extend.
    directory = APPROVED_DIRECTORY / "games"
    actions = document["actions"]
    previous = None
    for path in sorted(directory.glob("*.json")):
        existing = json.loads(path.read_text(encoding="utf-8"))
        if (existing["game_seed"], existing["num_players"]) != (
            document["game_seed"],
            document["num_players"],
        ):
            continue
        history = existing["actions"]
        if history[: len(actions)] == actions:
            print(f"Already covered by {path} (reviewed boundary {len(actions)})")
            return 0
        if actions[: len(history)] == history and (
            previous is None or len(history) > len(previous[1]["actions"])
        ):
            previous = (path, existing)

    # Check old facts before reserving the new trajectory's canonical filename.
    if previous is not None:
        _require_unchanged_prefix(previous[1], document, previous[0])
    parts = [document["game_seed"], document["num_players"], *actions]
    destination = directory / ("-".join(str(part) for part in parts) + ".json")
    _write_new_document(destination, serialized)

    # Retire the shorter file only after its complete replacement is on disk.
    if previous is not None:
        previous[0].unlink()
    print(f"Saved game to {destination} (reviewed boundary {len(actions)})")
    return 0


def write_capture(
    document: dict[str, Any], destination: str | Path | None = None
) -> int:
    """Save a reviewed game by default, or export to an explicit new JSON path.

    Args:
        document: Canonical game data produced independently of file output.
        destination: Optional export path outside approved storage.

    Returns:
        Zero after saving, exporting, or finding an already covered prefix.

    Raises:
        ValueError: An export path is protected, JSON is invalid, or old facts differ.
        OSError: The destination exists or cannot be created.
    """
    # Serialize first so a failed calculation or encoding cannot change approvals.
    serialized = json.dumps(document, indent=2, allow_nan=False) + "\n"
    if destination is None:
        return _save_approved_capture(document, serialized)

    # An explicit export keeps its chosen path and never replaces an existing file.
    path = validate_capture_destination(destination)
    _write_new_document(path, serialized)
    print(f"Captured game to {path}")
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

"""Shared host output for standalone and session profiler commands."""

import json
from pathlib import Path
from typing import Any

from .terminal import present

APPROVED_DIRECTORY = (
    Path(__file__).resolve().parents[3]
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


def write_capture(document: dict[str, Any], destination: str | Path) -> int:
    """Write one completed capture to a new, explicitly requested JSON file.

    Args:
        document: Canonical game data produced independently of file output.
        destination: Caller-selected path outside approved storage.

    Returns:
        Zero after the complete document has been written successfully.

    Raises:
        ValueError: The destination is protected or the document is invalid JSON.
        OSError: The destination exists or cannot be created.
    """
    # Prepare the whole document before creating its destination, then reserve
    # that name exclusively so a repeated capture cannot overwrite anything.
    path = validate_capture_destination(destination)
    serialized = json.dumps(document, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(serialized)
    print(f"Captured game to {path}")
    return 0


def publish(result: dict[str, Any], destination: str | None) -> int:
    """Write structured output and present the report in the calling terminal."""
    if destination is not None:
        Path(destination).expanduser().write_text(
            json.dumps(result["document"], indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    present(result["text"], success=True)
    return 0

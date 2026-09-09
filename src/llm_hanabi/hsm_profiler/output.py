"""Shared host output for standalone and session profiler commands."""

import json
from pathlib import Path
from typing import Any

from .terminal import present


def publish(result: dict[str, Any], destination: str | None) -> int:
    """Write structured output and present the report in the calling terminal."""
    if destination is not None:
        Path(destination).expanduser().write_text(
            json.dumps(result["document"], indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    present(result["text"], success=True)
    return 0

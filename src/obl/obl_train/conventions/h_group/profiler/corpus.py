"""Versioned Willflame action-corpus loading."""

from __future__ import annotations

import json
from importlib.resources import files
from typing import Any


def corpus_name(num_players: int) -> str:
    """Return the versioned resource name for one topology."""

    return f"willflame_hgroup_level1_{num_players}p_v1.json"


def load_corpus(num_players: int) -> list[list[int]]:
    """Load one topology's committed profiler corpus."""

    resource = files(__package__).joinpath("data", corpus_name(num_players))
    return json.loads(resource.read_text(encoding="utf-8"))

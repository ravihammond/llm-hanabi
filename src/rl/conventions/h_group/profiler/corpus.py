# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Load the saved Willflame action histories used for profiler timing.

Read versioned JSON files for two through five players from the data
directory. Use load_corpus to read one file; each list entry gives the
actions for the Game Seed equal to that entry's index.
"""

from __future__ import annotations

from importlib import resources
import json


def corpus_name(num_players: int) -> str:
    """Build the saved-history filename for this player count.

    Put the player count into the fixed Willflame corpus filename. This only
    builds the name; load_corpus is the function that opens and reads the
    packaged file.

    Args:
        num_players: Player count embedded in the filename; bundled counts
            are two through five.

    Returns:
        A resource filename of the form
        willflame_hgroup_level1_<count>p_v1.json. Resource existence is not
        checked.
    """

    # Put the player count into the fixed Willflame corpus filename.
    return f"willflame_hgroup_level1_{num_players}p_v1.json"


def load_corpus(num_players: int) -> list[list[int]]:
    """Read the saved action histories for this player count.

    Locate the JSON file in the profiler's data directory, read its UTF-8
    text, and decode it. Return the list in file order because each entry's
    index determines the Game Seed used to replay it.

    Args:
        num_players: Player count selecting a bundled corpus, from two
            through five.

    Returns:
        A list indexed by Game Seed, each entry containing its Canonical
        Action ID history.

    Raises:
        OSError: The packaged corpus resource cannot be read.
        json.JSONDecodeError: The packaged resource does not contain valid JSON.
    """

    # Locate the JSON file in the profiler's data directory, read its UTF-8 text, and
    # decode it.
    resource = resources.files(__package__).joinpath(
        "data", corpus_name(num_players)
    )
    return json.loads(resource.read_text(encoding="utf-8"))

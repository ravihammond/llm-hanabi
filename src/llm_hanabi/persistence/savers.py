# -*- coding: utf-8 -*-
"""Functions for saving different data types to files."""

import logging
from pathlib import Path
from typing import Any, Dict
from compact_json import Formatter
from pprint import pprint


logger = logging.getLogger(__name__)

def save_json(data: Dict[str, Any], file_path: Path) -> None:
    """
    Write *data* to *file_path* using compact-json's Formatter so that
    small inner containers like `[0, 4]` or `[5, 30, 30]` remain on one line.
    """
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)

        fmt = Formatter(
            indent_spaces=2,
            always_expand_depth=1,
            dont_justify_numbers=True,
        )
        json_string = fmt.serialize(data) + "\n"

        with file_path.open("w", encoding="utf-8") as f:
            f.write(json_string)

        logger.debug("Successfully saved JSON data to %s", file_path)
    except Exception as e:
        logger.error("Failed to save JSON data to %s: %s", file_path, e, exc_info=True)


def append_jsonl(entry: Dict[str, Any], file_path: Path) -> None:
    """
    Append *entry* as a single JSON line, using compact-json with
    *no* indentation so the whole object stays on one line.
    """
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)

        fmt = Formatter(
            indent_spaces=2,
            always_expand_depth=1,
            dont_justify_numbers=True,
        )
        json_line = fmt.serialize(entry) + "\n"

        with file_path.open("a", encoding="utf-8") as f:
            f.write(json_line)

        logger.debug("Successfully appended entry to %s", file_path)
    except Exception as e:
        logger.error("Failed to append entry to %s: %s", file_path, e, exc_info=True)

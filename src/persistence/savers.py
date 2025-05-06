# -*- coding: utf-8 -*-
"""Functions for saving different data types to files."""

import json
import logging
from pathlib import Path
from typing import Any, Dict


logger = logging.getLogger(__name__)


def save_json(data: Dict[str, Any], file_path: Path) -> None:
    """Saves dictionary data to a JSON file.

    Args:
        data: Dictionary to save.
        file_path: Path object for the output .json file.
    """
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str)
        logger.debug("Successfully saved JSON data to %s", file_path)
    except Exception as e:
        logger.error("Failed to save JSON data to %s: %s", file_path, e, exc_info=True)


def append_jsonl(entry: Dict[str, Any], file_path: Path) -> None:
    """Appends a dictionary as a new line to a JSON Lines file.

    Args:
        entry: Dictionary representing the JSON object to append.
        file_path: Path object for the output .jsonl file.
    """
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, 'a', encoding='utf-8') as f:
            json_string = json.dumps(entry, ensure_ascii=False, default=str)
            f.write(json_string + '\n')
        logger.debug("Successfully appended entry to %s", file_path)
    except Exception as e:
        logger.error("Failed to append entry to %s: %s", file_path, e, exc_info=True)

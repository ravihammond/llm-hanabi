"""Locate literal approved JSON values in their original source text."""

from bisect import bisect_right
import json
from pathlib import Path
import textwrap


class JsonSource:
    """Index keys and array items without reserializing approved expectations."""

    def __init__(self, path: Path, text: str):
        """Index an already validated JSON document, retaining original offsets."""
        self.path = path
        self.text = text
        self.lines = text.splitlines()
        self.starts = [0] + [i + 1 for i, char in enumerate(text) if char == "\n"]
        self.positions = {}
        self._decoder = json.JSONDecoder()
        self._scan(0, ())

    def _space(self, offset: int) -> int:
        """Advance over JSON whitespace while preserving character coordinates."""
        while offset < len(self.text) and self.text[offset] in " \t\r\n":
            offset += 1
        return offset

    def _scan(self, offset: int, coordinates: tuple, anchor=None) -> int:
        """Walk validated syntax, recording key locations and array value starts."""
        offset = self._space(offset)
        if coordinates in self.positions:
            # json.loads keeps the last duplicate key, including only its children.
            stale = [
                key for key in self.positions if key[: len(coordinates)] == coordinates
            ]
            for key in stale:
                del self.positions[key]
        self.positions[coordinates] = offset if anchor is None else anchor
        opening = self.text[offset]
        if opening not in "[{":
            return self._decoder.raw_decode(self.text, offset)[1]
        offset = self._space(offset + 1)
        closing = "}" if opening == "{" else "]"
        index = 0
        while self.text[offset] != closing:
            if opening == "{":
                anchor = offset
                key, end = self._decoder.raw_decode(self.text, offset)
                offset = self._scan(self._space(end) + 1, (*coordinates, key), anchor)
            else:
                offset = self._scan(offset, (*coordinates, index))
                index += 1
            offset = self._space(offset)
            if self.text[offset] == ",":
                offset = self._space(offset + 1)
        return offset + 1

    def nearest(self, coordinates: tuple) -> tuple:
        """Find the nearest existing approved parent for an absent value."""
        while coordinates not in self.positions and coordinates:
            coordinates = coordinates[:-1]
        return coordinates

    def location(self, coordinates: tuple) -> str:
        """Return the original filename and one-based line and character column."""
        offset = self.positions[coordinates]
        line = bisect_right(self.starts, offset)
        column = offset - self.starts[line - 1] + 1
        try:
            path = self.path.relative_to(Path.cwd())
        except ValueError:
            path = self.path
        return f"{path}:{line}:{column}"

    def excerpt(self, coordinates: tuple) -> str:
        """Show a small excerpt with exact line numbers and common indent removed."""
        line = bisect_right(self.starts, self.positions[coordinates])
        start, end = max(0, line - 2), min(len(self.lines), line + 2)
        excerpt = textwrap.dedent("\n".join(self.lines[start:end])).splitlines()
        return "\n".join(
            f"{'>' if number == line else ' '} {number} | {self._window(text, number, coordinates)}"
            for number, text in enumerate(excerpt, start + 1)
        )

    def _window(self, text: str, line: int, coordinates: tuple) -> str:
        """Crop long source lines around their actual key, keeping the source line label."""
        if len(text) <= 120:
            return text
        offset = self.positions[coordinates] - self.starts[line - 1]
        removed_indent = len(self.lines[line - 1]) - len(text)
        start = max(0, min(len(text) - 120, offset - removed_indent - 30))
        end = start + 120
        return (
            ("…" if start else "") + text[start:end] + ("…" if end < len(text) else "")
        )

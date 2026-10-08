"""Compare complete H-Group JSON values without changing their interpretation."""

from collections.abc import Iterator
from dataclasses import dataclass, field
import json
import re

MISSING = object()


@dataclass(frozen=True)
class Mismatch:
    """Identify one changed semantic field and its literal values.

    Attributes:
        path: Field path within the compared game document or boundary.
        expected: Literal approved value, or MISSING for an unexpected field.
        actual: Fresh actual value, or MISSING when an approved field is absent.
    """

    path: str
    expected: object
    actual: object
    coordinates: tuple[str | int, ...] = field(default=(), compare=False)

    @property
    def category(self) -> str:
        """Describe the exact difference without accepting additions or omissions.

        Returns:
            ADDED, REMOVED, TYPE, or CHANGED for the exact difference.
        """

        # Distinguish missing values before comparing exact types and changed values.
        if self.expected is MISSING:
            return "ADDED"
        if self.actual is MISSING:
            return "REMOVED"
        return "TYPE" if type(self.expected) is not type(self.actual) else "CHANGED"

    @property
    def pointer(self) -> str:
        """Return an RFC 6901 pointer with literal keys and array indexes.

        Returns:
            RFC 6901 pointer using escaped literal keys and array indexes.
        """

        # Escape literal JSON keys while preserving array indexes in the source pointer.
        return "".join(
            "/" + str(part).replace("~", "~0").replace("/", "~1")
            for part in self.coordinates
        )


def is_scalar_list(value: object) -> bool:
    """Identify a complete identity set or ordered list of scalar facts.

    Args:
        value: Literal JSON value being compared or displayed.

    Returns:
        True for a list containing no nested records or lists, including empty lists.
    """
    # Comparison and display treat the same whole field as one reviewable value.
    return isinstance(value, list) and all(
        not isinstance(item, (dict, list)) for item in value
    )


def compare_value(
    expected: object,
    actual: object,
    path: str = "",
    *,
    ignored_fields: frozenset[str] = frozenset(),
) -> Iterator[Mismatch]:
    """Report complete typed differences without coercing approved values.

    Args:
        expected: Literal value parsed from approved JSON.
        actual: Fresh value from the shared semantic projection.
        path: Location of this value within its game or boundary.
        ignored_fields: Exact dictionary keys to skip at every nesting level.

    Yields:
        Every non-excluded differing field. Primitive lists are one field; lists containing
        records retain index paths so individual semantic changes remain clear.
    """

    # Delegate literal comparison without coercing either source value.
    coordinates = tuple(
        int(index) if index else key
        for key, index in re.findall(r"([^.\[\]]+)|\[(\d+)\]", path)
    )
    yield from _compare(expected, actual, path, coordinates, ignored_fields)


def _compare(expected, actual, path, coordinates, ignored_fields) -> Iterator[Mismatch]:
    """Carry literal key coordinates alongside the established display path.

    Args:
        expected: Unmodified approved value.
        actual: Freshly generated value.
        path: Human-readable field path.
        coordinates: Literal keys and integer array positions for JSON navigation.
        ignored_fields: Exact dictionary keys excluded from comparison.

    Yields:
        Every non-excluded typed difference, in deterministic key and array order.
    """
    # Booleans and numbers are different kinds of facts despite Python equality.
    if type(expected) is not type(actual):
        yield Mismatch(path, expected, actual, coordinates)
        return

    # Skip excluded keys before reading values, including absent or differently typed ones.
    if isinstance(expected, dict):
        for key in sorted((expected.keys() | actual.keys()) - ignored_fields):
            child_path = (
                (f"{path}.{key}" if path else str(key))
                if re.fullmatch(r"[A-Za-z_]\w*", key)
                else f"{path}[{json.dumps(key, ensure_ascii=False)}]"
            )
            yield from _compare(
                expected.get(key, MISSING),
                actual.get(key, MISSING),
                child_path,
                (*coordinates, key),
                ignored_fields,
            )
        return

    # An identity set or ordered scalar history is one reviewable changed field.
    if isinstance(expected, list):
        if is_scalar_list(expected) and is_scalar_list(actual):
            different = len(expected) != len(actual) or any(
                type(left) is not type(right) or left != right
                for left, right in zip(expected, actual)
            )
            if different:
                yield Mismatch(path, expected, actual, coordinates)
            return

        # Structured records keep their meaningful order and missing-item details.
        for index in range(max(len(expected), len(actual))):
            yield from _compare(
                expected[index] if index < len(expected) else MISSING,
                actual[index] if index < len(actual) else MISSING,
                f"{path}[{index}]",
                (*coordinates, index),
                ignored_fields,
            )
        return
    if expected != actual:
        yield Mismatch(path, expected, actual, coordinates)


def format_value(value: object) -> str:
    """Render a literal diagnostic value without semantic interpretation.

    Args:
        value: JSON-compatible value or the missing-field sentinel.

    Returns:
        Compact readable JSON, or an explicit marker for an absent value.
    """
    # Missing is different from JSON null and must remain visible in diagnostics.
    return "<missing>" if value is MISSING else json.dumps(value, ensure_ascii=False)

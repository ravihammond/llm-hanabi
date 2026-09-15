"""Compare complete approved JSON values without changing their interpretation."""

from collections.abc import Iterator
from dataclasses import dataclass
import json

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
) -> Iterator[Mismatch]:
    """Report complete typed differences without coercing approved values.

    Args:
        expected: Literal value parsed from approved JSON.
        actual: Fresh value from the shared semantic projection.
        path: Location of this value within its game or boundary.

    Yields:
        Every differing field. Primitive lists are one field; lists containing
        records retain index paths so individual semantic changes remain clear.
    """
    # Booleans and numbers are different kinds of facts despite Python equality.
    if type(expected) is not type(actual):
        yield Mismatch(path, expected, actual)
        return

    # Compare the full key union, retaining absence rather than filling defaults.
    if isinstance(expected, dict):
        for key in sorted(expected.keys() | actual.keys()):
            child_path = f"{path}.{key}" if path else str(key)
            yield from compare_value(
                expected.get(key, MISSING),
                actual.get(key, MISSING),
                child_path,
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
                yield Mismatch(path, expected, actual)
            return

        # Structured records keep their meaningful order and missing-item details.
        for index in range(max(len(expected), len(actual))):
            yield from compare_value(
                expected[index] if index < len(expected) else MISSING,
                actual[index] if index < len(actual) else MISSING,
                f"{path}[{index}]",
            )
        return
    if expected != actual:
        yield Mismatch(path, expected, actual)


def format_value(value: object) -> str:
    """Render a literal diagnostic value without semantic interpretation.

    Args:
        value: JSON-compatible value or the missing-field sentinel.

    Returns:
        Compact readable JSON, or an explicit marker for an absent value.
    """
    # Missing is different from JSON null and must remain visible in diagnostics.
    return (
        "<missing>"
        if value is MISSING
        else json.dumps(value, ensure_ascii=False)
    )

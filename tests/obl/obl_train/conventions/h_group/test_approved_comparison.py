"""Compare literal approved semantic values without coercion or rewriting."""

import copy

import pytest


def test_comparison_distinguishes_boolean_facts_and_whole_identity_sets() -> None:
    """Keep false distinct from zero and count one changed meaning as one field."""
    from tests.obl.obl_train.conventions.h_group.approved.comparison import (
        Mismatch,
        compare_value,
    )

    # Both regressions can otherwise disappear through permissive equality or
    # become noisy per-identity differences instead of the affected meaning.
    expected = {"follows": False, "play": ["R1", "Y2"]}
    actual = {"follows": 0, "play": ["R1", "B3"]}

    differences = list(compare_value(expected, actual))
    assert differences == [
        Mismatch("follows", False, 0),
        Mismatch("play", ["R1", "Y2"], ["R1", "B3"]),
    ]
    assert differences[0].expected is False
    assert type(differences[0].actual) is int


def test_comparison_preserves_missing_extra_and_absent_record_details() -> None:
    """Report every missing field or record without supplying semantic defaults."""
    from tests.obl.obl_train.conventions.h_group.approved.comparison import (
        MISSING,
        Mismatch,
        compare_value,
    )

    # Empty meanings and absent fields are different reviewed structures.
    expected = {"cards": [{"card_id": 7, "play": ["R1"]}], "clue_tokens": 1}
    actual = {"cards": [{"card_id": 7, "save": []}, {"card_id": 8}], "extra": False}

    assert list(compare_value(expected, actual)) == [
        Mismatch("cards[0].play", ["R1"], MISSING),
        Mismatch("cards[0].save", MISSING, []),
        Mismatch("cards[1]", MISSING, {"card_id": 8}),
        Mismatch("clue_tokens", 1, MISSING),
        Mismatch("extra", MISSING, False),
    ]


def test_comparison_preserves_record_order_and_nested_field_paths() -> None:
    """Identify fields in reordered boundaries instead of comparing them as sets."""
    from tests.obl.obl_train.conventions.h_group.approved.comparison import (
        Mismatch,
        compare_value,
    )

    # Boundaries are chronological records, so exchanging them changes their facts.
    expected = [
        {"boundary": 0, "facts": {"save": False}},
        {"boundary": 1, "facts": {"save": True}},
    ]
    actual = list(reversed(expected))

    assert list(compare_value(expected, actual, "boundaries")) == [
        Mismatch("boundaries[0].boundary", 0, 1),
        Mismatch("boundaries[0].facts.save", False, True),
        Mismatch("boundaries[1].boundary", 1, 0),
        Mismatch("boundaries[1].facts.save", True, False),
    ]


@pytest.mark.parametrize("expected, actual", [
    (0, 0.0),
    (None, ""),
    ([], None),
    ([False, 1], [0, 1]),
    ([1, 2], [2, 1]),
    (["R1"], ["R1", "Y1"]),
])
def test_comparison_keeps_types_and_order_in_scalar_fields(expected, actual) -> None:
    """Count each changed scalar or primitive list as one complete field.

    Args:
        expected: Approved scalar or list whose exact kind and order matter.
        actual: Changed value that must not be coerced or partially accepted.
    """
    from tests.obl.obl_train.conventions.h_group.approved.comparison import compare_value

    # Preserve the original values in the diagnostic instead of normalizing them.
    differences = list(compare_value(expected, actual, "field"))
    assert len(differences) == 1
    assert differences[0].path == "field"
    assert differences[0].expected is expected
    assert differences[0].actual is actual


def test_comparison_leaves_equal_values_unchanged_and_formats_absence() -> None:
    """Ignore dictionary insertion order while keeping input values intact."""
    from tests.obl.obl_train.conventions.h_group.approved.comparison import (
        MISSING,
        compare_value,
        format_value,
    )

    # Equivalent maps may have different serialization order without differing facts.
    expected = {"play": ["R1", "Y2"], "follows": False, "focus": None}
    actual = {"focus": None, "follows": False, "play": ["R1", "Y2"]}
    before = copy.deepcopy((expected, actual))
    assert list(compare_value(expected, actual)) == []
    assert (expected, actual) == before

    # Missing data, JSON null and false remain distinct in professional diagnostics.
    assert format_value(MISSING) == "<missing>"
    assert format_value(None) == "null"
    assert format_value(False) == "false"
    assert format_value(["R1", "Y2"]) == '["R1", "Y2"]'

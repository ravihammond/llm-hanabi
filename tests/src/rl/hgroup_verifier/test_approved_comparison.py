"""Compare literal approved semantic values without coercion or rewriting."""

import copy

import pytest


@pytest.mark.parametrize(
    "expected_fields, actual_fields",
    [
        ({"trash": ["W2"]}, {"trash": []}),
        ({}, {"duplicated": ["W2"], "note_identities": []}),
        ({"duplicated": ["W2"], "note_identities": []}, {}),
        ({"trash": []}, {"trash": None}),
    ],
)
def test_comparison_ignores_exact_nested_keys_without_changing_inputs(
    expected_fields, actual_fields
):
    """Exclude selected fields while retaining similarly named differences.

    Args:
        expected_fields: Approved fields whose differences should be ignored.
        actual_fields: Current fields whose differences should be ignored.
    """
    from rl.hgroup_verifier.comparison import Mismatch, compare_value

    # Place selected fields inside a card so exclusions must cross lists and maps.
    expected = {"cards": [{**expected_fields, "known_trash": False}]}
    actual = {"cards": [{**actual_fields, "known_trash": True}]}
    original = copy.deepcopy((expected, actual))

    differences = list(
        compare_value(
            expected,
            actual,
            ignored_fields=frozenset({"trash", "duplicated", "note_identities"}),
        )
    )

    # The remaining fact still differs, and comparison never edits either input.
    assert differences == [Mismatch("cards[0].known_trash", False, True)]
    assert (expected, actual) == original


def test_exclusions_preserve_parent_differences_and_match_case_exactly():
    """Keep missing records and unmatched keys visible despite field exclusions."""
    from rl.hgroup_verifier.comparison import MISSING, Mismatch, compare_value

    # Ignoring a field does not excuse removing its card or changing the parent type.
    expected = {"cards": [{"trash": ["W2"]}]}
    ignored_fields = frozenset({"trash"})
    assert list(
        compare_value(expected, {"cards": []}, ignored_fields=ignored_fields)
    ) == [Mismatch("cards[0]", {"trash": ["W2"]}, MISSING)]
    assert list(
        compare_value(expected, {"cards": None}, ignored_fields=ignored_fields)
    ) == [Mismatch("cards", [{"trash": ["W2"]}], None)]

    # Display labels and unknown names are not aliases for literal JSON keys.
    assert list(
        compare_value(
            {"trash": ["W2"]},
            {"trash": []},
            ignored_fields=frozenset({"Trash", "unknown"}),
        )
    ) == [Mismatch("trash", ["W2"], [])]


def test_differences_expose_categories_and_unambiguous_json_pointers():
    """Navigate unusual keys without confusing array positions with action IDs."""

    # Compare unusual object keys and inspect category labels and escaped JSON pointers.
    from rl.hgroup_verifier.comparison import compare_value

    expected = {"a.b/~": [{"null": None, "old": [], "typed": False}]}
    actual = {"a.b/~": [{"null": False, "new": [], "typed": 0}]}
    differences = list(compare_value(expected, actual))
    assert [(item.category, item.pointer) for item in differences] == [
        ("ADDED", "/a.b~1~0/0/new"),
        ("TYPE", "/a.b~1~0/0/null"),
        ("REMOVED", "/a.b~1~0/0/old"),
        ("TYPE", "/a.b~1~0/0/typed"),
    ]
    changed = list(compare_value([1, 2], [2, 1], "deck_order"))
    assert changed[0].category == "CHANGED"
    assert changed[0].pointer == "/deck_order"


def test_comparison_distinguishes_boolean_facts_and_whole_identity_sets() -> None:
    """Keep false distinct from zero and count one changed meaning as one field."""
    from rl.hgroup_verifier.comparison import (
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
    from rl.hgroup_verifier.comparison import (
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
    from rl.hgroup_verifier.comparison import (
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


@pytest.mark.parametrize(
    "expected, actual",
    [
        (0, 0.0),
        (None, ""),
        ([], None),
        ([False, 1], [0, 1]),
        ([1, 2], [2, 1]),
        (["R1"], ["R1", "Y1"]),
    ],
)
def test_comparison_keeps_types_and_order_in_scalar_fields(expected, actual) -> None:
    """Count each changed scalar or primitive list as one complete field.

    Args:
        expected: Approved scalar or list whose exact kind and order matter.
        actual: Changed value that must not be coerced or partially accepted.
    """
    from rl.hgroup_verifier.comparison import compare_value

    # Preserve the original values in the diagnostic instead of normalizing them.
    differences = list(compare_value(expected, actual, "field"))
    assert len(differences) == 1
    assert differences[0].path == "field"
    assert differences[0].expected is expected
    assert differences[0].actual is actual


def test_comparison_leaves_equal_values_unchanged_and_formats_absence() -> None:
    """Ignore dictionary insertion order while keeping input values intact."""
    from rl.hgroup_verifier.comparison import (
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

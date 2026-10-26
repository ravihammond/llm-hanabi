"""Keep the independent host-only ordinary oracle explicitly tiny."""

import pytest

from tests.src.rl.conventions.h_group import matching_oracle


_STANDARD_COPIES = (3, 2, 2, 2, 1) * 5


@pytest.mark.parametrize(
    "domains,valid,capacity,expected,feasible",
    (
        ((3, 1, 0), (True, True, False), (1, 1) + (0,) * 23, (2, 1, 0), True),
        ((1, 2, 4, 8, 16, 32, 64, 128, 256, 512), (True,) * 10,
         (1,) * 10 + (0,) * 15, (1, 2, 4, 8, 16, 32, 64, 128, 256, 512), True),
        ((15,) * 6, (True,) * 6, (3, 2, 2, 2) + (0,) * 21, (15,) * 6, True),
        (((1 << 25) - 1,), (False,), _STANDARD_COPIES, (0,), True),
        ((0,), (True,), _STANDARD_COPIES, (0,), False),
        ((0,), (False,), _STANDARD_COPIES, (0,), True),
    ),
    ids=("independent-copy-answer", "ten-card-boundary", "exactly-4096-assignments",
         "absent-full-identity-word", "impossible-present-card", "absent-empty-word"))
def test_tiny_oracle_accepts_only_its_known_small_and_boundary_inputs(
        domains, valid, capacity, expected, feasible):
    """Check independent literal answers and both permitted input limits.

    Args:
        domains: Explicit ordinary identity words, without retained conventions.
        valid: Original occupied flags, including independent padding controls.
        capacity: Declared physical counts for all25 identity positions.
        expected: Independently worked supported identity words.
        feasible: Independently known existence of an ordinary assignment.
    """
    # Two cards competing for one identity force the first word3 to identity1.
    # The larger controls exercise input limits, not any production matching:
    # six four-choice cards have exactly4**6=4096 declared combinations.
    result = matching_oracle.support(domains, valid, capacity)
    assert result.masks == expected
    assert result.feasible is feasible


@pytest.mark.parametrize(
    "domains,valid,capacity,message",
    (
        ((1, 2), (True,), _STANDARD_COPIES, "matching validity flags"),
        ((1,) * 11, (True,) * 11, _STANDARD_COPIES, "at most ten card slots"),
        ((15,) * 7, (True,) * 7, _STANDARD_COPIES, "at most 4,096 assignments"),
        ((1,), (True,), _STANDARD_COPIES[:-1], "all 25 physical copy counts"),
        ((1,), (True,), _STANDARD_COPIES + (1,), "all 25 physical copy counts"),
        ((-1,), (True,), _STANDARD_COPIES, "only the 25 identities"),
        ((1 << 25,), (True,), _STANDARD_COPIES, "only the 25 identities"),
        ((1 << 25,), (False,), _STANDARD_COPIES, "only the 25 identities"),
    ),
    ids=("validity-width-mismatch", "eleven-cards", "too-many-assignments",
         "short-copy-vector", "long-copy-vector", "negative-identity-word",
         "identity25-outside-mask", "invalid-word-even-when-absent"))
def test_tiny_oracle_rejects_oversized_or_malformed_inputs(
        domains, valid, capacity, message):
    """Reject invalid shapes, identity words and excessive declared products.

    Args:
        domains: Malformed ordinary identity words or an excessive tiny family.
        valid: Declared occupied flags, independent of mask validation.
        capacity: Declared physical count vector, including both wrong lengths.
        message: Relevant public ValueError explanation from the existing oracle.
    """
    # These are fixture guards. An input beyond either limit must be rejected
    # before enumeration, including invalid masks hidden in an absent position.
    with pytest.raises(ValueError, match=message):
        matching_oracle.support(domains, valid, capacity)

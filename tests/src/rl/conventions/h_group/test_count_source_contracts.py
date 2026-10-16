"""Preserve count-known sources without inventing accepted useful roles."""

import jax.numpy as jnp
import pytest

from tests.src.rl.conventions.h_group import matching_oracle
from tests.src.rl.conventions.h_group.matching_test_support import (
    FIND_REQUIRED, FIND_SUPPORT, PROJECT_DUPLICATES, _hidden_supplier_scope,
    _public_exhausted_r1_scope,
)


@pytest.mark.jax
@pytest.mark.parametrize("profile", ("two_cards", "padded_frame"))
def test_public_exhaustion_keeps_the_original_self_count_known_donor(profile):
    """A public exhausted identity qualifies an ordinary donor independently.

    Args:
        profile: Both original source widths, counts and padding controls.
    """
    # The original R1/R2 clue remains broad. Public R1 exhaustion identifies
    # this donor as R2 while its neighbor still permits either R2 or Y1.
    inputs, valid, original_ids = _public_exhausted_r1_scope(profile)
    raw = ((3, 34) if profile == "two_cards" else
           (3, 34, 1024, 32768, 1048576) + (0,) * 5)
    counts = ((0, 2, 0, 0, 0, 1) + (0,) * 19 if profile == "two_cards" else
              (0, 2, 2, 2, 1) + (3, 2, 2, 2, 1) * 4)
    occupied = tuple(word != 0 for word in raw)
    supported = (2,) + raw[1:]
    size = len(raw)
    assert tuple(inputs["raw"].tolist()) == raw
    assert tuple(inputs["capacity"].tolist()) == counts
    assert valid.tolist() == list(occupied)
    expected = matching_oracle.support(raw, occupied, counts)
    ordinary = FIND_SUPPORT(inputs["raw"], valid, inputs["capacity"])
    assert expected.feasible and expected.masks == supported
    assert bool(ordinary.feasible) and tuple(ordinary.masks.tolist()) == supported
    assert tuple(inputs["support"].tolist()) == tuple(inputs["ground"].tolist()) == supported
    assert inputs["positive"].tolist() == [0] * size
    assert inputs["strong"].tolist() == [False] * size
    assert inputs["dependencies"].tolist() == [[0, 0]] * size
    cohort = FIND_REQUIRED(inputs["support"], valid & inputs["strong"],
                           original_ids, inputs["dependencies"])
    assert bool(cohort.feasible) and int(cohort.mask) == 0
    actual = PROJECT_DUPLICATES(
        **inputs, required_mask=cohort.mask, cohort_dependencies=cohort.dependencies)
    assert actual.tolist() == [0, 2] + [0] * (size - 2)

    # Both physical arrangements exist. A duplicate note excludes useful R2
    # on the target; it does not erase physical R2 or the independent Y1 option.
    for target in (2, 32):
        words = (2, target) + raw[2:]
        witness = matching_oracle.support(words, occupied, counts)
        assert witness.feasible and witness.masks == words
    assert int(inputs["support"][1] & ~actual[1]) == 32


@pytest.mark.jax
@pytest.mark.parametrize("profile", ("retained_unary", "literal_singleton"))
def test_original_foreign_unary_red_two_source_qualifies_independently(profile):
    """Preserve the explicit unary-positive controls in both foreign source rows.

    Args:
        profile: Original four-card or two-card foreign source geometry.
    """
    # This fixture keeps its original broad physical clue beside a separate retained
    # unary R2 fact. This fixture instead supplies original literal singleton R2.
    if profile == "retained_unary":
        physical_raw, unary = (3, 64, 34, 128), (2, 64, 34, 128)
        owned = (False,) * 2 + (True,) * 2
        counts, target = (0, 2, 0, 0, 0, 1, 1, 1) + (0,) * 17, 2
    else:
        physical_raw, unary, owned = (2, 34), (2, 34), (False, True)
        counts, target = (0, 2, 0, 0, 0, 1) + (0,) * 19, 1
    size = len(unary)
    inputs = _hidden_supplier_scope(
        unary, (False,) * size, counts, dead=1 if profile == "literal_singleton" else 0)
    inputs["owned"] = jnp.asarray(owned, jnp.bool_)
    valid, original_ids = jnp.ones(size, jnp.bool_), jnp.arange(size, dtype=jnp.int32)
    ordinary = FIND_SUPPORT(jnp.asarray(physical_raw, jnp.uint32), valid,
                            inputs["capacity"])
    expected = matching_oracle.support(physical_raw, (True,) * size, counts)
    assert expected.feasible and expected.masks == unary
    assert bool(ordinary.feasible) and tuple(ordinary.masks.tolist()) == unary
    assert tuple(inputs["raw"].tolist()) == unary
    assert inputs["positive"].tolist() == [0] * size
    assert inputs["owned"].tolist() == list(owned)
    assert int(inputs["dead"]) == (1 if profile == "literal_singleton" else 0)
    cohort = FIND_REQUIRED(inputs["support"], valid & inputs["strong"],
                           original_ids, inputs["dependencies"])
    assert bool(cohort.feasible) and int(cohort.mask) == 0

    # Both target values remain physical. The outer-hidden unary source can
    # donate to the modeled owner without acquiring a useful role or cohort.
    actual = PROJECT_DUPLICATES(
        **inputs, required_mask=cohort.mask, cohort_dependencies=cohort.dependencies)
    assert actual.tolist() == [2 if slot == target else 0 for slot in range(size)]
    for value in (2, 32):
        witness = unary[:target] + (value,) + unary[target + 1:]
        assert matching_oracle.support(witness, (True,) * size, counts).feasible

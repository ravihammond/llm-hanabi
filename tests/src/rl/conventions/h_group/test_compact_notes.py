"""Preserve the original compact-note examples using the current reducer."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import inspection_boundary


def _compact(supported, good=0, duplicated=0, trash=0, finesse=0,
             observed=0, clued=False):
    """Declare category inputs and ask the actual compact-note producer.

    Args:
        supported: Original possible identities, supplied as component premises.
        good: Independently established useful Good Touch identities.
        duplicated: Independent duplicate identity diagnostics.
        trash: Publicly dead identity diagnostics.
        finesse: Certified original named Finesse identities.
        observed: Independently observed original Finesse identities.
        clued: Original card has a positive literal clue.

    Returns:
        Actual compact-note word in the canonical game/owner/card geometry.
    """
    # These examples test presentation of supplied facts. They never claim to
    # generate the evidence or turn a display witness into a play permission.
    values = [jnp.full((1, 1, 1), word, jnp.uint32)
              for word in (supported, good, finesse, observed, trash, duplicated)]
    return inspection_boundary._compact_notes(
        *values, jnp.full((1, 1, 1), clued, jnp.bool_))


@pytest.mark.jax
def test_unclued_duplicate_cannot_create_an_identity_note():
    """Keep an unmarked redundant B1 without a fabricated identity label."""
    # The exact B1 control separates duplication from positive evidence.
    assert _compact(1 << 20, duplicated=1 << 20).tolist() == [[[0]]]


@pytest.mark.jax
def test_clued_duplicate_fallback_cannot_hide_a_live_possibility():
    """Keep the unresolved live B3 beside duplicated R3 without a partial note."""
    # The empty Good Touch does not prove that every possibility is dead.
    assert _compact((1 << 2) | (1 << 22), duplicated=1 << 2,
                    clued=True).tolist() == [[[0]]]


@pytest.mark.jax
@pytest.mark.parametrize("clued", (False, True))
def test_possible_trash_cannot_replace_unresolved_live_identities(clued):
    """Keep unresolved live B5 beside the possible dead G1.

    Args:
        clued: Original positive-clue and unmarked controls.
    """
    # This fixture retains both original clue controls over the same mixed support.
    assert _compact((1 << 10) | (1 << 24), trash=1 << 10,
                    clued=clued).tolist() == [[[0]]]


@pytest.mark.jax
@pytest.mark.parametrize("observed", (False, True))
def test_established_unclued_finesse_keeps_its_identity_when_duplicated(observed):
    """Keep either original independent Finesse certificate without a clue.

    Args:
        observed: Use the observed certificate or the named Finesse certificate.
    """
    # The two evidence paths remain separate and retain the same B1.
    assert _compact(1 << 20, duplicated=1 << 20,
                    observed=(1 << 20) if observed else 0,
                    finesse=0 if observed else (1 << 20)).tolist() == [[[1 << 20]]]


@pytest.mark.jax
def test_regular_good_touch_has_priority_over_other_note_sources():
    """Prefer useful R1/Y1/W1 without adding a separately observed B1."""
    # This fixture preserves the exact useful word rather than unioning categories.
    good = (1 << 0) | (1 << 5) | (1 << 15)
    assert _compact(good | (1 << 20), good=good,
                    observed=1 << 20, clued=True).tolist() == [[[32801]]]


@pytest.mark.jax
@pytest.mark.parametrize(
    "supported,good,duplicated,trash,clued,expected",
    ((1081377, 32801, 1048576, 0, True, 32801),
     (4, 0, 12, 2, True, 4), (6, 0, 4, 2, True, 6),
     (1024, 0, 0, 1024, False, 1024), (0, 0, 4, 2, True, 0),
     (6, 0, 4, 2, False, 0)),
    ids=("gt-before-duplicate", "retained-r3", "dead-or-duplicate",
         "known-useless", "no-support", "untouched-mixed-expendability"))
def test_eligible_notes_retain_only_justified_identities(
        supported, good, duplicated, trash, clued, expected):
    """Retain all six worked results without reviving excluded diagnostics.

    Args:
        supported: Original retained identity word.
        good: Independently useful Good Touch word.
        duplicated: Broad original diagnostic duplication word.
        trash: Broad original permanently dead word.
        clued: Whether original positive literal evidence exists.
        expected: Independently written original compact-note result.
    """
    # A discardable card keeps its supported Trash and Duplicated alternatives.
    # Broader diagnostic identities and empty support cannot add possibilities.
    assert _compact(supported, good, duplicated, trash,
                    clued=clued).tolist() == [[[expected]]]


@pytest.mark.jax
@pytest.mark.parametrize("supported, good, expected",
                         ((6 | (1 << 21), 1 << 21, 1 << 21), (6, 0, 6)),
                         ids=("useful-B2", "expendable-R2-R3"))
def test_original_compact_note_prefers_good_touch_then_duplicate(
    supported, good, expected,
):
    """Prefer useful Blue2, then retain every expendable Red possibility.

    Args:
        supported: Original R2/R3 word, optionally retaining useful B2.
        good: Independently declared useful B2 or no Good Touch evidence.
        expected: Preferred B2 or the complete expendable R2/R3 identity note.
    """
    # Useful evidence takes precedence, but discardability cannot identify R3
    # when the same card could still be the publicly dead R2.
    assert _compact(supported, good=good, duplicated=4, trash=2,
                    clued=True).tolist() == [[[expected]]]

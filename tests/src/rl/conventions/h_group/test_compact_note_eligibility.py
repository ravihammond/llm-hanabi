"""Require evidence before displaying diagnostic identities as compact notes."""

from types import SimpleNamespace

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import profiler_evidence


def note_inputs(*, supported, good_touch=0, duplicated=0, trash=0, observed=0):
    """Build one card's public projection inputs from explicit identity masks.

    Args:
        supported: Retained possible identities.
        good_touch: Legitimate useful Good Touch identities.
        duplicated: Diagnostic redundant identities.
        trash: Diagnostic permanently unusable identities.
        observed: Independently certified Finesse identities.

    Returns:
        Observer views, diagnostic notes, and separate observed identities.
    """
    views = SimpleNamespace(
        variant_active=jnp.asarray([[True]]),
        outer_observer=jnp.asarray([[0]]), subject_player=jnp.asarray([[0]]),
        semantic_identity_masks=jnp.full((1, 1, 1, 1), supported, jnp.uint32),
    )
    notes = jnp.zeros((1, 1, 1, hsm_types.NUM_CARD_NOTES), jnp.uint32)
    for kind, identities in (
        (hsm_types.CardNoteKind.GOOD_TOUCH, good_touch),
        (hsm_types.CardNoteKind.DUPLICATED, duplicated),
        (hsm_types.CardNoteKind.TRASH, trash),
    ):
        notes = notes.at[..., int(kind)].set(identities)
    return views, notes, jnp.full((1, 1, 1), observed, jnp.uint32)


@pytest.mark.jax
def test_unclued_duplicate_cannot_create_an_identity_note():
    """Even certain duplication cannot supply the missing positive clue."""
    inputs = note_inputs(supported=1 << 20, duplicated=1 << 20)
    actual = profiler_evidence.profile_note_identities(
        *inputs, literal_clued=jnp.asarray([[[False]]])
    )
    assert actual.tolist() == [[[0]]]


@pytest.mark.jax
def test_clued_duplicate_fallback_cannot_hide_a_live_possibility():
    """R3 duplication cannot replace unresolved live B3 just because GT is empty."""
    inputs = note_inputs(supported=(1 << 2) | (1 << 22), duplicated=1 << 2)
    actual = profiler_evidence.profile_note_identities(
        *inputs, literal_clued=jnp.asarray([[[True]]])
    )
    assert actual.tolist() == [[[0]]]


@pytest.mark.jax
@pytest.mark.parametrize("clued", [False, True])
def test_possible_trash_cannot_replace_unresolved_live_identities(clued):
    """A possible dead G1 cannot label an otherwise unresolved card.

    Args:
        clued: Whether the unresolved card has received a positive clue.
    """
    inputs = note_inputs(supported=(1 << 10) | (1 << 24), trash=1 << 10)
    actual = profiler_evidence.profile_note_identities(
        *inputs, literal_clued=jnp.asarray([[[clued]]])
    )
    assert actual.tolist() == [[[0]]]


@pytest.mark.jax
@pytest.mark.parametrize("observed", [False, True])
def test_established_unclued_finesse_keeps_its_identity_when_duplicated(observed):
    """Independent Finesse evidence remains a note without a literal clue.

    Args:
        observed: Whether the identity is observer-certified or an owner Finesse.
    """
    views, notes, certificate = note_inputs(
        supported=1 << 20, duplicated=1 << 20,
        observed=(1 << 20) if observed else 0,
    )
    if not observed:
        notes = notes.at[..., int(hsm_types.CardNoteKind.FINESSE)].set(1 << 20)
    actual = profiler_evidence.profile_note_identities(
        views, notes, certificate, literal_clued=jnp.asarray([[[False]]])
    )
    assert actual.tolist() == [[[1 << 20]]]


@pytest.mark.jax
def test_regular_good_touch_has_priority_over_other_note_sources():
    """R1/Y1/W1 Good Touch wins without mixing in an observed B1 alternative."""
    good_touch = (1 << 0) | (1 << 5) | (1 << 15)
    inputs = note_inputs(
        supported=good_touch | (1 << 20), good_touch=good_touch,
        observed=1 << 20,
    )
    actual = profiler_evidence.profile_note_identities(
        *inputs, literal_clued=jnp.asarray([[[True]]])
    )
    assert actual.tolist() == [[[32801]]]


@pytest.mark.jax
@pytest.mark.parametrize(
    "supported,good_touch,duplicated,trash,clued,expected",
    [
        (1081377, 32801, 1048576, 0, True, 32801),
        (4, 0, 12, 2, True, 4),
        (6, 0, 4, 2, True, 4),
        (1024, 0, 0, 1024, False, 1024),
        (0, 0, 4, 2, True, 0),
        (6, 0, 4, 2, False, 0),
    ],
    ids=("gt-before-duplicate", "retained-r3", "dead-or-duplicate",
         "known-useless", "no-support", "untouched-mixed-expendability"),
)
def test_eligible_notes_retain_only_justified_identities(
    supported, good_touch, duplicated, trash, clued, expected,
):
    """Preserve the agreed notes without reviving excluded diagnostic identities.

    Args:
        supported: Retained identity mask.
        good_touch: Useful positive identity mask.
        duplicated: Broad diagnostic redundancy mask.
        trash: Broad diagnostic permanent-trash mask.
        clued: Whether a positive clue has touched this card.
        expected: Literal result from the worked examples.
    """
    inputs = note_inputs(supported=supported, good_touch=good_touch,
                         duplicated=duplicated, trash=trash)
    actual = profiler_evidence.profile_note_identities(
        *inputs, literal_clued=jnp.asarray([[[clued]]])
    )
    assert actual.tolist() == [[[expected]]]

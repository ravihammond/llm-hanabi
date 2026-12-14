"""Bound new hidden assumptions without erasing established delayed plays."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import connection_qualification, connection_rules


class ObserverFacts(NamedTuple):
    """Declare only the original observer facts read by route qualification."""

    cards: object
    owners: object
    observer: object
    giver: object
    target: object
    focus: object
    visible: object
    gotten: object
    roles: object
    playable: object
    conditions: object


def _observer_facts(actual_identity):
    """Place the observed focus outside the observer's hidden supplier hand.

    Args:
        actual_identity: Visible identity of the supplied original focus.

    Returns:
        The numerical qualification premises, without claiming a complete game.
    """
    # Supplier originals zero through two belong to the observer. The giver and
    # recipient occupy separate seats, and no recipient card reserves a rank.
    cards = jnp.arange(9, dtype=jnp.int32)
    visible = jnp.zeros(9, jnp.uint32).at[6].set(jnp.uint32(1 << actual_identity))
    # These original premises name no Finesse duty that could reserve a rank.
    return ObserverFacts(cards, cards // 3, jnp.int32(0), jnp.int32(1),
                         jnp.int32(2), jnp.int32(6), visible, cards < 3,
                         jnp.zeros((9, 6), jnp.uint32), jnp.uint32(0),
                         jnp.zeros(9, jnp.bool_))


def _original_lanes(rows):
    """Declare original route premises after their local safety calculation.

    Args:
        rows: Focus identity, prerequisite identities, new-assumption flags and
            independent existing-Play flags for each supplied alternative.

    Returns:
        Five bounded lanes with distinct ordered originals at every stage.
    """
    # These component inputs do not reconstruct a deal or choose a hidden
    # assignment. The test specifies what admission already knows about stages.
    identities = jnp.full(5, 24, jnp.int8)
    valid = jnp.arange(5) < len(rows)
    masks = jnp.zeros((5, 4), jnp.uint32)
    roles = jnp.zeros((5, 4), jnp.uint8)
    candidates = jnp.full((5, 4, 5), -1, jnp.int8)
    assumed = jnp.zeros((5, 4), jnp.bool_)
    independent = jnp.zeros((5, 4), jnp.bool_)
    for lane, (identity, required, new, existing) in enumerate(rows):
        count = len(required)
        identities = identities.at[lane].set(identity)
        masks = masks.at[lane, :count].set(jnp.asarray(
            tuple(1 << rank for rank in required), jnp.uint32))
        roles = roles.at[lane, :count].set(jnp.where(
            jnp.asarray(existing, jnp.bool_), jnp.uint8(1), jnp.uint8(2)))
        candidates = candidates.at[lane, :count, 0].set(jnp.arange(count, dtype=jnp.int8))
        assumed = assumed.at[lane, :count].set(jnp.asarray(new, jnp.bool_))
        independent = independent.at[lane, :count].set(jnp.asarray(existing, jnp.bool_))
    return connection_rules.Lane(
        identities, valid, valid, masks, roles, candidates, jnp.zeros_like(assumed),
        assumed=assumed, evidence_allowed=valid, independent=independent)


@pytest.mark.jax
@pytest.mark.parametrize(
    "focus,required,new,existing,first_role,possible,evidence",
    ((3, (2,), (True,), (False,), 2, True, False),
     (4, (1, 2, 3), (False, False, True), (False, True, False), 1, False, False),
     (3, (1, 2), (False, True), (True, False), 1, True, False),
     (3, (1, 2), (True, True), (False, False), 2, False, False),
     (4, (1, 2, 3), (False, False, False), (False, False, False), 2, True, True)),
    ids=("current-unknown", "unresolved-earlier-rank", "established-play-prefix",
         "two-new-promises", "prior-useful-promises"))
def test_external_hypothesis_only_adds_a_promise_at_the_first_missing_step(
        focus, required, new, existing, first_role, possible, evidence):
    """Keep an uncertain next connector without inventing a later hidden chain.

    Args:
        focus: Red identity of the hypothetical receiver reading.
        required: Original prerequisite identities in stack order.
        new: New useful-copy assumptions remaining after prefix safety.
        existing: Independently established prior Play stages.
        first_role: Original Play or Prompt role, separate from its certainty.
        possible: Expected compatibility after external qualification.
        evidence: Expected permission to establish connecting assumptions.
    """
    # The actual White card has the same rank and a direct explanation. A Red
    # alternative may need an uncertain next step, but cannot invent later ones.
    actual = focus + 15
    lanes = _original_lanes(((focus, required, new, existing), (actual, (), (), ())))
    # A partial earlier Play is still unresolved even though it is named Play.
    lanes = lanes._replace(roles=lanes.roles.at[0, 0].set(first_role))
    result = jax.jit(connection_qualification.qualify)(
        _observer_facts(actual), lanes, jnp.uint32(0))
    assert result.valid.tolist() == [possible, True, False, False, False]
    assert result.evidence_allowed.tolist() == [evidence, True, False, False, False]

    # Qualification changes admission and evidence only. The immutable original
    # windows and stage premises cannot be rewritten to obtain the result.
    for field in ("identity", "masks", "roles", "candidates", "conditional",
                  "assumed", "independent"):
        np.testing.assert_array_equal(getattr(result, field), getattr(lanes, field))


@pytest.mark.jax
def test_observed_higher_play_keeps_its_actual_unresolved_chain():
    """Let the actual observed higher Play establish its required original chain."""
    # This is an actual R5 explanation rather than an invented alternative to a
    # direct White5. Its original R2/R3/R4 requirements remain eligible evidence.
    lanes = _original_lanes(((4, (1, 2, 3), (True, True, True),
                              (False, False, False)),))
    result = jax.jit(connection_qualification.qualify)(
        _observer_facts(4), lanes, jnp.uint32(0))
    assert result.valid.tolist() == [True, False, False, False, False]
    assert result.evidence_allowed.tolist() == [True, False, False, False, False]
    np.testing.assert_array_equal(result.candidates, lanes.candidates)


@pytest.mark.jax
def test_observed_required_prefix_can_support_a_later_hidden_assumption():
    """Preserve a hypothetical R4 sharing the observed R5's required prefix."""
    # Both readings require the same original R2/R3 responses. Their prefix
    # agreement establishes R3 without pretending that R2 was already known.
    lanes = _original_lanes((
        (3, (1, 2), (True, True), (False, False)),
        (4, (1, 2, 3), (True, True, False), (False, False, True)),
    ))
    result = jax.jit(connection_qualification.qualify)(
        _observer_facts(4), lanes, jnp.uint32(0))
    assert result.valid.tolist() == [True, True, False, False, False]
    assert result.evidence_allowed.tolist() == [True, True, False, False, False]
    np.testing.assert_array_equal(result.candidates, lanes.candidates)

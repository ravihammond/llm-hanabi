"""Resolve a protected giver card only from an independent last-copy focus."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import clue_rules, connection_rules
from tests.src.rl.conventions.h_group.test_connection_chain_policy import (
    _assert_rejected,
    _assert_route,
    _card,
    _empty_facts,
)

G1, G2, G3, G4 = (1 << index for index in range(10, 14))


@jax.jit
def _build(inputs, reserved, remaining):
    """Apply the production deduction and build the original supplier windows.

    Args:
        inputs: Original permissions and pre-route focus possibilities.
        reserved: Useful focus identities determined independently of any route.
        remaining: Public copy counts after plays and discards.

    Returns:
        Connection meanings and original supplier records.
    """
    # Share one compilation across the controls, varying only the evidence.
    refined = clue_rules._receiver_connections(inputs, reserved, remaining)
    return connection_rules.build(refined)


def _green_clue(
    *, observer=4, source=G2 | G3, visible=G2, protected=True, strong=True,
    fresh=True, domain=G3, reserved=G3, copies=1, prior_role=None,
):
    """Place an off-Chop green focus behind the giver's earlier green card.

    Args:
        observer: Seat reading the clue from seat zero to seat four.
        source: Possible identities on the giver's card.
        visible: Identity the observer sees on that original, or zero if hidden.
        protected: Whether the giver's original was already clued.
        strong: Whether it carries an independent useful-copy guarantee.
        fresh: Whether this clue first touches the focus.
        domain: Complete focus possibilities before connection construction.
        reserved: Independently useful focus possibilities.
        copies: Remaining copies of the focus after public discards.
        prior_role: Earlier permission on the Two when a blind Three is needed.

    Returns:
        The production builder's result for these component premises.
    """
    # Leave the Red Three on Chop so the new green focus cannot be a Save.
    focus_identity = 13 if prior_role is not None else 12
    values = _empty_facts(3, observer)
    values.update(
        kind=np.int32(0), focus=np.int32(17), domain=np.uint32(domain),
        dead=np.uint32(G1), heights=np.array([0, 0, 1, 0, 0], np.int32),
        playable=np.uint32(sum(1 << i for i in (0, 5, 11, 15, 20))),
    )
    _card(values, 17, focus_identity, domain, protected=not fresh)
    values["touched"][16:18] = (False, True)

    # The receiver sees the giver's card but must explain how the giver could
    # know it. Both supplier readers therefore start with the same uncertainty.
    _card(values, 0, 11, source, protected=protected)
    values["visible"][0] = visible if observer != 0 else 0
    values["sources"][0] = values["conditioned_sources"][0] = source
    values["good"][0] &= ~np.uint32(G1)
    values["useful_copy_guaranteed"][0] = protected and strong

    # An older permission can anchor a blind G3 only if the original G2
    # identity was already established independently of the new clue.
    if prior_role is not None:
        values["roles"][0, prior_role] = source
        _card(values, 7, 12, (1 << 25) - 1)

    inputs = connection_rules.Inputs(**{
        name: jnp.asarray(value)[None, None] for name, value in values.items()
    })
    remaining = jnp.array([[3, 2, 2, 2, 1] * 5], jnp.int32)
    remaining = remaining.at[0, 10].set(2).at[0, focus_identity].set(copies)
    return _build(inputs, jnp.asarray([[reserved]], jnp.uint32), remaining)


@pytest.mark.jax
@pytest.mark.parametrize("source", [G2 | G3, G1 | G2 | G3])
def test_last_green_three_resolves_the_givers_original_prompt(source):
    """Let the critical Three account for a protected card's last alternative.

    Args:
        source: An ambiguous green card with or without historical Trash.
    """
    # The earlier useful promise permits excluding a dead G1. The G3 focus
    # then leaves a matching G2 on the giver's original, with no new supplier.
    _assert_route(_green_clue(source=source), 13, (2, 0, 0, 0), (0,), first_rank=12)


@pytest.mark.jax
@pytest.mark.parametrize("change", [
    pytest.param({"copies": 2}, id="spare-copy"),
    pytest.param({"domain": G3 | G4}, id="additional-focus-candidate"),
    pytest.param({"domain": G3 | G4, "reserved": G3 | G4}, id="ambiguous-focus"),
    pytest.param({"reserved": 0}, id="no-useful-focus"),
    pytest.param({"fresh": False}, id="repeated-focus"),
    pytest.param({"source": G2 | G3 | G4}, id="still-ambiguous"),
    pytest.param({"source": G1 | G2 | G3, "strong": False}, id="weak-touch"),
    pytest.param({"protected": False}, id="untouched-giver-card"),
    pytest.param({"visible": 0}, id="unseen-original"),
    pytest.param({"visible": G4}, id="incompatible-original"),
    pytest.param({"observer": 0}, id="giver-cannot-assume-own-card"),
    pytest.param({"observer": 1}, id="other-observer"),
])
def test_unproved_green_two_cannot_supply_the_three(change):
    """Withhold the new Prompt when a necessary premise is missing.

    Args:
        change: Variation on the matching last-copy connection.
    """
    # No other card can supply G2, so the builder must leave the route empty.
    _assert_rejected(_green_clue(**change))


@pytest.mark.jax
@pytest.mark.parametrize("role", (0, 1, 2), ids=("play", "prompt", "finesse"))
def test_receiver_deduction_cannot_certify_a_blind_three(role):
    """Require an independent Two before a blind Three can connect to Four.

    Args:
        role: The original Play, Prompt or Finesse covering the giver's card.
    """
    # An established G2 lets Bob supply G3. Seeing the same G2 while the
    # giver's original permission covers G2/G4 cannot justify a new Finesse.
    clue = dict(domain=G4, reserved=G4, prior_role=role)
    _assert_route(_green_clue(source=G2, **clue), 14, (1, 3, 0, 0), (0, 7), first_rank=12)
    _assert_rejected(_green_clue(source=G2 | G4, **clue))

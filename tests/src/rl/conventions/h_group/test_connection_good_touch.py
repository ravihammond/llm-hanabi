# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Apply existing Good Touch protection to newly promised connectors."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import rule_hierarchy
from rl.conventions.h_group import semantic_model
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.conventions.h_group.finesse_connection_test_support import (
    complete_deck,
    three_responder_boundary,
)
from tests.src.rl.conventions.h_group.waiting_finesse_test_support import (
    established_chain_boundary,
)


profile_actions = jax.jit(
    semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
)


def _giver_one_boundary(protected: bool, identities: tuple[int, ...]):
    """Give Alice controlled knowledge of a one before Emily's red-two clue.

    Args:
        protected: Whether Alice's oldest card already has a positive rank clue.
        identities: Identities Alice still considers possible for that card.

    Returns:
        The machine and physically consistent authority boundary before the clue.
    """
    # Two visible red ones leave a third copy possible in Alice's own hand.
    machine, authority, _ = three_responder_boundary(bob_has_red=False)
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 0, 0].set(
            semantic_test_fixtures.card(5)
        ),
        card_knowledge=authority.card_knowledge.at[0, 0, 0].set(
            jnp.isin(jnp.arange(25), jnp.asarray(identities)).astype(jnp.float32)
        ),
        ranks_revealed=authority.ranks_revealed.at[0, 0, 0, 0].set(protected),
    )
    hands = jnp.argmax(authority.player_hands[0].reshape(5, 4, 25), axis=-1)
    authority = complete_deck(
        authority, {seat: tuple(hand) for seat, hand in enumerate(hands.tolist())}
    )
    return machine, authority


@pytest.mark.jax
@pytest.mark.parametrize(
    "protected, identities, follows",
    [(True, (0, 5), False), (True, (5,), True), (False, tuple(range(25)), True)],
    ids=["protected-possible-red", "protected-yellow", "unprotected"],
)
def test_finesse_respects_only_existing_protected_possibilities(
    protected: bool, identities: tuple[int, ...], follows: bool,
) -> None:
    """Check a new R1 finesse against Alice's pre-clue useful promises.

    Args:
        protected: Whether Alice's oldest card already has a positive rank clue.
        identities: Identities Alice still considers possible for that card.
        follows: Whether Alice can safely promise another useful R1.
    """
    # Keep the connection fixed while varying its giver's existing useful promise.
    machine, authority = _giver_one_boundary(protected, identities)

    # The same red clue to Emily needs a finesse regardless of Alice's knowledge.
    profile = profile_actions(
        machine.initialize(authority), authority, jnp.asarray([[23]]),
        jnp.asarray([[True]]), machine.topology,
    )
    good_touch = int(rule_hierarchy.RuleKind.GOOD_TOUCH)
    assert profile.result.follows.tolist() == [[follows]]
    assert profile.result.violations.tolist() == [[not follows]]
    assert bool(profile.evidence.rule_follows[0, 0, good_touch]) is follows
    assert bool(profile.evidence.rule_violations[0, 0, good_touch]) is not follows
    assert profile.result.capacity_overflow.tolist() == [[False]]


@pytest.mark.jax
def test_independent_two_save_survives_a_bad_finesse_alternative() -> None:
    """Save Emily's chop R2 without accepting its unsafe R1 finesse."""
    # Alice's possible promised R1 blocks the connection used by the red clue.
    machine, authority = _giver_one_boundary(True, (0, 5))
    profile = profile_actions(
        machine.initialize(authority), authority, jnp.asarray([[44]]),
        jnp.asarray([[True]]), machine.topology,
    )

    # A rank-two clue independently saves the same focus without promising R1.
    good_touch = int(rule_hierarchy.RuleKind.GOOD_TOUCH)
    assert profile.result.follows.tolist() == [[True]]
    assert profile.result.violations.tolist() == [[False]]
    assert bool(profile.evidence.rule_follows[0, 0, good_touch])
    assert not bool(profile.evidence.rule_violations[0, 0, good_touch])
    assert int(profile.evidence.meaning_identities.two_save[0, 0]) & (1 << 1)
    assert not (int(profile.evidence.meaning_identities.delayed_play[0, 0]) & (1 << 1))
    assert profile.result.capacity_overflow.tolist() == [[False]]


@pytest.mark.jax
@pytest.mark.parametrize(
    "identities, follows", [((13, 18), False), ((18,), True)],
    ids=["protected-possible-green", "protected-white"],
)
def test_later_finesse_checks_the_givers_existing_protected_card(
    identities: tuple[int, ...], follows: bool,
) -> None:
    """Check the new G4 after independently established G2 and G3 suppliers.

    Args:
        identities: Identities Alice considers possible for her clued four.
        follows: Whether her existing promise permits a new useful G4.
    """
    # The earlier green suppliers cannot justify duplicating Alice's clued four.
    machine, authority, state, clue, _ = established_chain_boundary(missing_rank=4)
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 0, 0].set(
            semantic_test_fixtures.card(18)
        ),
        card_knowledge=authority.card_knowledge.at[0, 0, 0].set(
            jnp.isin(jnp.arange(25), jnp.asarray(identities)).astype(jnp.float32)
        ),
        ranks_revealed=authority.ranks_revealed.at[0, 0, 0, 3].set(1),
    )
    hands = jnp.argmax(authority.player_hands[0].reshape(5, 4, 25), axis=-1)
    authority = complete_deck(
        authority, {seat: tuple(hand) for seat, hand in enumerate(hands.tolist())}
    )

    # Emily's off-chop G5 needs the complete connection, including its last stage.
    profile = profile_actions(
        state, authority, jnp.asarray([[clue]]), jnp.asarray([[True]]),
        machine.topology,
    )
    good_touch = int(rule_hierarchy.RuleKind.GOOD_TOUCH)
    assert profile.result.follows.tolist() == [[follows]]
    assert profile.result.violations.tolist() == [[not follows]]
    assert bool(profile.evidence.rule_follows[0, 0, good_touch]) is follows
    assert bool(profile.evidence.rule_violations[0, 0, good_touch]) is not follows
    assert profile.result.capacity_overflow.tolist() == [[False]]


@pytest.mark.jax
def test_literal_side_touch_cannot_duplicate_the_new_finesse() -> None:
    """Reject a clue promising distinct R1 cards directly and through a finesse."""
    # Emily's newest touched card is R2, with an older R1 receiving a side touch.
    machine, authority, _ = three_responder_boundary(bob_has_red=False)
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 4].set(
            jax.nn.one_hot(jnp.asarray([6, 0, 23, 1]), 25).reshape(4, 5, 5)
        )
    )
    hands = jnp.argmax(authority.player_hands[0].reshape(5, 4, 25), axis=-1)
    authority = complete_deck(
        authority, {seat: tuple(hand) for seat, hand in enumerate(hands.tolist())}
    )

    # A valid R2 focus cannot excuse promising both its side card and a connector.
    profile = profile_actions(
        machine.initialize(authority), authority, jnp.asarray([[23]]),
        jnp.asarray([[True]]), machine.topology,
    )
    good_touch = int(rule_hierarchy.RuleKind.GOOD_TOUCH)
    assert profile.result.follows.tolist() == [[False]]
    assert profile.result.violations.tolist() == [[True]]
    assert not bool(profile.evidence.rule_follows[0, 0, good_touch])
    assert bool(profile.evidence.rule_violations[0, 0, good_touch])
    assert profile.result.capacity_overflow.tolist() == [[False]]


@pytest.mark.jax
def test_visible_protected_connector_is_reused_without_a_new_finesse() -> None:
    """Reuse Donald's clued R1 instead of promising another R1 through finesse."""
    # Donald's useful one already supplies the prerequisite for Emily's red two.
    machine, authority, _ = three_responder_boundary(bob_has_red=False)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 3, 3].set(
            (jnp.arange(25) % 5 == 0).astype(jnp.float32)
        ),
        ranks_revealed=authority.ranks_revealed.at[0, 3, 3, 0].set(1),
    )

    # The clue can reuse that protected card without recruiting Cathy's other R1.
    profile = profile_actions(
        machine.initialize(authority), authority, jnp.asarray([[23]]),
        jnp.asarray([[True]]), machine.topology,
    )
    good_touch = int(rule_hierarchy.RuleKind.GOOD_TOUCH)
    assert profile.result.follows.tolist() == [[True]]
    assert profile.result.violations.tolist() == [[False]]
    assert bool(profile.evidence.rule_follows[0, 0, good_touch])
    assert not bool(profile.evidence.rule_violations[0, 0, good_touch])
    assert not bool(profile.evidence.finesse_route[0, 0])
    assert bool(
        profile.evidence.direct_route[0, 0] | profile.evidence.prompt_route[0, 0]
    )
    assert profile.result.capacity_overflow.tolist() == [[False]]

"""Phase-independent H-Group semantic predicate tests."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group.canonical_semantics import (
    canonical_clue_identity_bits,
    canonical_gtp_duplicate_projection,
    canonical_hidden_source_finesse_uniqueness,
    canonical_successful_play_identity_outcome,
    canonical_two_save_visible_copy_dnf,
)
from obl.obl_train.conventions.h_group.contract import (
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
)


def test_correlated_duplicate_uses_outer_domain_instead_of_hidden_truth() -> None:
    """A source-visible outer-hidden card becomes an exact pair clause."""

    rank_one_mask = sum(1 << identity for identity in range(0, 25, 5))
    source_domains = jnp.zeros((MAX_CARDS,), dtype=jnp.uint32)
    source_domains = source_domains.at[0].set(jnp.uint32(1 << 0))
    source_domains = source_domains.at[10].set(jnp.uint32(rank_one_mask))
    outer_domains = source_domains
    card_in_hand = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)
    card_in_hand = card_in_hand.at[jnp.asarray((0, 10))].set(True)
    card_owner = jnp.full((MAX_CARDS,), -1, dtype=jnp.int8)
    card_owner = card_owner.at[0].set(0).at[10].set(2)
    gotten = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)
    gotten = gotten.at[jnp.asarray((0, 10))].set(True)
    newly_touched = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_).at[0].set(True)
    candidate_cards = jnp.full((MAX_HAND_SIZE,), -1, dtype=jnp.int8).at[0].set(0)
    outer_hand = jnp.full((MAX_HAND_SIZE,), -1, dtype=jnp.int8).at[0].set(10)

    projection = canonical_gtp_duplicate_projection(
        source_identity_domains=source_domains,
        outer_identity_domains=outer_domains,
        card_in_hand=card_in_hand,
        card_owner=card_owner,
        already_gotten_after_clue=gotten,
        newly_touched_by_card=newly_touched,
        candidate_card_ids=candidate_cards,
        outer_hand_card_ids=outer_hand,
        clue_identity_bits=canonical_clue_identity_bits(
            jnp.asarray(0, dtype=jnp.int8),
            jnp.asarray(False),
        ),
        giver=jnp.asarray(1, dtype=jnp.int8),
        outer_observer=jnp.asarray(2, dtype=jnp.int8),
    )

    assert int(projection.unary_identity_mask[0]) == 0
    assert int(jnp.sum(projection.correlated_valid)) == 1
    assert bool(projection.correlated_valid[0, 0, 0])
    assert int(projection.correlated_new_card_id[0, 0, 0]) == 0
    assert int(projection.correlated_gotten_card_id[0, 0, 0]) == 10
    assert int(projection.correlated_identity_mask[0, 0, 0]) == 1 << 0


def test_givers_hidden_possible_duplicate_is_unary_outer_independent() -> None:
    """Outer-visible physical truth cannot replace the giver's uncertainty."""

    source_domains = jnp.zeros((MAX_CARDS,), dtype=jnp.uint32)
    source_domains = source_domains.at[0].set(jnp.uint32(1 << 0))
    source_domains = source_domains.at[5].set(jnp.uint32((1 << 0) | (1 << 5)))
    outer_domains = source_domains.at[5].set(jnp.uint32(1 << 5))
    card_in_hand = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)
    card_in_hand = card_in_hand.at[jnp.asarray((0, 5))].set(True)
    card_owner = jnp.full((MAX_CARDS,), -1, dtype=jnp.int8)
    card_owner = card_owner.at[0].set(0).at[5].set(1)
    gotten = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)
    gotten = gotten.at[jnp.asarray((0, 5))].set(True)
    newly_touched = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_).at[0].set(True)
    candidate_cards = jnp.full((MAX_HAND_SIZE,), -1, dtype=jnp.int8).at[0].set(0)
    outer_hand = jnp.full((MAX_HAND_SIZE,), -1, dtype=jnp.int8).at[0].set(10)

    projection = canonical_gtp_duplicate_projection(
        source_identity_domains=source_domains,
        outer_identity_domains=outer_domains,
        card_in_hand=card_in_hand,
        card_owner=card_owner,
        already_gotten_after_clue=gotten,
        newly_touched_by_card=newly_touched,
        candidate_card_ids=candidate_cards,
        outer_hand_card_ids=outer_hand,
        clue_identity_bits=canonical_clue_identity_bits(
            jnp.asarray(0, dtype=jnp.int8),
            jnp.asarray(False),
        ),
        giver=jnp.asarray(1, dtype=jnp.int8),
        outer_observer=jnp.asarray(2, dtype=jnp.int8),
    )

    assert int(projection.unary_identity_mask[0]) & (1 << 0)
    assert not bool(jnp.any(projection.correlated_valid))


@pytest.mark.parametrize(
    ("successful_play", "candidate_domain", "proved_match", "proved_nonmatch"),
    (
        pytest.param(True, 1 << 3, True, False, id="matching-singleton"),
        pytest.param(True, 1 << 4, False, True, id="disjoint-singleton"),
        pytest.param(True, (1 << 3) | (1 << 4), False, False, id="overlap"),
        pytest.param(True, 0, False, False, id="empty-domain"),
        pytest.param(False, 1 << 3, False, False, id="unsuccessful-play"),
    ),
)
def test_successful_play_identity_outcome_requires_proof(
    successful_play: bool,
    candidate_domain: int,
    proved_match: bool,
    proved_nonmatch: bool,
) -> None:
    """Only singleton-subset or disjoint public evidence resolves a play."""

    actual_match, actual_nonmatch = canonical_successful_play_identity_outcome(
        jnp.asarray(successful_play),
        jnp.asarray(candidate_domain, dtype=jnp.uint32),
        jnp.asarray(3, dtype=jnp.int16),
    )

    assert bool(actual_match) is proved_match
    assert bool(actual_nonmatch) is proved_nonmatch


def test_hidden_source_finesse_uniqueness_wraps_turn_order() -> None:
    """Each possible owner clause excludes every other intervening owner."""

    required_identity_mask = jnp.uint32(1 << 0)
    other_identity_mask = jnp.uint32(1 << 5)
    finesse_cards = jnp.asarray((10, 11, 12, 13, 14), dtype=jnp.int8)
    outer_domains = jnp.zeros((MAX_CARDS,), dtype=jnp.uint32)
    outer_domains = outer_domains.at[finesse_cards].set(other_identity_mask)
    outer_domains = outer_domains.at[14].set(required_identity_mask)
    blocked = jnp.zeros((MAX_PLAYERS,), dtype=jnp.bool_).at[1].set(True)

    projection = canonical_hidden_source_finesse_uniqueness(
        giver=jnp.asarray(3, dtype=jnp.int8),
        recipient=jnp.asarray(2, dtype=jnp.int8),
        num_players=jnp.asarray(5, dtype=jnp.int8),
        finesse_card_by_owner=finesse_cards,
        blocked_owner_mask=blocked,
        required_identity_mask=required_identity_mask,
        prompt_candidate_exists=jnp.asarray(False),
        outer_identity_domains=outer_domains,
    )

    assert projection.eligible_owner_mask.tolist() == [True, False, False, False, True]
    assert projection.possible_owner_mask.tolist() == [False, False, False, False, True]
    assert projection.proven_owner_mask.tolist() == [False, False, False, False, True]
    assert projection.clauses.clause_valid.shape == (5,)
    assert projection.clauses.atom_valid.shape == (5, 20)
    # Clause 4 selects owner 4 and rejects the other eligible owner, seat 0.
    assert bool(projection.clauses.atom_is_match[4, 4])
    assert not bool(projection.clauses.atom_is_match[4, 0])
    assert int(projection.clauses.atom_card_id[4, 4]) == 14
    assert int(projection.clauses.atom_card_id[4, 0]) == 10


def test_hidden_source_finesse_excludes_padding_and_prompt_suppresses() -> None:
    """Blocked and padded seats never establish a Prompt-shadowed Finesse."""

    required_identity_mask = jnp.uint32(1 << 0)
    finesse_cards = jnp.asarray((10, 11, 12, 13, 14), dtype=jnp.int8)
    outer_domains = jnp.zeros((MAX_CARDS,), dtype=jnp.uint32)
    outer_domains = outer_domains.at[finesse_cards].set(required_identity_mask)
    blocked = jnp.zeros((MAX_PLAYERS,), dtype=jnp.bool_).at[1].set(True)

    projection = canonical_hidden_source_finesse_uniqueness(
        giver=jnp.asarray(3, dtype=jnp.int8),
        recipient=jnp.asarray(2, dtype=jnp.int8),
        num_players=jnp.asarray(4, dtype=jnp.int8),
        finesse_card_by_owner=finesse_cards,
        blocked_owner_mask=blocked,
        required_identity_mask=required_identity_mask,
        prompt_candidate_exists=jnp.asarray(True),
        outer_identity_domains=outer_domains,
    )

    # Turn order wraps through 0 and 1; seat 1 is blocked and seat 4 is padding.
    assert projection.eligible_owner_mask.tolist() == [True, False, False, False, False]
    assert not bool(jnp.any(projection.clauses.clause_valid))
    assert not bool(jnp.any(projection.possible_owner_mask))
    assert not bool(jnp.any(projection.proven_owner_mask))


@pytest.mark.parametrize(
    ("other_domain", "other_is_chop", "third_copy", "possible", "proven"),
    (
        pytest.param(1 << 6, False, False, True, True, id="focus-only"),
        pytest.param(1 << 1, False, False, False, False, id="off-chop-second"),
        pytest.param(1 << 1, True, False, True, True, id="chop-second"),
        pytest.param(1 << 1, True, True, False, False, id="three-copies"),
        pytest.param(
            (1 << 1) | (1 << 6),
            False,
            False,
            True,
            False,
            id="broad-outer-domain",
        ),
    ),
)
def test_two_save_visible_copy_dnf_is_exactly_one_or_double_chop(
    other_domain: int,
    other_is_chop: bool,
    third_copy: bool,
    possible: bool,
    proven: bool,
) -> None:
    """Signed clauses encode the ordinary and double-chop copy rules."""

    identity_mask = jnp.uint32(1 << 1)
    visible_cards = jnp.full((20,), -1, dtype=jnp.int8)
    visible_cards = visible_cards.at[:3].set(
        jnp.asarray((10, 11, 12), dtype=jnp.int8)
    )
    visible_is_chop = jnp.zeros((20,), dtype=jnp.bool_)
    visible_is_chop = visible_is_chop.at[0].set(True).at[1].set(other_is_chop)
    visible_is_chop = visible_is_chop.at[2].set(third_copy)
    outer_domains = jnp.zeros((MAX_CARDS,), dtype=jnp.uint32)
    outer_domains = outer_domains.at[10].set(identity_mask)
    outer_domains = outer_domains.at[11].set(jnp.uint32(other_domain))
    outer_domains = outer_domains.at[12].set(
        jnp.where(third_copy, identity_mask, jnp.uint32(1 << 11))
    )

    projection = canonical_two_save_visible_copy_dnf(
        focus_card_id=jnp.asarray(10, dtype=jnp.int8),
        identity_mask=identity_mask,
        giver_visible_card_ids=visible_cards,
        giver_visible_is_chop=visible_is_chop,
        outer_identity_domains=outer_domains,
    )

    assert projection.clauses.clause_valid.shape == (5,)
    assert projection.clauses.atom_valid.shape == (5, 20)
    assert bool(projection.possible) is possible
    assert bool(projection.proven) is proven
    # True polarity means MATCH; false polarity means EXCLUDE.
    assert bool(projection.clauses.atom_is_match[0, 0])
    assert not bool(projection.clauses.atom_is_match[0, 1])
    if other_is_chop:
        assert bool(projection.clauses.atom_is_match[1, 0])
        assert bool(projection.clauses.atom_is_match[1, 1])

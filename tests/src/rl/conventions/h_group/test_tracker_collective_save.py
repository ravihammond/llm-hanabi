"""Require original collective suppliers and readiness before excluding a Two Save."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import connection_rules, save_rules
from tests.src.rl.conventions.h_group import matching_oracle, record_support
from tests.src.rl.conventions.h_group.matching_test_support import (
    FIND_REQUIRED, FIND_SUPPORT,
)


_blockers = jax.jit(save_rules._two_blockers)


def _cohort_premises(case):
    """Declare original suppliers separately from a candidate clue's deductions.

    Args:
        case: All-ready, future, conditioned-only or target-dependent control.

    Returns:
        Actual connection Inputs, original ReadyFacts and unchanged Chop slots.
    """
    # These are declared component premises, not a claimed public history.
    # The original donor IDs 0/1 belong to the giver; target focus ID5 does not.
    state = record_support.prepared_state(3)
    future = case in ("future-candidates", "conditioned-only")
    target_dependent = case == "target-dependent"
    word, count = (5 if future else 33), (1 if target_dependent else 2)
    support = state.ready.support_masks.at[0, 0, 0, :count].set(word)
    good = state.ready.good_touch_masks.at[0, 0, 0, :count].set(word)
    required = 0 if target_dependent else (1 if future else 33)
    original = state.ready.replace(
        support_masks=support, good_touch_masks=good,
        required_masks=state.ready.required_masks.at[0, 0, 0].set(required))
    original = jax.tree.map(lambda value: value[:, :1], original)
    words = original.support_masks.reshape((1, 1, 15))
    cards = state.hand_card_ids.reshape((1, 1, 15))
    owners = jnp.repeat(jnp.arange(3), 5)[None, None]
    empty = jnp.zeros_like(words)
    flags = jnp.zeros(words.shape, jnp.bool_)
    scalar = jnp.zeros((1, 1), jnp.int32)
    ones = jnp.uint32(sum(1 << identity for identity in (0, 5, 10, 15, 20)))
    conditioned = words.at[..., :count].set(1) if case == "conditioned-only" else words
    candidate_required = original.required_masks.at[..., 0].set(1) if target_dependent else original.required_masks

    # Candidate-only identity or coverage cannot change the original response
    # permission. The copied original records keep those two facts separate.
    facts = connection_rules.Inputs(
        cards=cards, owners=owners, observer=scalar, giver=scalar,
        target=scalar + 1, kind=scalar + 1, focus=scalar + 5,
        domain=jnp.full((1, 1), (1 << 25) - 1, jnp.uint32),
        support=words, conditioned=conditioned, sources=words,
        conditioned_sources=conditioned, visible=empty,
        gotten=original.good_touch_masks.reshape(words.shape) != 0,
        good=original.good_touch_masks.reshape(words.shape),
        roles=original.role_masks.reshape((1, 1, 15, 6)),
        ready=original.ready_masks.reshape((1, 1, 15, 3)),
        conditions=flags,
        useful_copy_guaranteed=original.useful_copy_guaranteed.reshape(words.shape),
        restriction=jnp.full_like(words, (1 << 25) - 1),
        touched=flags, known_side=flags, duplicate=empty,
        required=candidate_required, playable=jnp.full((1, 1), ones),
        dead=jnp.zeros((1, 1), jnp.uint32), heights=jnp.zeros((1, 1, 5), jnp.int32),
        counts=jnp.zeros((1, 1, 25), jnp.int32))
    return facts, original, jnp.zeros((1, 3), jnp.int32)


@pytest.mark.jax
@pytest.mark.parametrize(
    ("case", "expected"), (("all-ready", 66), ("future-candidates", 0),
                            ("conditioned-only", 0), ("target-dependent", 0)))
def test_two_save_requires_original_ready_independent_collective_sources(case, expected):
    """Use a proved original playable cohort without borrowing hypothetical proof.

    Args:
        case: Independently specified original-readiness or conditional-proof control.
        expected: Exact R2/Y2 blocker word justified by the original premises.
    """
    # Sources: test_two_save_connections.py::test_collectively_known_ones_establish_delayed_play,
    # test_collectively_known_one_still_requires_ready_candidates; conditional
    # and target-dependent controls additionally protect original-query scope.
    facts, original, chops = _cohort_premises(case)
    assert facts.cards[0, 0, :2].tolist() == [0, 1]
    assert int(facts.cards[0, 0, int(facts.focus[0, 0])]) == 5
    assert not bool(jnp.any(facts.conditions))
    assert _blockers(facts, original, chops).tolist() == [[expected]]


@pytest.mark.jax
def test_unready_extra_collective_source_preserves_only_independent_yellow_blocker():
    """Let an uncertain R1/R3 contributor defeat only the red readiness proof."""
    # This additional declared original ID2 can supply R1, but cannot be played
    # under its complete R1/R3 domain. It supplies no possible Y1 counterexample.
    facts, original, chops = _cohort_premises("all-ready")
    original = original.replace(
        support_masks=original.support_masks.at[0, 0, 0, 2].set(5),
        good_touch_masks=original.good_touch_masks.at[0, 0, 0, 2].set(5))
    words = original.support_masks.reshape(facts.support.shape)
    good = original.good_touch_masks.reshape(facts.good.shape)
    facts = facts._replace(
        support=words, conditioned=words, sources=words,
        conditioned_sources=words, good=good, gotten=good != 0)
    assert int(facts.cards[0, 0, 2]) == 2
    assert int(facts.focus[0, 0]) == 5
    assert int(original.required_masks[0, 0, 0]) == 33
    assert _blockers(facts, original, chops).tolist() == [[64]]


@pytest.mark.jax
def test_collective_certificate_needs_an_occupied_original_owned_source():
    """Keep stale cached required bits from inventing a departed supplier."""
    # Cached words deliberately remain nonzero while both original suppliers
    # are absent. Real occupied membership is also necessary for a usable proof.
    facts, original, chops = _cohort_premises("all-ready")
    facts = facts._replace(cards=facts.cards.at[..., :2].set(-1))
    assert facts.cards[0, 0, :2].tolist() == [-1, -1]
    assert int(original.required_masks[0, 0, 0]) == 33
    assert original.good_touch_masks[0, 0, 0, :2].tolist() == [33, 33]
    assert _blockers(facts, original, chops).tolist() == [[0]]


@pytest.mark.jax
@pytest.mark.parametrize("both, required_word, saved_word", ((True, 33, 0), (False, 0, 66)),
                         ids=("both-originals-qualified", "only-first-qualified"))
def test_original_actor_cohort_is_consumed_by_the_two_save_rule(
    both, required_word, saved_word,
):
    """Feed the original ambiguous cohort certificate into actual Save admission.

    Args:
        both: Whether both original interchangeable cards are mandatory useful.
        required_word: Hand-worked original collective guarantee33 or0.
        saved_word: Both Two Saves66 survive only without that collective proof.
    """
    # The two raw33 cards share exactly one R1 and one Y1. Ordinary
    # matching keeps both arrangements; usefulness never invents a singleton.
    raw = jnp.asarray((33, 33), jnp.uint32)
    present, qualified = jnp.ones(2, jnp.bool_), jnp.asarray((True, both))
    counts = (1, 0, 0, 0, 0, 1) + (0,) * 19
    ordinary = FIND_SUPPORT(raw, present, jnp.asarray(counts, jnp.int32))
    oracle = matching_oracle.support((33, 33), (True, True), counts)
    assert oracle.feasible and oracle.masks == (33, 33)
    assert bool(ordinary.feasible) and ordinary.masks.tolist() == [33, 33]
    expected = matching_oracle.required((33, 33), (True, both))
    assert expected.feasible and expected.mask == required_word
    cohort = FIND_REQUIRED(raw, qualified, jnp.arange(2, dtype=jnp.int32),
                           jnp.zeros((2, 2), jnp.uint32))
    assert bool(cohort.feasible) and int(cohort.mask) == required_word

    # Introduce only the independently declared Chop focus needed by this
    # consumer. Its candidate identity cannot alter the old giver certificate.
    facts, original, chops = _cohort_premises("all-ready")
    original = original.replace(
        required_masks=original.required_masks.at[0, 0, 0].set(cohort.mask),
        good_touch_masks=original.good_touch_masks.at[0, 0, 0, 1].set(33 if both else 0))
    cards = jnp.full_like(facts.cards, -1).at[..., :2].set(jnp.asarray((0, 1)))
    cards = cards.at[..., 5].set(5)
    gotten = jnp.zeros_like(facts.gotten).at[..., :2].set(qualified)
    facts = facts._replace(cards=cards, gotten=gotten, required=original.required_masks,
                          good=original.good_touch_masks.reshape(facts.good.shape))
    clue = SimpleNamespace(kind=jnp.asarray([1], jnp.int32),
                           value=jnp.asarray([1], jnp.int32))
    remaining = jnp.asarray([(3, 2, 2, 2, 1) * 5], jnp.int32)
    remaining = remaining.at[0, [0, 5]].set(1)
    result = save_rules.build(jnp.asarray([[66]], jnp.uint32), clue,
                              facts, original, chops, remaining)
    assert result.masks.tolist() == [[saved_word]]
    assert result.pending_masks.tolist() == [[0]]
    assert original.support_masks[0, 0, 0, :2].tolist() == [33, 33]
    assert facts.cards[0, 0, :2].tolist() == [0, 1]

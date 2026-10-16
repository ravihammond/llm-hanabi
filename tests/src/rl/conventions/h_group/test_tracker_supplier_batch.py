"""Keep original giver guarantees separate in current prospective clue batches."""

import copy
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import authority, clue_rules
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import (
    clue_rule_test_support, established_supplier_test_support, scenario_support)


_plan_three = jax.jit(partial(clue_rules.analyze, topology=Topology.standard(3)))


@pytest.fixture(scope="module")
def original_supplier_boundaries():
    """Reuse a real established Two before supplying original unary controls.

    Returns:
        Known B2, disputed R2/B2, foreign-unselected and fresh inactive games.
    """
    # Seven genuine plays and the actual Rank2 teach Alice's original4. The
    # archive separately supplied its unary restriction; production must derive
    # both the known color guarantee and the disputed-color negative itself.
    base = established_supplier_test_support.rank_three_supplier_boundary(0)
    known, disputed = copy.copy(base), copy.copy(base)
    for game, word in ((known, 1 << 21), (disputed, (1 << 1) | (1 << 21))):
        established_supplier_test_support.declare_original_source_words(game, (4,), (word,))
        assert int(game.state.ready.support_masks[0, 0, 0, 1]) == word
        assert int(game.state.ready.good_touch_masks[0, 0, 0, 1]) == word
    assert int(known.state.ready.required_masks[0, 0, 0]) & (1 << 21)
    assert not int(disputed.state.ready.required_masks[0, 0, 0]) & ((1 << 1) | (1 << 21))

    # Foreign observer membership is an explicit component premise. Keep all
    # public clues, original routes and Alice's accepted source unchanged, then
    # let the actual producer recompute the foreign and actor facts separately.
    foreign = copy.copy(known)
    bank = known.state.clues
    foreign.state = known.state.replace(clues=bank.replace(
        accepted=bank.accepted.at[0, 1:].set(False)))
    established_supplier_test_support.declare_original_source_words(foreign, (4,), (1 << 21,))
    assert int(foreign.state.ready.role_masks[0, 0, 0, 1, 0]) == 1 << 21
    assert not bool(foreign.state.ready.role_masks[0, 1:, 0, 1].any())
    inactive = scenario_support.Scenario(3, {
        0: (0, 5, 10, 15, 20), 1: (2, 7, 12, 17, 22),
        2: (1, 6, 11, 16, 21)})
    assert not bool(inactive.state.clues.accepted.any())
    assert inactive.state.literal_masks[0, :15].tolist() == [33554431] * 15
    return known, disputed, foreign, inactive


def _join(values):
    """Keep matching original public records in their independent game order.

    Args:
        values: Matching current array trees with singleton game axes.

    Returns:
        Joined records without changing any owner, card or candidate coordinate.
    """
    # Batching changes only the leading axis; even unused original data remains.
    return jax.tree.map(lambda *fields: jnp.concatenate(fields), *values)


def _assert_equal(actual, expected):
    """Check every returned original array, including native observer records.

    Args:
        actual: Mixed or reordered current prospective output.
        expected: Independent singleton answers in the matching order.
    """
    # Preserve identities, source references, completeness and the four flags.
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for found, wanted in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert found.dtype == wanted.dtype
        np.testing.assert_array_equal(found, wanted)


def _rank_three_requests(games, enabled):
    """Decode the actual incoming Bob Rank3 before using either current consumer.

    Args:
        games: Genuine Alice boundaries with Bob's original7 still on Chop.
        enabled: Independent legal-request flags for those original games.

    Returns:
        Joined state, authority, canonical actions and original request gates.
    """
    # These are real cyclic Alice-to-Bob requests. The inactive lane has its
    # own fresh full hand and a physically legal Rank3, rather than another bank.
    state = _join(tuple(game.state for game in games))
    boundary = _join(tuple(game.authority for game in games))
    actions = jnp.full(len(games), 22, jnp.int32)
    legal = jnp.asarray(enabled, jnp.bool_)
    clue = authority.decode_clue(state, boundary, actions, legal, Topology.standard(3))
    assert clue.giver.tolist() == [0] * len(games)
    assert clue.target.tolist() == [1] * len(games)
    assert clue.kind.tolist() == [1] * len(games)
    assert clue.value.tolist() == [2] * len(games)
    return state, boundary, actions, legal


@pytest.mark.jax
def test_established_giver_keeps_its_guarantee_beside_foreign_and_inactive_clues(
        original_supplier_boundaries):
    """Keep the active guarantee through genuine foreign/inactive jobs.

    Args:
        original_supplier_boundaries: Produced sources and declared memberships.
    """
    # The contradictory excluded observer-route consumer controls remain in
    # test_tracker_clue_diagnostics's six foreign/inactive by role cases. Here
    # the actual semantic producer retains Alice's independent known B2 while
    # compatible foreign accepted/source membership changes and padding runs.
    known, _, foreign, inactive = original_supplier_boundaries
    games, enabled = (known, foreign, inactive), (True, True, False)
    arguments = _rank_three_requests(games, enabled)
    operation = clue_rule_test_support._inspect_operation(3)
    separate = tuple(operation(game.state, game.authority,
        arguments[2][lane:lane + 1], arguments[3][lane:lane + 1])
        for lane, game in enumerate(games))
    expected = _join(separate)
    result = operation(*arguments)
    _assert_equal(result, expected)
    moved = operation(*jax.tree.map(lambda field: field[::-1], arguments))
    _assert_equal(moved, jax.tree.map(lambda field: field[::-1], expected))
    verdict, diagnostic = result
    assert verdict.follows.tolist() == [True, True, False]
    assert verdict.violations.tolist() == [False] * 3
    assert verdict.capacity_overflow.tolist() == verdict.unresolved.tolist() == [False] * 3
    assert diagnostic.focus_card_ids.tolist() == [[7], [7], [-1]]
    assert diagnostic.meaning_identities[:, :2].tolist() == [[4224, 4194304]] * 2 + [[0, 0]]
    assert diagnostic.complete.tolist() == [True] * 3


@pytest.mark.jax
@pytest.mark.parametrize("first_enabled", (True, False), ids=("both-clues", "disabled-first"))
def test_prospective_clues_keep_known_and_disputed_original_sources_in_their_own_games(
        original_supplier_boundaries, first_enabled):
    """Keep the independent, reordered and disabled prospective meanings.

    Args:
        original_supplier_boundaries: Actual common board with known/disputed B2.
        first_enabled: Whether the first original prospective clue is requested.
    """
    # Independent direct Y3/G3 keeps both clues meaningful. Only the separately
    # known B2 justifies Blue3; a neighboring disputed R2/B2 cannot add or erase
    # that connection. Full native plans retain every own/foreign observer leaf.
    known, disputed, _, _ = original_supplier_boundaries
    games = (known, disputed)
    arguments = _rank_three_requests(games, (first_enabled, True))
    separate = tuple(_plan_three(game.state, game.authority,
        arguments[2][lane:lane + 1], arguments[3][lane:lane + 1])
        for lane, game in enumerate(games))
    expected = _join(separate)
    result = _plan_three(*arguments)
    _assert_equal(result, expected)
    moved = _plan_three(*jax.tree.map(lambda field: field[::-1], arguments))
    _assert_equal(moved, jax.tree.map(lambda field: field[::-1], expected))
    assert result.classification.follows.tolist() == [first_enabled, True]
    assert result.classification.violations.tolist() == [False, False]
    assert result.classification.capacity_overflow.tolist() == [False, False]
    assert result.classification.unresolved.tolist() == [False, False]
    assert result.play_routes.masks[:, 0].tolist() == [4198528 if first_enabled else 0, 4224]
    assert result.accepted[:, 0].tolist() == [first_enabled, True]
    assert result.focus_card_ids[:, 0].tolist() == [7 if first_enabled else -1, 7]
    if not first_enabled:
        assert not bool(result.play_routes.alive[0].any())
        assert not bool(result.save_routes.alive[0].any())

"""Keep local clue meanings on their original literal and requested coordinates."""

import copy

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import authority
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import catalogue_for


def _original_rank_one_candidate_boundary():
    """Reach Bob's direct R1 clue through one genuine incidental setup move.

    Returns:
        Actual Bob boundary with Alice's original R1 untouched and unmarked.
    """
    # The source's tiny R1/Y1 hands become full standard hands with unrelated
    # remaining cards. Bob can see Alice's R1, while his own hand stays hidden.
    # A legal Blue clue spends a token and advances Alpha's actual first turn;
    # it need not Follow and supplies no trusted R1 evidence for either player.
    scenario = scenario_support.Scenario(2, {
        0: (0, 6, 12, 18, 24), 1: (5, 8, 13, 17, 22)})
    selected = scenario.advance(14)
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]
    assert int(jnp.argmax(scenario.authority.cur_player_idx[0])) == 1
    assert int(scenario.authority.turn[0]) == 1
    assert scenario.state.hand_card_ids[0, 0].tolist() == [0, 1, 2, 3, 4]
    assert scenario.state.literal_masks[0, :5].tolist() == [33554431] * 5
    assert scenario.state.literal_positive[0, :5].tolist() == [False] * 5
    assert not bool(scenario.state.clues.accepted.any())

    # Both original requested clues are actually legal. The test may mask one
    # without changing that physical authority or manufacturing a legal move.
    _, _, legal = scenario_support._actor_inputs(scenario.authority, scenario.environment)
    assert bool(legal[10]) and bool(legal[15])
    return scenario


def _mixed_original_rank_one_boundaries():
    """Keep different actual givers, recipients and original clue banks.

    Returns:
        Bob's original R1 question beside Alice's fresh Y1 question.
    """
    # Reuse the earned Bob turn beside a fresh Alice deal. Its unrelated R4
    # keeps Yellow's sole original Y1 touch; the second game has no public clue
    # records and cannot borrow its neighbor's original bank.
    first = _original_rank_one_candidate_boundary()
    second = scenario_support.Scenario(2, {
        0: (0, 6, 12, 18, 24), 1: (5, 3, 13, 17, 22)})
    assert int(first.state.clues.count[0]) == 1
    assert int(second.state.clues.count[0]) == 0
    assert int(second.authority.cur_player_idx[0].argmax()) == 0
    return first, second


def _assert_same_array_tree(actual, expected):
    """Compare every public array, preserving its dtype as well as its value.

    Args:
        actual: Current public result or unchanged input records.
        expected: Independently evaluated records with the same tree structure.
    """
    # Keep completeness, diagnostics and retained state beside the four flags;
    # a coincidentally equal Follow answer cannot hide a neighboring mutation.
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for observed, reference in zip(jax.tree.leaves(actual),
                                   jax.tree.leaves(expected), strict=True):
        assert observed.dtype == reference.dtype
        np.testing.assert_array_equal(observed, reference)


def _assert_mixed_original_clue_geometry(games):
    """Read each original rank/color clue through the production decoder.

    Args:
        games: Actual Bob-to-Alice and Alice-to-Bob boundaries in that order.
    """
    # Absolute recipients and stable IDs survive even though both games use
    # the same cyclic Rank1 action. Their color words remain R1 and Y1.
    for lane, game in enumerate(games):
        target = lane
        for action, positive in ((15, 1082401), (10 + lane, 31 << (5 * lane))):
            clue = authority.decode_clue(game.state, game.authority,
                jnp.asarray((action,), jnp.int32), jnp.asarray((True,)),
                Topology.standard(2))
            assert clue.giver.tolist() == [1 - lane]
            assert clue.target.tolist() == [target]
            assert clue.recipient_card_ids.tolist() == [list(range(5 * lane, 5 * lane + 5))]
            assert clue.touched.tolist() == [[True, False, False, False, False]]
            literal = authority.condition_literals(game.state, clue)
            expected = [positive] + [33554431 ^ positive] * 4
            assert literal[0, 5 * lane:5 * lane + 5].tolist() == expected


def _assert_original_rank_and_color_literals(scenario, second_enabled):
    """Check actual positive and negative clue geometry without retaining it.

    Args:
        scenario: Genuine Bob turn with Alice's original R1 still unmarked.
        second_enabled: Whether the Red candidate participates in the request.
    """
    # The source's one-card recipient is expanded with four unrelated originals.
    # They receive only negative information; neither candidate changes the
    # original public ledger until a real selected clue occurs.
    expected = ((1082401, 32472030, 32472030, 32472030, 32472030),
                (31, 33554400, 33554400, 33554400, 33554400))
    for column, (action, enabled) in enumerate(((15, True), (10, second_enabled))):
        clue = authority.decode_clue(
            scenario.state, scenario.authority, jnp.asarray((action,), jnp.int32),
            jnp.asarray((enabled,), jnp.bool_), Topology.standard(2))
        assert clue.giver.tolist() == [1]
        assert clue.target.tolist() == [0]
        assert clue.recipient_card_ids.tolist() == [[0, 1, 2, 3, 4]]
        assert clue.touched.tolist() == [[enabled, False, False, False, False]]
        ledger = authority.condition_literals(scenario.state, clue)
        words = expected[column] if enabled else (33554431,) * 5
        assert ledger[0, :5].tolist() == list(words)


def _assert_original_requested_meanings(profile, second_enabled):
    """Keep direct R1, useful touch and value separate from disabled requests.

    Args:
        profile: Actual canonical inspection of the original physical boundary.
        second_enabled: Original independent gate on the color-clue column.
    """
    # Repeated Rank1 requests share the same accepted R1, while a disabled Red
    # request publishes no focus, useful touch, meaning or Minimum Value.
    actions = jnp.asarray((15, 10, 15), jnp.int32)
    enabled = [True, second_enabled, True]
    for name in ("direct_route", "good_touch", "focus_good_touch",
                 "play_meaning", "minimum_value"):
        assert getattr(profile.evidence, name)[0, actions].tolist() == enabled
    focus = [[0], [0 if second_enabled else -1], [0]]
    assert profile.evidence.focus_card_ids[0, actions].tolist() == focus
    meanings = profile.evidence.meaning_identities
    # Canonical meanings retain the recipient's possible colors. Seeing an
    # actual R1 certifies the giver's clue without identifying Alice's own One.
    assert meanings.immediate_play[0, actions].tolist() == [
        1082401, int(second_enabled), 1082401]
    for name in ("delayed_play", "five_save", "two_save", "critical_save"):
        assert getattr(meanings, name)[0, actions].tolist() == [0] * 3


@pytest.mark.jax
def test_mixed_rank_and_color_clues_keep_absolute_recipients_and_original_banks():
    """Keep the distinct original clue questions alone and reordered."""
    # Bob asks Alice about original0, while Alice asks Bob about original5.
    # The synthetic one-card IDs become these valid standard-hand IDs;
    # the rank/color distinctions and independently expected words stay exact.
    games = _mixed_original_rank_one_boundaries()
    inputs = tuple((game.state, game.authority, game.key) for game in games)
    frozen = jax.tree.map(lambda field: np.asarray(field).copy(), inputs)
    state, boundary = jax.tree.map(
        lambda *fields: jnp.concatenate(fields),
        *((game.state, game.authority) for game in games))
    mask = jnp.zeros((2, 21), jnp.bool_).at[:, 15].set(True)
    mask = mask.at[0, 10].set(True).at[1, 11].set(True)
    operation = catalogue_for(2)
    separate = tuple(operation(game.state, game.authority, mask[lane:lane + 1])
                     for lane, game in enumerate(games))
    expected = jax.tree.map(lambda *fields: jnp.concatenate(fields), *separate)
    mixed = operation(state, boundary, mask)
    _assert_same_array_tree(mixed, expected)
    reversed_result = operation(*jax.tree.map(lambda field: field[::-1],
                                              (state, boundary, mask)))
    _assert_same_array_tree(reversed_result, jax.tree.map(lambda field: field[::-1], expected))

    # Check the intended meanings independently of the equality comparison.
    # Seeing R1 or Y1 admits its clue while the recipient's Rank1 stays broad.
    assert mixed.result.follows.tolist() == mask.tolist()
    assert not bool(mixed.result.violations.any())
    assert not bool(mixed.result.capacity_overflow.any())
    assert not bool(mixed.result.unresolved.any())
    for lane in range(2):
        requested = jnp.asarray((15, 10 + lane), jnp.int32)
        assert mixed.evidence.focus_card_ids[lane, requested].tolist() == [[5 * lane]] * 2
        for name in ("direct_route", "good_touch", "focus_good_touch", "play_meaning", "minimum_value"):
            assert getattr(mixed.evidence, name)[lane, requested].tolist() == [True, True]
        meanings = mixed.evidence.meaning_identities
        assert meanings.immediate_play[lane, requested].tolist() == [1082401, 1 << (5 * lane)]
        for name in ("delayed_play", "five_save", "two_save", "critical_save"):
            assert getattr(meanings, name)[lane, requested].tolist() == [0, 0]
    _assert_mixed_original_clue_geometry(games)
    _assert_same_array_tree(inputs, frozen)


@pytest.mark.jax
def test_selected_distinct_recipient_clues_keep_their_own_verdicts_and_source_readers():
    """Keep the accepted and rejected original clues in their own lanes."""
    # Reuse the different givers, recipients and original banks. Bob's
    # direct Red clue earns R1 on Alice0; Alice's Blue clue cannot connect Bob9
    # B3 without independently established B1/B2, so it genuinely violates.
    games = tuple(copy.copy(game) for game in _mixed_original_rank_one_boundaries())
    state, before = jax.tree.map(lambda *fields: jnp.concatenate(fields),
        *((game.state, game.authority) for game in games))
    actions = (10, 14)
    ordinals = tuple(int(game.state.clues.count[0]) for game in games)
    previews = tuple(game.evaluate((action,)) for game, action in zip(games, actions, strict=True))
    updates = tuple(game.advance(action) for game, action in zip(games, actions, strict=True))
    for preview, update in zip(previews, updates, strict=True):
        for name in ("follows", "violations", "capacity_overflow", "unresolved"):
            np.testing.assert_array_equal(getattr(update, name), getattr(preview, name)[:, 0])
    after = jax.tree.map(lambda *fields: jnp.concatenate(fields),
                          *(game.authority for game in games))
    expected = jax.tree.map(lambda *fields: jnp.concatenate(fields), *updates)
    arguments = (state, before, after, jnp.asarray(actions, jnp.int32),
                 jnp.ones(2, jnp.bool_), jnp.zeros(2, jnp.bool_))
    mixed = games[0].operations.selected(*arguments)
    _assert_same_array_tree(mixed, expected)
    moved = games[0].operations.selected(*jax.tree.map(lambda field: field[::-1], arguments))
    _assert_same_array_tree(moved, jax.tree.map(lambda field: field[::-1], expected))
    assert mixed.follows.tolist() == [True, False]
    assert mixed.violations.tolist() == [False, True]
    assert mixed.capacity_overflow.tolist() == mixed.unresolved.tolist() == [False, False]

    # Read the actual retained producer outputs rather than an obsolete frozen
    # evidence schema. Their separate original ordinals keep each source local.
    bank = mixed.next_state.clues
    assert [int(bank.target[lane, group]) for lane, group in enumerate(ordinals)] == [0, 1]
    assert bank.focus_card_ids[0, :, ordinals[0]].tolist() == [0, 0]
    assert bank.play_routes.masks[0, :, ordinals[0]].tolist() == [1, 1]
    assert bank.accepted[0, :, ordinals[0]].tolist() == [True, True]
    assert bank.accepted[1, :, ordinals[1]].tolist() == [False, False]
    assert bank.play_routes.masks[1, :, ordinals[1]].tolist() == [0, 0]
    assert int(mixed.next_state.ready.good_touch_masks[0, 0, 0, 0]) == 1
    assert not bool(mixed.next_state.ready.good_touch_masks[1, :, 1, 4].any())
    original_inspections = tuple(game.inspect_cards() for game in games)
    inspection = games[0].operations.inspect_cards(mixed.next_state, after)
    _assert_same_array_tree(inspection, jax.tree.map(
        lambda *fields: jnp.concatenate(fields), *original_inspections))


@pytest.mark.jax
@pytest.mark.parametrize("second_enabled", (False, True), ids=("masked-red", "both-clues"))
def test_rank_and_color_requests_keep_original_literals_meanings_and_value(second_enabled):
    """Retain the same-recipient local clue behavior through real APIs.

    Args:
        second_enabled: Whether the original Red request is enabled beside Rank1.
    """
    # Both source functions supplied an actor-visible R1 and otherwise empty
    # clue evidence. A real setup move reaches Bob without editing an actor,
    # authority, tracker bank or result cache to manufacture that premise.
    scenario = _original_rank_one_candidate_boundary()
    assert int(np.argmax(np.asarray(scenario.authority.player_hands[0, 0, 0]))) == 0
    original = [np.asarray(value).copy() for value in
                jax.tree.leaves((scenario.state, scenario.authority, scenario.key))]
    actions = jnp.asarray(((15, 10, 15),), jnp.int32)
    legal = jnp.asarray(((True, second_enabled, True),), jnp.bool_)
    result = scenario.operations.evaluate(scenario.state, scenario.authority, actions, legal)
    mask = jnp.zeros((1, 21), jnp.bool_).at[0, 15].set(True)
    mask = mask.at[0, 10].set(second_enabled)
    profile = catalogue_for(2)(scenario.state, scenario.authority, mask)
    assert result.follows.tolist() == legal.tolist()
    assert result.violations.tolist() == [[False] * 3]
    assert result.capacity_overflow.tolist() == result.unresolved.tolist() == [[False] * 3]
    for actual, canonical in zip(jax.tree.leaves(result), jax.tree.leaves(profile.result), strict=True):
        np.testing.assert_array_equal(actual, canonical[:, actions[0]])

    # Every column also keeps its own singleton answer and survives a genuine
    # nontrivial request permutation; preview cannot admit or learn a clue.
    for column in range(3):
        single = scenario.operations.evaluate(scenario.state, scenario.authority,
            actions[:, column:column + 1], legal[:, column:column + 1])
        for actual, expected in zip(jax.tree.leaves(result), jax.tree.leaves(single), strict=True):
            np.testing.assert_array_equal(actual[:, column:column + 1], expected)
    order = jnp.asarray((2, 0, 1), jnp.int32)
    moved = scenario.operations.evaluate(scenario.state, scenario.authority,
                                          actions[:, order], legal[:, order])
    for actual, expected in zip(jax.tree.leaves(moved), jax.tree.leaves(result), strict=True):
        np.testing.assert_array_equal(actual, expected[:, order])
    _assert_original_rank_and_color_literals(scenario, second_enabled)
    _assert_original_requested_meanings(profile, second_enabled)
    for actual, expected in zip(jax.tree.leaves((scenario.state, scenario.authority, scenario.key)),
                                original, strict=True):
        np.testing.assert_array_equal(actual, expected)

    # Red is a separate, actually enabled selected request even when its earlier
    # preview column was masked. It supplies the exact native R1 producer;
    # Rank1 above independently retains every compatible recipient One color.
    assert scenario.evaluate((10,)).follows.tolist() == [[True]]
    ordinal = int(scenario.state.clues.count[0])
    selected = scenario.advance(10)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert bool(scenario.state.clues.accepted[0, 1, ordinal])
    assert int(scenario.state.clues.play_routes.masks[0, 1, ordinal]) == 1
    assert int(scenario.state.clues.touch_masks[0, 1, ordinal, 0]) == 1

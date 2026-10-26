"""Keep actual public phase transitions separate from convention compliance."""

import copy
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.src.rl.conventions.h_group import scenario_support


@lru_cache
def _unmarked_known_trash():
    """Learn an original dead R1 through negative public clues only.

    Returns:
        Actual Alice boundary with exact unclued R1 and both observers still early.
    """
    # Successful R1 and a failed Y3 establish the board without marking Alice's
    # surviving R1. Every later discard is clued or away from the current Chop.
    game = scenario_support.Scenario(
        2, {0: (0, 0, 6, 12, 18), 1: (7, 1, 7, 13, 19)},
        draws=(24, 20, 6, 12, 18, 9, 14, 16, 4))
    history = (5, 5, 10, 11, 1, 12, 1, 13, 1, 14, 1,
               16, 4, 17, 4, 18, 4, 19)
    for action in history:
        update = game.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
    original = int(game.state.hand_card_ids[0, 0, 0])
    assert original == 1
    assert game.authority.fireworks.sum(axis=-1).tolist() == [[1, 0, 0, 0, 0]]
    assert int(game.state.literal_masks[0, original]) == 1
    assert not bool(game.state.literal_positive[0, original])
    assert game.state.ready.support_masks[0, :, 0, 0].tolist() == [1, 1]
    assert game.state.early_game.tolist() == [[True, True]]
    assert int(jnp.argmax(game.authority.cur_player_idx[0])) == 0
    return game


def _phase_event_game(action, clued, overflow):
    """Keep the source's public event controls over genuinely earned card facts.

    Args:
        action: Original canonical selected action.
        clued: Supply the original positive-clue control when it is requested.
        overflow: Explicit original operational storage-failure premise.

    Returns:
        Independent holder with the original event and capacity premises.
    """
    # The unmarked dead original was learned by the preceding real history.
    # Positive R1 information is introduced by a real clue from Bob instead.
    game = (_live_chop_game() if action == 1 and not clued
            else copy.copy(_unmarked_known_trash()))
    if clued and action == 0:
        game.advance(10)
        game.advance(15)
        assert bool(game.state.literal_positive[0, 1])
    elif clued:
        original = int(game.state.hand_card_ids[0, 0, action])
        assert bool(game.state.literal_positive[0, original])
    # Token count and stored failure are explicit local event-contract premises.
    # They reveal no concealed card or convention answer.
    tokens = jnp.zeros_like(game.authority.info_tokens).at[0, 0].set(1)
    game.authority = game.authority.replace(info_tokens=tokens)
    game.state = game.state.replace(capacity_overflow=jnp.asarray([overflow]))
    return game


@pytest.mark.jax
def test_unmarked_known_trash_discard_preserves_each_observers_early_phase():
    """Discard the original dead R1 without manufacturing a nonexpendable Chop."""
    # This fixture retains accepted movement and original-slot geometry; its old
    # unconditional Known Trash phase flip is explicitly retired in the catalogue.
    game = _phase_event_game(0, False, False)
    preview = game.evaluate((0,))
    assert preview.follows.tolist() == [[True]]
    assert preview.violations.tolist() == [[False]]
    result = game.advance(0)
    assert result.follows.tolist() == [True]
    assert result.violations.tolist() == [False]
    assert result.next_state.early_game.tolist() == [[True, True]]
    assert int(result.next_state.revealed_identities[0, 1]) == 0
    assert int(result.next_state.hand_card_ids[0, 0, 0]) != 1


@pytest.mark.jax
@pytest.mark.parametrize(
    "action,clued,accepted,overflow",
    ((1, False, True, False), (0, True, True, False),
     (1, True, True, False), (0, False, False, False),
     (5, False, True, False), (10, False, True, False),
     (0, False, True, True)),
    ids=("off-chop", "clued-trash", "clued-useful", "rejected",
         "misplay", "clue", "overflow"))
def test_original_public_events_preserve_each_observers_nonexpendable_chop_rule(
        action, clued, accepted, overflow):
    """Retain all seven original events under the approved current phase rule.

    Args:
        action: Original discard, play or clue action.
        clued: Original positive-information control.
        accepted: Original authority legality, independent of convention Follow.
        overflow: Original stored capacity-failure control.
    """
    # The global phase flips were retired by the approved catalogue.
    # Known Trash and off-Chop discards cannot end the current observer's phase.
    game = _phase_event_game(action, clued, overflow)
    before = game.authority
    if accepted:
        result = game.advance(action)
    else:
        result = game.operations.selected(
            game.state, before, before, jnp.asarray([action], jnp.int32),
            jnp.asarray([False]), jnp.asarray([False]))
    assert result.next_state.early_game.tolist() == [[True, True]]
    assert result.capacity_overflow.tolist() == [accepted and overflow]
    if action == 0 and accepted and not overflow:
        assert result.follows.tolist() == [True]
        assert result.violations.tolist() == [False]
        assert result.next_state.hand_card_ids[0, 0, 0] != 1
        assert int(result.next_state.revealed_identities[0, 1]) == 0


def _live_chop_game():
    """Spend real tokens while keeping Alice's original R2 unmarked and unknown.

    Returns:
        Genuine Alice boundary with a nonexpendable original Chop.
    """
    # The Red clue touches Bob and the Green clue touches Alice's other card.
    # Neither positively marks original0, which remains Alice's literal Chop.
    game = scenario_support.Scenario(
        2, {0: (1, 6, 12, 18, 24), 1: (0, 5, 10, 15, 20)}, draws=(2,))
    for action in (10, 12):
        result = game.advance(action)
        assert result.capacity_overflow.tolist() == [False]
        assert result.unresolved.tolist() == [False]
    assert not bool(game.state.literal_positive[0, 0])
    assert game.state.early_game.tolist() == [[True, True]]
    return game


@pytest.mark.jax
def test_known_trash_and_live_chop_keep_independent_public_phase_transitions():
    """Keep original mixed-game discards and a genuinely ending Chop independent."""
    # This fixture keeps unmarked/clued Known Trash controls. A third actual live
    # Chop demonstrates a different phase result without the old global policy.
    games = (_phase_event_game(0, False, False),
             _phase_event_game(0, True, False), _live_chop_game())
    before = jax.tree.map(lambda *values: jnp.concatenate(values),
                          *(game.authority for game in games))
    state = jax.tree.map(lambda *values: jnp.concatenate(values),
                         *(game.state for game in games))
    independent = [game.advance(0) for game in games]
    after = jax.tree.map(lambda *values: jnp.concatenate(values),
                         *(game.authority for game in games))
    expected = jax.tree.map(lambda *values: jnp.concatenate(values), *independent)
    result = games[0].operations.selected(
        state, before, after, jnp.zeros(3, jnp.int32),
        jnp.ones(3, jnp.bool_), jnp.zeros(3, jnp.bool_))
    for found, wanted in zip(jax.tree.leaves(result), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(found, wanted)
    assert result.follows[:2].tolist() == [True, True]
    assert result.violations[:2].tolist() == [False, False]
    assert result.next_state.early_game.tolist() == [[True, True], [True, True], [False, False]]


@pytest.mark.jax
def test_reset_restores_every_observers_genuinely_ended_phase():
    """Replace an actual ended phase with the complete fresh public tracker."""
    # This fixture starts from a real legal nonexpendable Chop removal, which ends
    # each observer's phase even when that discard violates the clue priority.
    game = _live_chop_game()
    game.advance(0)
    assert game.state.early_game.tolist() == [[False, False]]
    fresh = scenario_support.Scenario(2, {0: (4, 9, 14, 19, 24)})
    result = game.operations.selected(
        game.state, game.authority, fresh.authority, jnp.asarray([0], jnp.int32),
        jnp.asarray([True]), jnp.asarray([True]))
    assert result.next_state.early_game.tolist() == [[True, True]]
    for found, wanted in zip(jax.tree.leaves(result.next_state),
                             jax.tree.leaves(fresh.state), strict=True):
        np.testing.assert_array_equal(found, wanted)


@pytest.mark.jax
@pytest.mark.parametrize("known_trash", (True, False), ids=("known-trash", "clued"))
def test_original_literal_discard_controls_keep_verdict_and_observer_phase(
        known_trash):
    """Keep the original accepted Trash and rejected clued-useful controls.

    Args:
        known_trash: Discard the genuinely known dead R1 instead of clued G3.
    """
    # This fixture distinguishes a permitted dead original from a marked card
    # whose identity does not grant discard permission. Both facts are earned
    # by public histories, and neither removal ends a nonexpendable Chop phase.
    game = (_phase_event_game(0, False, False) if known_trash
            else _live_chop_game())
    slot = 0 if known_trash else 2
    original = int(game.state.hand_card_ids[0, 0, slot])
    assert bool(game.state.literal_positive[0, original]) is (not known_trash)
    preview = game.evaluate((slot,))
    assert preview.follows.tolist() == [[known_trash]]
    assert preview.violations.tolist() == [[not known_trash]]
    result = game.advance(slot)
    assert result.follows.tolist() == [known_trash]
    assert result.violations.tolist() == [not known_trash]
    assert result.next_state.early_game.tolist() == [[True, True]]
    assert original not in result.next_state.hand_card_ids[0, 0].tolist()

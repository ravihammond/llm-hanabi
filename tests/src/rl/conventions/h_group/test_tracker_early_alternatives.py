"""Certify real Early Game alternatives before rejecting the original Chop."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.src.rl.conventions.h_group import early_game_test_support, scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import catalogue_for


@pytest.mark.jax
@pytest.mark.parametrize("clue_available", (False, True), ids=("no-token", "one-token"))
def test_original_protective_play_blocks_chop_only_when_actually_available(clue_available):
    """Retain the valuable protective Play and both public token controls.

    Args:
        clue_available: Whether the genuine Red clue is physically legal.
    """
    # The giver has no established play. Only Bob's real Red1 protective clue
    # can supply the independent alternative to Alice's original unmarked R4.
    game = early_game_test_support.protective_play_boundary(clue_available)
    before = game.state
    _, _, legal = scenario_support._actor_inputs(game.authority, game.environment)
    legal = legal.astype(jnp.bool_)
    assert bool(legal[10]) is clue_available
    assert before.early_game.tolist() == [[True, True]]
    assert not bool(before.literal_positive[0, 0])
    canonical = catalogue_for(2)(before, game.authority, legal[None])
    assert canonical.evidence.actions_available.tolist() == [clue_available]
    assert canonical.evidence.completeness.actions_available.tolist() == [True]
    assert canonical.evidence.early_game_active.tolist() == [True]
    if clue_available:
        for name in ("save_principle", "play_meaning", "minimum_value"):
            assert bool(getattr(canonical.evidence, name)[0, 10]), name

    # The narrow original request must find a clue elsewhere in the catalogue.
    # Its frozen verdict also survives the real discard's reveal and draw.
    preview = game.evaluate((0, 10))
    assert preview.follows.tolist() == [[not clue_available, clue_available]]
    assert preview.violations.tolist() == [[clue_available, False]]
    for narrow, full in zip(jax.tree.leaves(preview),
                            jax.tree.leaves(canonical.result), strict=True):
        np.testing.assert_array_equal(narrow, full[:, (0, 10)])
    selected = game.advance(0)
    for field in ("follows", "violations", "capacity_overflow", "unresolved"):
        np.testing.assert_array_equal(getattr(selected, field),
                                      getattr(preview, field)[:, 0])
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert game.state.hand_card_ids[0, 0].tolist() == [1, 2, 3, 4, 10]
    assert int(game.state.revealed_identities[0, 0]) == 3
    assert int(game.authority.num_cards_dealt[0]) == 11
    assert int(game.authority.info_tokens[0].sum()) == int(clue_available) + 1
    assert game.state.early_game.tolist() == [[False, False]]
    assert before.hand_card_ids[0, 0].tolist() == [0, 1, 2, 3, 4]
    assert before.early_game.tolist() == [[True, True]]


@pytest.mark.jax
def test_original_chop_events_keep_each_games_independent_clue_alternative():
    """Retain the one-token/no-token games through their real discards."""
    # The two original deals are identical. Only their declared public token
    # counts differ, so the useful protective clue belongs to the first game.
    games = [early_game_test_support.protective_play_boundary(value)
             for value in (True, False)]
    state = jax.tree.map(lambda *values: jnp.concatenate(values), *(game.state for game in games))
    before = jax.tree.map(lambda *values: jnp.concatenate(values), *(game.authority for game in games))
    original = [np.asarray(value).copy() for value in jax.tree.leaves((state, before))]
    legal = jnp.stack([scenario_support._actor_inputs(
        game.authority, game.environment)[2].astype(jnp.bool_) for game in games])
    report = catalogue_for(2)(state, before, legal)
    assert report.evidence.known_trash[:, 0].tolist() == [False, False]
    assert report.evidence.chop[:, 0].tolist() == [True, True]
    assert report.evidence.actions_available.tolist() == [True, False]
    assert report.evidence.completeness.actions_available.tolist() == [True, True]
    actions, enabled = jnp.zeros((2, 1), jnp.int32), jnp.ones((2, 1), jnp.bool_)
    preview = games[0].operations.evaluate(state, before, actions, enabled)
    assert preview.follows.tolist() == [[False], [True]]
    assert preview.violations.tolist() == [[True], [False]]
    assert preview.capacity_overflow.tolist() == preview.unresolved.tolist() == [[False], [False]]
    for narrow, canonical in zip(jax.tree.leaves(preview),
                                 jax.tree.leaves(report.result), strict=True):
        np.testing.assert_array_equal(narrow[:, 0], canonical[:, 0])

    # Both legal public removals happen even though only one follows Early
    # Game. Their real after-authorities then enter the same selected consumer.
    independent = [game.advance(0) for game in games]
    after = jax.tree.map(lambda *values: jnp.concatenate(values), *(game.authority for game in games))
    selected = games[0].operations.selected(
        state, before, after, actions[:, 0], enabled[:, 0], jnp.zeros(2, jnp.bool_))
    expected = jax.tree.map(lambda *values: jnp.concatenate(values), *independent)
    for found, wanted in zip(jax.tree.leaves(selected), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(found, wanted)
    for field in ("follows", "violations", "capacity_overflow", "unresolved"):
        np.testing.assert_array_equal(getattr(selected, field), getattr(preview, field)[:, 0])
    assert (after.info_tokens.sum(-1) - before.info_tokens.sum(-1)).tolist() == [1, 1]
    assert after.num_cards_dealt.tolist() == [11, 11]
    assert selected.next_state.revealed_identities[:, 0].tolist() == [3, 3]
    assert selected.next_state.hand_card_ids[:, 0].tolist() == [[1, 2, 3, 4, 10]] * 2
    assert selected.next_state.early_game.tolist() == [[False, False], [False, False]]
    for saved, current in zip(original, jax.tree.leaves((state, before)), strict=True):
        np.testing.assert_array_equal(saved, current)

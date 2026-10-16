"""Read each selected event from its actual carried public boundary."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import catalogue_for


def _original_uncertain_one_boundary():
    """Arrange the real deal and declared original rank-one clue.

    Returns:
        Alice's actual turn with all five Ones still possible on original0.
    """
    # The archive supplied this rank-only literal premise before its first
    # event. Keep it explicit instead of supplying a prepared semantic answer.
    game = scenario_support.Scenario(3, {
        0: (0, 6, 12, 18, 24), 1: (1, 7, 13, 19, 20),
        2: (2, 8, 14, 15, 21)})
    ones = jnp.arange(25, dtype=jnp.int32) % 5 == 0
    public = game.authority
    game.authority = public.replace(
        card_knowledge=public.card_knowledge.at[0, 0, 0].set(
            ones.astype(public.card_knowledge.dtype)),
        ranks_revealed=public.ranks_revealed.at[0, 0, 0, 0].set(1))
    game.state = game.operations.initialize(game.authority)
    return game


def _assert_selected_agrees_with_preview(game, action):
    """Advance one real event while retaining its original frozen verdict.

    Args:
        game: Actual authority and returned tracker before the public event.
        action: Physically legal canonical action for the current actor.
    """
    # The real environment advances only after the read-only original preview.
    preview = game.evaluate((action,))
    selected = game.advance(action)
    for field in ("follows", "violations", "capacity_overflow", "unresolved"):
        np.testing.assert_array_equal(getattr(selected, field),
                                      getattr(preview, field)[:, 0])
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]


@pytest.mark.jax
def test_original_selected_play_and_next_clue_use_the_new_card_boundary():
    """Retain the actual replacement and next-clue5/20 chronology."""
    # All five initial possibilities are immediately playable. The real Red1
    # reveal then changes public copies, registry and the next actor together.
    game = _original_uncertain_one_boundary()
    before = game.state
    dealt = int(game.authority.num_cards_dealt[0])
    assert dealt == 15
    assert int(before.literal_masks[0, 0]) == 1082401
    assert int(before.ready.support_masks[0, 0, 0, 0]) == 1082401
    assert game.evaluate((5,)).follows.tolist() == [[True]]
    _assert_selected_agrees_with_preview(game, 5)
    assert int(game.authority.num_cards_dealt[0]) == dealt + 1
    assert game.authority.fireworks.sum(-1).tolist() == [[1, 0, 0, 0, 0]]
    assert game.state.hand_card_ids[0, 0].tolist() == [1, 2, 3, 4, dealt]
    assert not bool((game.state.hand_card_ids == 0).any())
    assert int(game.state.revealed_identities[0, 0]) == 0
    assert int(game.state.literal_masks[0, dealt]) == (1 << 25) - 1
    assert not bool(game.state.literal_positive[0, dealt])

    # Bob's genuine Rank1 clue to Cathy must carry that new registry. It draws
    # nothing, keeps the fresh Alice original and cannot restore departed0.
    after_play = game.state
    original_hands = np.asarray(after_play.hand_card_ids).copy()
    _assert_selected_agrees_with_preview(game, 20)
    assert int(game.authority.num_cards_dealt[0]) == dealt + 1
    np.testing.assert_array_equal(game.state.hand_card_ids, original_hands)
    assert int(game.state.literal_masks[0, 13]) == 1082401
    assert bool(game.state.literal_positive[0, 13])
    assert int(game.state.revealed_identities[0, 0]) == 0
    assert not bool((game.state.hand_card_ids == 0).any())
    assert before.hand_card_ids[0, 0].tolist() == [0, 1, 2, 3, 4]
    np.testing.assert_array_equal(after_play.hand_card_ids, original_hands)


def _assert_original_boundary_facts(actual, expected):
    """Compare the original public facts independently of the requested action.

    Args:
        actual: Canonical profile admitting one requested play or clue.
        expected: Canonical profile of the same original public boundary.
    """
    # Availability is an action question. Original card knowledge, response
    # duties and their completion instead belong to the unchanged boundary.
    names = ("card_note_masks", "ready_masks", "conditional_finesses",
             "observed_finesse_masks", "required_finesse_card_ids")
    for name in names:
        for found, wanted in zip(jax.tree.leaves(getattr(actual.evidence, name)),
                                 jax.tree.leaves(getattr(expected.evidence, name)), strict=True):
            np.testing.assert_array_equal(found, wanted, err_msg=name)
    for found, wanted in zip(jax.tree.leaves(actual.evidence.completeness.boundary),
                             jax.tree.leaves(expected.evidence.completeness.boundary), strict=True):
        np.testing.assert_array_equal(found, wanted)


@pytest.mark.jax
@pytest.mark.parametrize("initial", (True, False), ids=("original", "retained"))
def test_original_boundary_facts_do_not_depend_on_a_play_or_clue_request(initial):
    """Retain the original and later retained play/clue controls.

    Args:
        initial: Keep the declared initial One, or earn later records by real clues.
    """
    # The old extra guard rows are retired. Three real public clues provide the
    # retained control while keeping Alice's original0 and rank-one literal.
    game = _original_uncertain_one_boundary()
    if not initial:
        for action in (10, 20, 20):
            _assert_selected_agrees_with_preview(game, action)
        assert bool(game.state.clues.accepted.any())
    assert int(game.state.hand_card_ids[0, 0, 0]) == 0
    assert int(game.state.literal_masks[0, 0]) == 1082401
    assert int(game.authority.cur_player_idx[0].argmax()) == 0
    original = [np.asarray(value).copy()
                for value in jax.tree.leaves((game.state, game.authority))]
    _, _, legal = scenario_support._actor_inputs(game.authority, game.environment)
    legal = legal.astype(jnp.bool_)
    profile = catalogue_for(3)
    baseline = profile(game.state, game.authority, legal[None])
    mixed = game.evaluate((10, 5))

    # Each actual requested action receives its own original legality. Neither
    # action-specific preparation may change the source boundary's card facts.
    for column, action in enumerate((10, 5)):
        assert bool(legal[action])
        mask = jnp.zeros_like(legal).at[action].set(True)
        selected = profile(game.state, game.authority, mask[None])
        _assert_original_boundary_facts(selected, baseline)
        narrow = game.evaluate((action,))
        for together, alone, canonical in zip(jax.tree.leaves(mixed),
                jax.tree.leaves(narrow), jax.tree.leaves(selected.result), strict=True):
            np.testing.assert_array_equal(together[:, column], alone[:, 0])
            np.testing.assert_array_equal(canonical[:, action], alone[:, 0])
    for before, after in zip(original,
            jax.tree.leaves((game.state, game.authority)), strict=True):
        np.testing.assert_array_equal(before, after)

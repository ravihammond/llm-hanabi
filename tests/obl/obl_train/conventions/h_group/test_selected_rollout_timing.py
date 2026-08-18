"""Complete compiled Selected Rollout Timing behavior."""

from dataclasses import replace

import jax
import numpy as np
import pytest

from obl.obl_train.conventions.h_group.profiler.corpus import (
    load_preset_game_corpus,
)
from obl.obl_train.conventions.h_group.profiler.selected_rollout import (
    execute_corpus_prefix,
)


@pytest.fixture(scope="module")
def corpus():
    """Load the validated immutable corpus once for complete-call tests."""

    return load_preset_game_corpus()


@pytest.fixture(scope="module")
def two_game_result(corpus):
    """Execute the smallest real heterogeneous corpus prefix once."""

    return execute_corpus_prefix(2, hsm_enabled=False, corpus=corpus)


def test_two_game_prefix_direct_resets_at_requested_width(two_game_result) -> None:
    """One heterogeneous call owns exactly Game Indexes and Game Seeds zero and one."""

    result = two_game_result

    assert result.batch_width == 2
    assert result.game_indexes.tolist() == [0, 1]
    assert result.game_seeds.tolist() == [0, 1]
    assert result.action_counts.tolist() == [53, 51]
    assert result.retained_action_ids.shape == (2, 72)
    assert all(
        leaf.shape[0] == 2
        for leaf in jax.tree_util.tree_leaves((result.authority_state, result.hsm_lane))
    )
    assert result.generation_ids.tolist() == [1, 2]
    np.testing.assert_array_equal(
        result.authority_state.seat_order,
        np.asarray([[2, 3, 1, 0, 4], [0, 1, 4, 3, 2]]),
    )
    assert result.authority_terminal.tolist() == [True, True]
    assert result.archive_terminal.tolist() == [True, True]


def test_heterogeneous_prefix_retains_terminal_actions_and_facts(
    two_game_result,
    corpus,
) -> None:
    """Short lanes freeze only after their final classified transition is retained."""

    result = two_game_result

    assert result.active_masks[:51].all()
    assert result.active_masks[51:53].tolist() == [[True, False], [True, False]]
    assert not result.active_masks[53:].any()
    assert result.terminal_turns.tolist() == [52, 50]
    assert result.classified[[0, 1], result.terminal_turns].tolist() == [True, True]
    assert result.retained_action_ids[[0, 1], result.terminal_turns].tolist() == [0, 4]
    assert (result.retained_action_ids[0, 53:] == -1).all()
    assert (result.retained_action_ids[1, 51:] == -1).all()
    for lane, count in enumerate((53, 51)):
        np.testing.assert_array_equal(
            result.hsm_lane.archive.transition_action_id[lane, :count],
            corpus.games[lane].canonical_action_ids,
        )
    assert result.transition_counts.tolist() == [53, 51]
    assert result.authority_turn_counts.tolist() == [53, 51]
    assert result.inactive_carry_unchanged.tolist() == [True, True]
    assert result.raw_jaxmarl_score.tolist() == [23, 22]
    assert result.physical_fireworks_score.tolist() == [23, 22]
    assert result.firework_heights.tolist() == [[5, 5, 3, 5, 5], [2, 5, 5, 5, 5]]
    assert result.information_tokens.tolist() == [4, 1]
    assert result.life_tokens.tolist() == [3, 3]
    assert result.remaining_deck_count.tolist() == [0, 0]
    assert result.raw_last_round_count.tolist() == [6, 6]
    assert result.life_exhausted.tolist() == [False, False]
    assert result.fireworks_complete.tolist() == [False, False]
    assert result.deck_exhausted.tolist() == [True, True]
    assert result.archive_life_exhausted.tolist() == [False, False]
    assert result.archive_fireworks_complete.tolist() == [False, False]
    assert result.archive_deck_exhausted.tolist() == [True, True]
    assert not (result.follows & result.violates).any()


@pytest.mark.parametrize(
    "mutation",
    (
        "missing",
        "illegal",
        "nonterminal_final",
        "early_terminal_with_trailing",
        "coordinate",
        "deck_layout",
        "actor_layout",
        "replay_count",
        "terminal_fact",
    ),
)
def test_divergent_history_rejects_complete_invocation(corpus, mutation: str) -> None:
    """No invalid lane can produce a partial successful rollout result."""

    game = corpus.games[0]
    actions = game.canonical_action_ids
    facts = game.terminal_facts
    if mutation == "missing":
        game = replace(game, canonical_action_ids=())
    elif mutation == "illegal":
        game = replace(game, canonical_action_ids=(0, *actions[1:]))
    elif mutation == "nonterminal_final":
        game = replace(game, canonical_action_ids=actions[:-1])
    elif mutation == "early_terminal_with_trailing":
        game = replace(game, canonical_action_ids=(*actions, 0))
    elif mutation == "coordinate":
        game = replace(game, game_seed=9)
    elif mutation == "deck_layout":
        game = replace(
            game,
            deck_order=(game.deck_order[1], game.deck_order[0], *game.deck_order[2:]),
        )
    elif mutation == "actor_layout":
        game = replace(game, seat_order=tuple(reversed(game.seat_order)))
    elif mutation == "replay_count":
        game = replace(
            game,
            terminal_facts=replace(
                facts, canonical_transition_count=facts.canonical_transition_count + 1
            ),
        )
    else:
        game = replace(
            game,
            terminal_facts=replace(
                facts, physical_fireworks_score=facts.physical_fireworks_score + 1
            ),
        )
    divergent = replace(corpus, games=(game, *corpus.games[1:]))

    with pytest.raises(ValueError, match="Selected Rollout|Game Index"):
        execute_corpus_prefix(1, hsm_enabled=False, corpus=divergent)


@pytest.mark.parametrize("num_games", (False, 0, 11))
def test_invalid_prefix_count_rejects_before_execution(corpus, num_games) -> None:
    """Only integer corpus-prefix counts one through ten enter compilation."""

    with pytest.raises(ValueError, match="integer from 1 to 10"):
        execute_corpus_prefix(num_games, hsm_enabled=False, corpus=corpus)

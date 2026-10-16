"""Keep failed alternative searches separate from certified Early Game vetoes."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import action_diagnostics, discard_rules, hsm_types
from tests.src.rl.conventions.h_group import early_game_test_support, scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import catalogue_for


def _original_failed_alternative_pair(failure):
    """Keep the useful original Red clue with free and independently failed work.

    Args:
        failure: Current full clue ordinal or explicit unresolved input status.

    Returns:
        Independent genuine event holders with the same physical/public cards.
    """
    # The old arbitrary route allocator is gone. Declare only the current
    # original status premise; no prior accepted meanings or results are supplied.
    games = [early_game_test_support.protective_play_boundary(True) for _ in range(2)]
    failed = games[1].state
    if failure == "full-bank":
        failed = failed.replace(clues=failed.clues.replace(
            count=jnp.asarray([hsm_types.MAX_CLUES], jnp.int32)))
    else:
        failed = failed.replace(unresolved=jnp.asarray([True]))
    games[1].state = failed
    return games


def _assert_original_chop_geometry(state, before, report):
    """Keep positional Chop distinct from masked incomplete reason fields.

    Args:
        state: Both original independent card ledgers and calculation statuses.
        before: Matching original physical authorities before either discard.
        report: Canonical completed or explicitly incomplete action evidence.
    """
    # Both actors hold an unmarked original0 in the same first occupied slot.
    # A failed calculation masks diagnostic reasons; its False is no proof
    # that this unchanged geometric Chop moved or disappeared.
    assert before.cur_player_idx.argmax(-1).tolist() == [0, 0]
    assert state.hand_card_ids[:, 0, 0].tolist() == [0, 0]
    assert state.literal_positive[:, 0].tolist() == [False, False]
    facts = discard_rules.actor_facts(state, before)
    assert facts.chop.tolist() == [[True, False, False, False, False]] * 2
    column = action_diagnostics.ACTION_FACT_NAMES.index("chop")
    complete = report.evidence.completeness.facts[:, 0, column]
    assert complete.tolist() == [True, False]
    assert report.evidence.chop[complete, 0].tolist() == [True]
    assert not bool(report.evidence.chop[~complete, 0].any())


@pytest.mark.jax
@pytest.mark.parametrize("failure", ("full-bank", "unresolved"))
def test_original_failed_candidate_cannot_certify_an_early_chop_veto(failure):
    """Retain the independent failed and completed candidate boundaries.

    Args:
        failure: Current clue-capacity or operationally unresolved control.
    """
    # Both real Red1 clues are physically legal. Only the first game's current
    # computation can certify that clue as an alternative to its original Chop.
    games = _original_failed_alternative_pair(failure)
    state = jax.tree.map(lambda *values: jnp.concatenate(values), *(game.state for game in games))
    before = jax.tree.map(lambda *values: jnp.concatenate(values), *(game.authority for game in games))
    original = [np.asarray(value).copy() for value in jax.tree.leaves((state, before))]
    legal = jnp.stack([scenario_support._actor_inputs(
        game.authority, game.environment)[2].astype(jnp.bool_) for game in games])
    assert legal[:, 10].tolist() == [True, True]
    report = catalogue_for(2)(state, before, legal)
    assert report.evidence.actions_available.tolist() == [True, False]
    assert report.evidence.completeness.actions_available.tolist() == [True, False]
    _assert_original_chop_geometry(state, before, report)
    assert report.result.capacity_overflow[:, 10].tolist() == [False, failure == "full-bank"]
    assert report.result.unresolved[:, 10].tolist() == [False, failure == "unresolved"]
    actions, enabled = jnp.zeros((2, 1), jnp.int32), jnp.ones((2, 1), jnp.bool_)
    preview = games[0].operations.evaluate(state, before, actions, enabled)
    assert preview.follows.tolist() == [[False], [False]]
    assert preview.violations.tolist() == [[True], [False]]
    assert preview.capacity_overflow.tolist() == [[False], [False]]
    assert preview.unresolved.tolist() == [[False], [True]]
    for narrow, canonical in zip(jax.tree.leaves(preview),
                                 jax.tree.leaves(report.result), strict=True):
        np.testing.assert_array_equal(narrow[:, 0], canonical[:, 0])

    # Real discards still reveal and remove both original R4s. Failed evidence
    # produces neutrality, while each returned state follows its own real event.
    independent = [game.advance(0) for game in games]
    after = jax.tree.map(lambda *values: jnp.concatenate(values), *(game.authority for game in games))
    selected = games[0].operations.selected(
        state, before, after, actions[:, 0], enabled[:, 0], jnp.zeros(2, jnp.bool_))
    for field in ("follows", "violations", "capacity_overflow", "unresolved"):
        np.testing.assert_array_equal(getattr(selected, field), getattr(preview, field)[:, 0])
    expected = jax.tree.map(lambda *values: jnp.concatenate(values), *independent)
    for found, wanted in zip(jax.tree.leaves(selected), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(found, wanted)
    assert selected.next_state.hand_card_ids[:, 0].tolist() == [[1, 2, 3, 4, 10]] * 2
    assert selected.next_state.revealed_identities[:, 0].tolist() == [3, 3]
    assert not bool(selected.next_state.clues.accepted.any())
    for saved, current in zip(original, jax.tree.leaves((state, before)), strict=True):
        np.testing.assert_array_equal(saved, current)

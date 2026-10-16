"""Keep original observer meanings separate across real knowledge tile bounds."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import knowledge
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import observer_attribution_test_support as cases


_PREPARE = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(2)))


def _assert_same_projected_words(actual, expected):
    """Compare every actual compact native field, including failure status.

    Args:
        actual: Native preparation of the mixed or reordered game bank.
        expected: Independently prepared singleton facts in the required order.
    """
    # A stale role or crossed source can hide behind matching action verdicts.
    # Compare all compact owner/observer outputs rather than selected examples.
    for found, wanted in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(found, wanted)


@pytest.mark.jax
def test_original_observer_meanings_cross_game_tiles_without_hidden_face_leakage():
    """Retain the original membership and concealed-card invariance."""
    # Reuse the current original[2,6] source fixture. Only the first singleton
    # accepts its native group; no answer cache or public admission is supplied.
    original_case = cases.observation_case()
    absent = original_case._replace(bank=original_case.bank.replace(
        accepted=jnp.zeros_like(original_case.bank.accepted)))
    games = (cases.component_game(original_case), cases.component_game(absent))
    bank = jax.tree.map(lambda *values: jnp.concatenate(values), *(game.state for game in games))
    physical = jax.tree.map(lambda *values: jnp.concatenate(values), *(game.authority for game in games))
    assert bank.clues.accepted[:, 0, 0].tolist() == [True, False]
    assert bank.clues.play_routes.candidate_ids[:, 0, 0, 0, 0, :2].tolist() == [[2, 6]] * 2
    assert bank.ready.role_masks[:, 0, 1, 0, 0].tolist() == [2, 0]

    # Two-player preparation tiles32 complete games within128 numerical jobs.
    # The33rd real game enters a partial second tile with a different notebook
    # from its neighbor; every output must still match its own singleton.
    order = jnp.arange(33) % 2
    state, authority = jax.tree.map(lambda value: value[order], (bank, physical))
    original = [np.asarray(value).copy()
                for value in jax.tree.leaves((state, authority))]
    expected_ready = jax.tree.map(lambda value: value[order], bank.ready)
    actual = _PREPARE(state, authority)
    assert actual.unresolved.tolist() == [False] * 33
    _assert_same_projected_words(actual.ready, expected_ready)
    moved = jax.tree.map(lambda value: value[::-1], (state, authority))
    reordered = _PREPARE(*moved)
    _assert_same_projected_words(reordered, jax.tree.map(lambda value: value[::-1], actual))

    # Swapping Alice's real R2/R3 preserves every copy and literal premise.
    # Alice's own concealed faces cannot alter any of her modeled-owner facts,
    # even when the same evidence is processed in different worker tiles.
    swapped = cases.component_game(original_case, hidden_swap=True)
    changed = jax.tree.map(lambda value: jnp.repeat(value, 33, axis=0), swapped.authority)
    concealed = _PREPARE(state, changed)
    assert concealed.unresolved.tolist() == [False] * 33
    for found, wanted in zip(jax.tree.leaves(concealed.ready), jax.tree.leaves(actual.ready), strict=True):
        np.testing.assert_array_equal(found[:, 0], wanted[:, 0])
    for before, after in zip(original, jax.tree.leaves((state, authority)), strict=True):
        np.testing.assert_array_equal(before, after)

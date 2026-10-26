"""Freeze known-play verdicts before revealing and replacing their originals."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.src.rl.conventions.h_group import scenario_support


def _literal_known_play_boundary():
    """Establish an exact original R1 through actual rank and colour clues.

    Returns:
        Real two-player authority and tracker before Alice's known R1 play.
    """
    # The rank clues protect both original hands. Later colour information
    # identifies Alice's original R1 without assigning a private knowledge array.
    scenario = scenario_support.Scenario(
        2, {0: (0, 5, 10, 15, 20), 1: (1, 6, 11, 16, 21)}, draws=(2,))
    for action in (16, 15, 10, 10):
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
    assert int(scenario.state.literal_masks[0, 0]) == 1
    assert int(scenario.state.ready.support_masks[0, 0, 0, 0]) == 1
    return scenario


@pytest.mark.jax
def test_selected_known_play_freezes_verdict_and_replaces_only_original_id():
    """Carry a known R1 permission through its reveal and clean replacement."""

    scenario = _literal_known_play_boundary()
    original_ids = scenario.state.hand_card_ids[0, 0].tolist()
    assert original_ids == [0, 1, 2, 3, 4]
    before_turn = int(scenario.authority.turn[0])
    preview = scenario.evaluate((5,))
    assert preview.follows.tolist() == [[True]]
    assert preview.violations.tolist() == [[False]]

    # The canonical selected update judges the unchanged original boundary.
    # Public success then shifts the remaining originals and allocates ID10.
    selected = scenario.advance(5)
    for field in ("follows", "violations", "capacity_overflow", "unresolved"):
        np.testing.assert_array_equal(getattr(preview, field)[:, 0],
                                      getattr(selected, field))
    assert int(scenario.authority.turn[0]) == before_turn + 1
    assert scenario.state.hand_card_ids[0, 0].tolist() == [1, 2, 3, 4, 10]
    assert not np.any(np.asarray(scenario.state.hand_card_ids) == 0)
    assert int(scenario.state.revealed_identities[0, 0]) == 0
    assert int(scenario.authority.fireworks[0, 0].sum()) == 1

    # The real R3 draw has its own untouched literal ledger and no inherited
    # useful note, named obligation or response permission in any observer.
    assert int(np.argmax(scenario.authority.player_hands[0, 0, 4])) == 2
    assert not bool(scenario.state.literal_positive[0, 10])
    assert int(scenario.state.literal_masks[0, 10]) == (1 << 25) - 1
    assert not np.any(np.asarray(scenario.state.ready.role_masks[0, :, 0, 4]))
    assert not np.any(np.asarray(scenario.state.ready.ready_masks[0, :, 0, 4]))
    assert not np.any(np.asarray(scenario.state.ready.good_touch_masks[0, :, 0, 4]))
    assert not np.any(np.asarray(scenario.state.clues.play_routes.candidate_ids) == 10)


@pytest.mark.jax
def test_known_play_repeated_requests_preserve_disabled_column_and_state():
    """Return the same positive play twice while a disabled discard stays neutral."""

    scenario = _literal_known_play_boundary()
    originals = [np.asarray(value).copy()
                 for value in jax.tree.leaves((scenario.state, scenario.authority))]
    answer = scenario.operations.evaluate(
        scenario.state, scenario.authority, jnp.asarray([[5, 0, 5]], jnp.int32),
        jnp.asarray([[True, False, True]]))
    assert answer.follows.tolist() == [[True, False, True]]
    assert answer.violations.tolist() == [[False, False, False]]
    assert answer.capacity_overflow.tolist() == [[False, False, False]]
    assert answer.unresolved.tolist() == [[False, False, False]]

    # Sharing a calculation never turns inspection into an event or changes
    # the request order. Every retained and physical authority leaf is intact.
    assert not hasattr(answer, "next_state")
    for before, after in zip(originals,
                             jax.tree.leaves((scenario.state, scenario.authority))):
        np.testing.assert_array_equal(before, after)

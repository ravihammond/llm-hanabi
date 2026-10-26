"""Keep requested nonclue inspection independent of neighboring clue work."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.src.rl.conventions.h_group import recipient_meaning_test_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import catalogue_for


@pytest.fixture(scope="module")
def immediate_two_boundary():
    """Share the genuine public Yellow1/Green1 boundary used by both meanings.

    Returns:
        Actual Alice turn before Bob's simultaneous Play-or-TwoSave clue.
    """
    # Real plays build the two stacks; the unchanged recipient still has an
    # unmarked Y2 Chop. No expected response or useful word enters the fixture.
    return recipient_meaning_test_support.immediate_two_boundary()


@pytest.fixture(scope="module")
def retained_paired_play_boundary():
    """Admit the original paired Play through its actual selected Rank2 clue.

    Returns:
        Genuine Bob boundary retaining the original6 One-to-Two relationship.
    """
    # The source explicitly supplies Cathy's nonpositive known W2. Reuse that
    # ordinary premise and the real history that leaves Bob6 ready R1/W1/B1;
    # the selected clue must produce its own candidate relationship and masks.
    game = recipient_meaning_test_support.unknown_one_with_declared_white_two()
    assert game.state.hand_card_ids[0, 1, :2].tolist() == [5, 6]
    assert int(game.state.literal_masks[0, 11]) == 1 << 16
    assert not bool(game.state.literal_positive[0, 11])
    group = int(game.state.clues.count[0])
    update = game.advance(21)
    assert update.follows.tolist() == [True]
    assert update.violations.tolist() == [False]
    assert update.capacity_overflow.tolist() == update.unresolved.tolist() == [False]
    assert game.state.clues.accepted[0, :, group].tolist() == [True] * 3
    routes = game.state.clues.play_routes
    for observer in range(3):
        # These connected alternatives retain their original supplier ID.
        # They are local paired Plays, not an invented blind Finesse duty.
        for identity in (1, 21):
            lane = int((routes.identities[0, observer, group] == identity).argmax())
            assert int(routes.identities[0, observer, group, lane]) == identity
            assert bool(routes.alive[0, observer, group, lane])
            assert int(routes.stage_identity_masks[0, observer, group, lane, 0]) == 1 << (identity - 1)
            assert int(routes.stage_roles[0, observer, group, lane, 0]) == 1
            assert routes.candidate_ids[0, observer, group, lane, 0].tolist() == [6, -1, -1, -1, -1]
    return game


def _paired_profile(game, actions, enabled=(True, True)):
    """Ask two independent games about their own requested original actions.

    Args:
        game: Genuine unchanged three-player boundary reused in both lanes.
        actions: One requested canonical action ID in each lane.
        enabled: Independent request gates for the two original questions.

    Returns:
        Complete current public classification and inspection for both games.
    """
    # Only the game axis is duplicated. Each mask keeps its actual action in
    # the canonical catalogue, so clue work can run beside ordinary play work.
    state, boundary = jax.tree.map(lambda field: jnp.repeat(field, 2, axis=0),
                                   (game.state, game.authority))
    mask = jnp.zeros((2, 31), jnp.bool_)
    mask = mask.at[jnp.arange(2), jnp.asarray(actions, jnp.int32)].set(
        jnp.asarray(enabled, jnp.bool_))
    return catalogue_for(3)(state, boundary, mask)


def _assert_same_lane(first, second, lane):
    """Compare every public response and evidence array for one original game.

    Args:
        first: Original complete public profile.
        second: Profile with another game's request independently changed.
        lane: Original lane whose state and request are unchanged.
    """
    # Include diagnostics and completeness beside flags. A matching Boolean
    # result alone would miss crossed original IDs or masked conditional data.
    assert jax.tree.structure(first) == jax.tree.structure(second)
    for original, mixed in zip(jax.tree.leaves(first), jax.tree.leaves(second), strict=True):
        assert original.dtype == mixed.dtype
        np.testing.assert_array_equal(original[lane], mixed[lane])


@pytest.mark.jax
@pytest.mark.parametrize("action", (0, 5), ids=("discard", "play"))
@pytest.mark.parametrize("active", (False, True), ids=("disabled", "enabled"))
def test_nonclue_inspection_keeps_all_leaves_beside_simultaneous_play_and_save(
        immediate_two_boundary, action, active):
    """Keep the complete original action and request-gate matrix.

    Args:
        immediate_two_boundary: Genuine shared Play-or-TwoSave clue boundary.
        action: Original first-game discard0 or play5 question.
        active: Whether that original question is requested.
    """
    # The first game is unchanged when only its neighbor swaps play5 for the
    # actual Rank2 clue21. Both of that clue's independent meanings must exist.
    game = immediate_two_boundary
    ordinary = _paired_profile(game, (action, 5), (active, True))
    mixed = _paired_profile(game, (action, 21), (active, True))
    _assert_same_lane(ordinary, mixed, 0)
    assert bool(mixed.evidence.play_meaning[1, 21])
    assert bool(mixed.evidence.two_save_meaning[1, 21])
    assert int(mixed.evidence.meaning_identities.immediate_play[1, 21]) == 2112
    assert int(mixed.evidence.meaning_identities.two_save[1, 21]) == 2162690
    assert mixed.result.follows[1, 21].item() is True
    assert mixed.result.violations[1, 21].item() is False
    assert not bool(mixed.result.capacity_overflow.any())
    assert not bool(mixed.result.unresolved.any())
    if not active:
        for name in ("follows", "violations", "capacity_overflow", "unresolved"):
            assert not bool(getattr(mixed.result, name)[0].any())


@pytest.mark.jax
def test_nonclue_and_clue_inspections_preserve_the_original_paired_play(
        retained_paired_play_boundary):
    """Keep the three independent request combinations after admission.

    Args:
        retained_paired_play_boundary: Actual selected Rank2 and original6 source.
    """
    # Bob's real next turn retains the original candidate pair. Changing only
    # one game's prospective Rank3 question cannot alter its neighbor's report.
    game = retained_paired_play_boundary
    ordinary = _paired_profile(game, (5, 5))
    mixed = _paired_profile(game, (5, 22))
    clues = _paired_profile(game, (22, 22))
    _assert_same_lane(ordinary, mixed, 0)
    _assert_same_lane(mixed, clues, 1)
    assert not bool(mixed.result.capacity_overflow.any())
    assert not bool(mixed.result.unresolved.any())

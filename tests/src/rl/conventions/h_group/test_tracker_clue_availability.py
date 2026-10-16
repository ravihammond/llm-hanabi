"""Keep complete clue availability independent of narrow original requests."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.src.rl.conventions.h_group import clue_availability_test_support, scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import catalogue_for


@pytest.mark.jax
@pytest.mark.parametrize("action", (0, 1, 5, 18), ids=("trash", "other-discard", "dead-play", "rank-four"))
@pytest.mark.parametrize("early", (False, True), ids=("later", "early"))
@pytest.mark.parametrize("clue_available", (False, True), ids=("no-token", "one-token"))
def test_original_clue_availability_keeps_every_phase_and_request_control(
        action, early, clue_available):
    """Retain all action/phase/token controls through public consumers.

    Args:
        action: Original known-Trash discard, other discard, play or unhelpful clue.
        early: Genuine original opening phase or the later public event boundary.
        clue_available: Original public token premise enabling a valuable Red2 clue.
    """
    # Both real prefixes leave Alice's known dead R1 and Bob's useful R2. The
    # requested action need not include that independently available Red clue.
    game = clue_availability_test_support.known_trash_boundary(early, clue_available)
    before, authority = game.state, game.authority
    _, _, legal = scenario_support._actor_inputs(authority, game.environment)
    legal = legal.astype(jnp.bool_)
    original = [np.asarray(value).copy()
                for value in jax.tree.leaves((before, authority))]
    report = catalogue_for(2)(before, authority, legal[None])
    assert report.evidence.early_game_active.tolist() == [early]
    assert report.evidence.actions_available.tolist() == [clue_available]
    assert report.evidence.completeness.actions_available.tolist() == [True]
    assert bool(report.evidence.known_trash[0, 0])
    if clue_available:
        assert bool(report.result.follows[0, 10])
        assert bool(report.evidence.minimum_value[0, 10])
    preview = game.evaluate((action,))
    assert preview.follows.tolist() == [[action == 0]]
    assert preview.violations.tolist() == [[bool(legal[action]) and action != 0]]
    for narrow, canonical in zip(jax.tree.leaves(preview),
                                 jax.tree.leaves(report.result), strict=True):
        np.testing.assert_array_equal(narrow[:, 0], canonical[:, action])

    # A real selected event retains that original verdict. Disabled clues have
    # no public event and remain neutral without receiving a false after-state.
    selected = game.advance(action) if bool(legal[action]) else game.operations.selected(
        before, authority, authority, jnp.asarray([action], jnp.int32),
        jnp.asarray([False]), jnp.asarray([False]))
    for field in ("follows", "violations", "capacity_overflow", "unresolved"):
        np.testing.assert_array_equal(getattr(selected, field),
                                      getattr(preview, field)[:, 0])
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    for saved, current in zip(original, jax.tree.leaves((before, authority)), strict=True):
        np.testing.assert_array_equal(saved, current)


@pytest.mark.jax
@pytest.mark.parametrize("clue_available", (False, True), ids=("no-token", "one-token"))
def test_original_full_width_duplicate_requests_keep_the_independent_clue_report(clue_available):
    """Retain the repeated discard and its complete clue availability.

    Args:
        clue_available: Original token control enabling the unrequested Red2 clue.
    """
    # Current narrow requests return only classifications. The canonical full
    # report independently retains useful clues outside those requested columns.
    game = clue_availability_test_support.known_trash_boundary(True, clue_available)
    before, authority = game.state, game.authority
    original = [np.asarray(value).copy()
                for value in jax.tree.leaves((before, authority))]
    _, _, legal = scenario_support._actor_inputs(authority, game.environment)
    legal = legal.astype(jnp.bool_)
    canonical = catalogue_for(2)(before, authority, legal[None])
    assert canonical.evidence.actions_available.tolist() == [clue_available]
    assert canonical.evidence.completeness.actions_available.tolist() == [True]
    assert bool(canonical.evidence.known_trash[0, 0])
    if clue_available:
        assert bool(canonical.result.follows[0, 10])
        assert bool(canonical.evidence.minimum_value[0, 10])
    repeated = game.evaluate((0,) * legal.shape[0])
    assert repeated.follows.tolist() == [[True] * 21]
    assert repeated.violations.tolist() == [[False] * 21]
    assert repeated.capacity_overflow.tolist() == repeated.unresolved.tolist() == [[False] * 21]
    for found, full in zip(jax.tree.leaves(repeated),
                           jax.tree.leaves(canonical.result), strict=True):
        np.testing.assert_array_equal(found, jnp.broadcast_to(full[:, :1], found.shape))

    # Only an actual selected discard can reveal and replace original0. Its
    # known-Trash permission remains independent of the available useful clue.
    dealt = int(authority.num_cards_dealt[0])
    selected = game.advance(0)
    for field in ("follows", "violations", "capacity_overflow", "unresolved"):
        np.testing.assert_array_equal(getattr(selected, field),
                                      getattr(repeated, field)[:, 0])
    assert int(game.state.revealed_identities[0, 0]) == 0
    assert game.state.hand_card_ids[0, 0].tolist() == [1, 2, 3, 4, dealt]
    assert int(game.authority.num_cards_dealt[0]) == dealt + 1
    for saved, current in zip(original, jax.tree.leaves((before, authority)), strict=True):
        np.testing.assert_array_equal(saved, current)

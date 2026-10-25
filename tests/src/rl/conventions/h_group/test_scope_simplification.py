"""Keep public judgments usable when one observer's convention records conflict."""

import numpy as np
import pytest
import jax.numpy as jnp

from rl.conventions.h_group import records
from tests.src.rl.conventions.h_group import record_support
from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import catalogue_for

from tests.src.rl.conventions.h_group.test_literal_source_frames import (
    _incompatible_literal_source_boundary,
    _hidden_literal_source_boundary,
    _prepare_ready,
)
from tests.src.rl.conventions.h_group.test_tracker_recipient_hall_failure import (
    _independent_outside_boundary,
    _retain_private_recipient_pairs,
)


@pytest.mark.jax
def test_conflicting_observer_uses_grounded_without_disabling_other_players():
    """Judge an uncertain play while preserving another observer's valid Play."""
    # Alice's retained Y2 interpretation conflicts with Bob's literal Y1.
    # The genuine deal is possible, so Alice can still judge her uncertain play.
    game, _ = _incompatible_literal_source_boundary()
    answer = game.evaluate((5,))
    assert answer.unresolved.tolist() == [[False]]
    assert answer.follows.tolist() == [[False]]
    assert answer.violations.tolist() == [[True]]

    # Simplification keeps physical knowledge and does not borrow Bob's valid
    # convention interpretation. Bob's own independent Y1 Play remains intact.
    facts = game.state.ready
    np.testing.assert_array_equal(
        facts.support_masks[0, 0], facts.grounded_masks[0, 0])
    assert not bool(facts.good_touch_masks[0, 0].any())
    assert not bool(facts.role_masks[0, 0].any())
    assert int(facts.role_masks[0, 1, 1, 0, 0]) == 32
    assert bool(game.inspect_cards().complete.card_notes.all())


@pytest.mark.jax
def test_collective_copy_conflict_keeps_later_clue_questions_usable():
    """Simplify incompatible combinations before judging a later clue."""
    # Bob's three retained pairs are individually possible until Rank2 would
    # require three R2 cards. The genuine hand and Alice's G1 remain valid.
    game = _independent_outside_boundary()
    _retain_private_recipient_pairs(game)
    outside = game.state.ready.role_masks[0, 0, 0, 0].copy()
    update = game.advance(16)
    assert update.unresolved.tolist() == [False]
    assert game.state.unresolved.tolist() == [False]
    np.testing.assert_array_equal(game.state.ready.role_masks[0, 0, 0, 0], outside)

    # Bob now acts using ordinary knowledge. His prospective Rank1 clue must
    # not revive the incompatible old restrictions from its cached stages.
    answer = game.evaluate((15,))
    assert answer.unresolved.tolist() == [[False]]
    assert answer.follows.tolist() != answer.violations.tolist()
    assert bool(game.inspect_cards().complete.card_notes.all())


@pytest.mark.jax
def test_conflicting_extra_touch_preserves_prior_independent_play():
    """Ignore an incompatible extra touch without erasing an accepted Play."""
    # The existing records independently identify Alice's R1 and Bob's Y1.
    # Declare a later optional R2 touch on Alice's same original card.
    game, _ = _hidden_literal_source_boundary()
    plan = record_support.touch_only_plan(game.state, (2, 0, 0, 0, 0),
                                         (2, 0, 0, 0, 0))
    retained = records.insert(game.state, plan, jnp.asarray([True]))
    prepared = _prepare_ready(retained, game.authority)
    game.state = retained.replace(ready=prepared.ready, unresolved=prepared.unresolved)

    # The optional restriction cannot cancel either existing Play or invent
    # the R2 identity. Both earlier permissions remain useful to their owners.
    answer = game.evaluate((5,))
    assert answer.follows.tolist() == [[True]]
    assert answer.violations.tolist() == answer.unresolved.tolist() == [[False]]
    assert int(game.state.ready.support_masks[0, 0, 0, 0]) == 1
    assert int(game.state.ready.role_masks[0, 0, 1, 0, 0]) == 32
    assert bool(game.inspect_cards().complete.card_notes.all())


@pytest.mark.jax
def test_simplified_actor_keeps_early_game_discard_questions_settled():
    """Complete the Early Game alternative query using recovered actor facts."""
    # The Rank2 clue leaves Bob's old three-R2 interpretation impossible, but
    # his actual hand, unclued Chop and Early Game phase remain ordinary inputs.
    game = _independent_outside_boundary()
    _retain_private_recipient_pairs(game)
    game.advance(16)
    assert bool(game.state.early_game[0, 1])
    assert not bool(game.state.literal_positive[0, 8])

    # A discard query must finish its hypothetical alternatives instead of
    # reviving the old contradiction. The full catalogue reports the same mask.
    answer = game.evaluate((3,))
    assert answer.unresolved.tolist() == [[False]]
    assert answer.follows.tolist() != answer.violations.tolist()
    _, _, legal = scenario_support._actor_inputs(game.authority, game.environment)
    full = catalogue_for(2)(game.state, game.authority, legal[None].astype(jnp.bool_))
    assert bool(full.evidence.early_game_active[0])
    assert bool(full.evidence.chop[0, 3])
    assert not bool(full.evidence.known_trash[0, 3])
    assert bool(full.result.follows[0, 3]) == bool(answer.follows[0, 0])
    assert bool(full.result.violations[0, 3]) == bool(answer.violations[0, 0])

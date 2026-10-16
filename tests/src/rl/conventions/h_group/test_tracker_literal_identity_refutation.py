"""Let a real literal clue refute an original private identity interpretation."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import records
from rl.conventions.h_group.hsm_types import CardNoteKind
from tests.src.rl.conventions.h_group import retained_clue_test_support, scenario_support


def _private_red_two_save_before_the_real_rank_one():
    """Declare Bob's original private R2 interpretation before public Rank1.

    Returns:
        Actual Alice boundary with Bob5 publicly Red but privately believed R2.
    """
    # This fixture supplies this deliberately counterfactual private prior. Only
    # Bob accepts it; Alice's own original scope keeps the real R1 possible.
    game = scenario_support.Scenario(3, {
        0: (0, 6, 11, 16, 21), 1: (0, 7, 12, 17, 22),
        2: (1, 8, 13, 18, 23)})
    red = (jnp.arange(25) < 5).astype(game.authority.card_knowledge.dtype)
    game.authority = game.authority.replace(
        card_knowledge=game.authority.card_knowledge.at[0, 1, 0].set(red),
        colors_revealed=game.authority.colors_revealed.at[0, 1, 0, 0].set(1))
    game.state = game.operations.initialize(game.authority)
    old = records.empty_save_routes((1, 3))
    saves = records.make_save_routes(
        old.identities.at[..., 0].set(1), old.kinds.at[..., 0].set(4),
        old.alive.at[..., 0].set(True))
    game.state, group = retained_clue_test_support.append_original_group(
        game.state, records.empty_play_routes((1, 3)), saves, 5, 0, 1, observer=1)
    retained_clue_test_support.refresh(game)
    return game, group


@pytest.mark.jax
def test_actual_rank_one_refutes_the_original_private_red_two_save():
    """Retain literal R1 without publishing the disproved private R2 meaning."""
    # The new Rank1 is a genuine public transition. Neither the initial R2
    # premise nor its later failure is supplied as an expected prepared result.
    game, group = _private_red_two_save_before_the_real_rank_one()
    assert int(game.state.literal_masks[0, 5]) == 31
    assert int(game.state.ready.support_masks[0, 1, 1, 0]) == 2
    assert bool(game.state.clues.accepted[0, 1, group])
    preview = game.evaluate((20,))
    assert preview.follows.tolist() == [[True]]
    assert preview.violations.tolist() == [[False]]
    assert preview.capacity_overflow.tolist() == preview.unresolved.tolist() == [[False]]

    # The deliberately invalid native prior is not an admitted public history.
    # Actor-only preview has no R2 claim; full selected preparation also checks
    # Bob's refuted private scope and reports failure. This component therefore
    # makes no ordinary public-admission or preview/selected parity claim.
    incoming = int(game.state.clues.count[0])
    selected = game.advance(20)
    assert selected.follows.tolist() == selected.violations.tolist() == [False]
    assert selected.unresolved.tolist() == [True]
    assert selected.capacity_overflow.tolist() == [False]
    assert game.state.clues.accepted[0, :, incoming].tolist() == [False] * 3
    assert not bool(game.state.clues.touch_masks[0, :, incoming].any())
    assert not bool(game.state.clues.touch_strength[0, :, incoming].any())
    assert int(game.state.hand_card_ids[0, 1, 0]) == 5
    assert int(game.state.literal_masks[0, 5]) == 1
    assert game.state.ready.grounded_masks[0, :, 1, 0].tolist() == [1] * 3

    # Bob's refuted prior cannot authorize a play or erase literal truth. The
    # explicit scoped failure replaces old row deletion; Alice's view survives.
    assert game.state.unresolved.tolist() == [True]
    for field in ("support_masks", "good_touch_masks", "duplicated_masks",
                  "role_masks", "ready_masks"):
        assert not bool(getattr(game.state.ready, field)[0, 1].any()), field
    assert int(game.state.ready.support_masks[0, 0, 1, 0]) == 1
    report = game.inspect_cards()
    assert int(report.card_note_masks[0, 1, 0, CardNoteKind.GROUNDED]) == 1
    assert not bool((report.card_note_masks[0, 1, 0, 1:] & 2).any())
    answer = game.evaluate((5,))
    assert answer.follows.tolist() == answer.violations.tolist() == [[False]]
    assert answer.unresolved.tolist() == [[True]]
    assert answer.capacity_overflow.tolist() == [[False]]

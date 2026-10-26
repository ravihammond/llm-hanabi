"""Keep learned identity when a real final prerequisite discard blocks its suit."""

import pytest

from rl.conventions.h_group import records
from rl.conventions.h_group.hsm_types import CardNoteKind
from tests.src.rl.conventions.h_group import retained_clue_test_support, scenario_support


def _learned_green_two_before_the_last_green_one_discard():
    """Declare prior G2 evidence beside the sole surviving known G1.

    Returns:
        Genuine Alice boundary after two independent original G1 discards.
    """
    # All three G1 copies enter the real deal. Bob and Cathy discard theirs;
    # actual Rank1/Green clues identify Alice's remaining original0 as G1.
    game = scenario_support.Scenario(3, {
        0: (10, 6, 16, 21, 1), 1: (11, 10, 7, 17, 22),
        2: (10, 2, 12, 18, 23)}, draws=(3, 8, 17))
    for action in (22, 1, 20, 28, 17, 0):
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(game.authority.discard_pile[0, :, 2, 0].sum()) == 2
    assert game.state.revealed_identities[0, (6, 10)].tolist() == [10, 10]
    assert int(game.state.literal_masks[0, 0]) == 1 << 10

    # The real Rank2 supplies the broad literal Twos. It need not distinguish
    # its compatible Save meanings or independently identify Bob's Green2.
    clue = game.advance(21)
    assert clue.follows.tolist() == [True]
    assert clue.violations.tolist() == [False]
    assert clue.capacity_overflow.tolist() == clue.unresolved.tolist() == [False]
    for action in (23, 27):
        filler = game.advance(action)
        assert filler.capacity_overflow.tolist() == filler.unresolved.tolist() == [False]
    assert int(game.authority.cur_player_idx[0].argmax()) == 0
    assert game.state.hand_card_ids[0, 1, 0].item() == 5
    assert int(game.state.literal_masks[0, 5]) == 2164802

    # The original source separately supplies prior G2 identity evidence. This
    # native component Play is that premise, never a claim of clue admission;
    # only production preparation may derive the resulting identity or role.
    old = records.empty_play_routes((1, 3))
    routes = records.make_play_routes(
        old.identities.at[..., 0].set(11), old.alive.at[..., 0].set(True),
        old.stage_identity_masks, old.stage_roles, old.candidate_ids, old.conditional)
    game.state, _ = retained_clue_test_support.append_original_group(
        game.state, routes, records.empty_save_routes((1, 3)), 5, 0, 1)
    retained_clue_test_support.refresh(game)
    assert int(game.state.ready.support_masks[0, 1, 1, 0]) == 1 << 11
    return game


@pytest.mark.jax
def test_last_actual_green_one_discard_preserves_bobs_learned_green_two():
    """Retain original G2 after the final real G1 discard makes it public Trash."""
    # This fixture supplies its learned singleton separately from the literal
    # Rank2. Live R2/B2 remain when the last genuine G1 is discarded.
    game = _learned_green_two_before_the_last_green_one_discard()
    original_hands = game.state.hand_card_ids[0, 1].tolist()
    assert int(game.authority.info_tokens.sum()) < 8
    preview = game.evaluate((0,))
    assert preview.follows.tolist() == [[False]]
    assert preview.violations.tolist() == [[True]]
    selected = game.advance(0)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(game.authority.num_cards_discarded[0]) == 3
    assert int(game.authority.discard_pile[0, :, 2, 0].sum()) == 3
    assert int(game.state.revealed_identities[0, 0]) == 10
    assert game.state.hand_card_ids[0, 1].tolist() == original_hands
    assert int(game.state.literal_masks[0, 5]) == 2164802
    assert int(game.state.ready.grounded_masks[0, 1, 1, 0]) & (1 << 21)
    assert int(game.state.ready.support_masks[0, 1, 1, 0]) == 1 << 11
    assert int(game.state.ready.good_touch_masks[0, 1, 1, 0]) == 0
    assert game.state.ready.role_masks[0, 1, 1, 0].tolist() == [0] * 6
    assert game.state.ready.ready_masks[0, 1, 1, 0].tolist() == [0] * 3
    report = game.inspect_cards()
    assert bool(report.complete.known_trash[0, 1, 0])
    assert bool(report.known_trash_by_card[0, 1, 0])
    assert int(report.card_note_masks[0, 1, 0, CardNoteKind.TRASH]) & (1 << 11)
    allowed = game.evaluate((0,))
    assert allowed.follows.tolist() == [[True]]
    assert allowed.violations.tolist() == [[False]]
    assert allowed.capacity_overflow.tolist() == allowed.unresolved.tolist() == [[False]]

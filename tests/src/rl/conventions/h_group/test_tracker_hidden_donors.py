"""Keep original useful suppliers relative to each observer's permitted cards."""

import jax
import numpy as np
import pytest

from tests.src.rl.conventions.h_group import scenario_support


def _hidden_rank_one_donor(identity, *, first_clue_only=False):
    """Earn a Rank1 promise and narrow its colors through real public clues.

    Args:
        identity: Actual concealed R1 or B1 on Bob's original first card.
        first_clue_only: Stop after the original matching public Rank1 touches.

    Returns:
        Genuine three-player history with the same R1/B1 donor possibilities.
    """
    # Alice first gives Bob a useful Rank1. The later Yellow, Green and White
    # messages touch his other originals, excluding those colors on his donor.
    # Bob's repeated Rank2 clues to Alice provide legal intervening turns.
    game = scenario_support.Scenario(
        3, {0: (1, 6, 11, 16, 21), 1: (identity, 2, 7, 13, 19),
            2: (0, 3, 8, 14, 18)})
    first = game.advance(20)
    assert first.follows.tolist() == [True]
    if first_clue_only:
        return game
    for action in (26, 16, 12, 26, 18):
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == [False]
        assert selected.unresolved.tolist() == [False]
    assert int(game.state.hand_card_ids[0, 1, 0]) == 5
    assert int(game.state.hand_card_ids[0, 2, 0]) == 10
    assert int(game.state.literal_masks[0, 5]) == (1 << 0) | (1 << 20)
    assert bool(game.state.literal_positive[0, 5])
    return game


@pytest.mark.jax
def test_concealed_donor_color_cannot_leak_into_its_owners_duplicate_facts():
    """Keep Bob's hidden R1/B1 indistinguishable while Alice can see the donor."""
    # Source authority_projection382 changes only Bob's concealed donor and
    # the undealt copy. Both games earn exactly the same public clue history.
    red, blue = _hidden_rank_one_donor(0), _hidden_rank_one_donor(20)
    pair = (1 << 0) | (1 << 20)
    for field in ("literal_masks", "literal_positive", "revealed_identities"):
        np.testing.assert_array_equal(getattr(red.state, field), getattr(blue.state, field))
    np.testing.assert_array_equal(red.authority.player_hands[:, (0, 2)],
                                  blue.authority.player_hands[:, (0, 2)])
    for field in ("grounded_masks", "support_masks", "good_touch_masks",
                  "duplicated_masks", "role_masks", "ready_masks"):
        np.testing.assert_array_equal(getattr(red.state.ready, field)[:, 1],
                                      getattr(blue.state.ready, field)[:, 1])

    # Bob cannot tell which color supplies Cathy's unknown original10. Alice
    # can independently see the protected donor, without making it duplicate itself.
    # Alice's separately earned Rank2 promises legitimately duplicate other
    # identities, so these original controls inspect only their R1/B1 question.
    for game, observed in ((red, 1), (blue, 1 << 20)):
        facts = game.state.ready
        assert int(facts.support_masks[0, 1, 2, 0]) & pair == pair
        assert int(facts.duplicated_masks[0, 1, 2, 0]) & pair == 0
        assert int(facts.duplicated_masks[0, 1, 1, 0]) & pair == 0
        assert int(facts.duplicated_masks[0, 0, 2, 0]) & pair == observed
        assert not bool(game.state.capacity_overflow.any())
        assert not bool(game.state.unresolved.any())

    # Reading a diagnostic report cannot resolve the owner's concealed color.
    before = [np.asarray(value).copy() for value in jax.tree.leaves(red.state)]
    red.inspect_cards()
    for original, current in zip(before, jax.tree.leaves(red.state), strict=True):
        np.testing.assert_array_equal(original, current)


@pytest.mark.jax
def test_same_rank_one_touch_cannot_reveal_the_recipients_concealed_color():
    """Give Bob identical original clue meanings under his hidden R1 and B1."""
    # Source authority_projection265 compares the recipient's completed clue
    # analysis. Here the actual selected operation produces those records.
    red = _hidden_rank_one_donor(0, first_clue_only=True)
    blue = _hidden_rank_one_donor(20, first_clue_only=True)
    assert red.state.clues.touched_card_ids[0, 0].tolist() == [5, -1, -1, -1, -1]
    np.testing.assert_array_equal(red.state.literal_masks, blue.state.literal_masks)
    np.testing.assert_array_equal(red.state.clues.touched_card_ids,
                                  blue.state.clues.touched_card_ids)
    assert red.state.clues.accepted[0, 1, 0].tolist()
    assert blue.state.clues.accepted[0, 1, 0].tolist()
    for name in ("play_routes", "save_routes"):
        for first, second in zip(jax.tree.leaves(getattr(red.state.clues, name)),
                                 jax.tree.leaves(getattr(blue.state.clues, name)), strict=True):
            np.testing.assert_array_equal(first[:, 1], second[:, 1])

    # Compare Bob's own and modeled hands, including roles and permissions.
    # Alice can see the donor and legitimately has different duplicate facts.
    for name in ("grounded_masks", "support_masks", "good_touch_masks",
                 "duplicated_masks", "role_masks", "ready_masks"):
        np.testing.assert_array_equal(getattr(red.state.ready, name)[:, 1],
                                      getattr(blue.state.ready, name)[:, 1])
    pair = (1 << 0) | (1 << 20)
    assert int(red.state.ready.duplicated_masks[0, 0, 2, 0]) & pair == 1
    assert int(blue.state.ready.duplicated_masks[0, 0, 2, 0]) & pair == 1 << 20

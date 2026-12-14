"""Exercise Good Touch when a clue accounts for the last useful identity."""

import pytest

from tests.src.rl.conventions.h_group.prior_trash_test_support import prior_trash_boundary
from tests.src.rl.conventions.h_group.scenario_support import Scenario
from tests.src.rl.conventions.h_group.shrinking_hand_test_support import advance_complete
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    advance_following,
    catalogue_for,
    inspect_boundary,
    runtime_for,
)


@pytest.mark.jax
def test_yellow_finishes_the_stack_beside_a_card_already_excluded_from_five():
    """Let Cathy clue Y5 and let Bob recognize the older yellow as Trash."""
    # Donald's Five misses Bob's Y4. Bob plays R5 and draws a fresh Y5,
    # leaving just one possible useful yellow when Cathy gives the clue.
    game = runtime_for(5)
    game.reset(16)
    advance_following(game, (
        38, 22, 22, 7, 4, 4, 17, 34, 6, 0, 0, 26, 7, 5, 35, 7, 4, 19, 9,
        4, 4, 26, 0, 4, 5, 5, 13, 0, 6, 5, 6, 5, 13, 42, 5, 0, 6,
    ))
    before = game.snapshot()
    side = before["hands"][1]["cards"][2]
    assert side["physical_identity"] == "Y4"
    assert "Y5" not in side["literal_candidates"]
    assert not side["known_trash"]

    # The whole clue should pass on its merits, without a Save exception.
    clue = before["actions"][24]
    assert clue["focus"] == [{"card_id": 43, "seat": 1, "hand_slot": 3}]
    assert clue["meaning_identities"] == {"immediate_play": ["Y5"]}
    assert clue["direct_route"] and clue["focus_good_touch"]
    assert clue["side_bad_touch_cards"] == []
    assert clue["rules"]["good_touch"] == {"follows": True, "violations": False}
    assert clue["follows"] and not clue["violations"]
    assert not clue["necessary_save_exception"]

    # The real update must leave the side expendable without promising a play.
    advance_following(game, (24,))
    side, focus = game.snapshot()["hands"][1]["cards"][2:]
    assert side["card_id"] == 40 and side["known_trash"]
    assert side["meanings"]["good_touch"] == side["meanings"]["play"] == []
    assert focus["ready"]["play"] == ["Y5"]


def _snapshot(game, actions=()):
    """Inspect the current deal after any remaining setup moves.

    Args:
        game: Arranged game with its actual authority and tracker state.
        actions: Legal public moves leading to the desired boundary.

    Returns:
        The canonical profiler snapshot for the resulting turn.
    """
    # Setup moves may break conventions. They must still produce complete facts.
    advance_complete(game, actions)
    catalogue = catalogue_for(game.authority.player_hands.shape[1])
    return inspect_boundary(game.state, game.authority, catalogue, int(game.authority.turn[0]))


def _rank_two_boundary(last_draw, blue_two):
    """Deal Bob two non-green sides before he draws G2.

    Args:
        last_draw: Identity of Bob's final card.
        blue_two: Whether Cathy's B2 is unmarked, clued or played.

    Returns:
        The game and its canonical snapshot before Alice considers Twos.
    """
    # Cathy clues Green before Bob plays G1. His R2 and Y2 miss that clue,
    # so neither can be the G2 he draws next.
    game = Scenario(
        3,
        {0: (0, 6, 20, 17, 7), 1: (1, 15, 2, 1, 10), 2: (5, 16, 3, 21, 2)},
        draws=(0, 6, 18, 5, 17, 15, 11, 8, last_draw, 12),
    )
    # Alice marks either B2 or an unrelated R3. Cathy can then play B2
    # or leave it in hand, so the clue must account for Blue in either place.
    clue = 27 if blue_two == "unmarked" else 19
    response = 6 if blue_two == "played" else 0
    history = (5, 5, 5, 5, 5, 17, 5, 7, 5, clue, 3, response)
    before = _snapshot(game, history)
    blue_height = 2 if blue_two == "played" else 1
    assert before["board"]["fireworks"] == {"R": 2, "Y": 2, "G": 1, "W": 2, "B": blue_height}
    return game, before


@pytest.mark.jax
@pytest.mark.parametrize(
    ("blue_two", "duplicate"),
    (("played", False), ("clued", False), ("clued", True)),
    ids=("played-b2", "promised-b2", "duplicate-g2"),
)
def test_last_useful_two_after_cathy_accounts_for_blue_two(blue_two, duplicate):
    """Let a rank clue reveal expendable sides once B2 is accounted for.

    Args:
        blue_two: Whether Cathy has played B2 or still holds the promised copy.
        duplicate: Whether a second G2 becomes the newest touched card.
    """
    # Alice marks Cathy's B2 before Bob draws either another G2 or a Y3.
    game, before = _rank_two_boundary(11 if duplicate else 7, blue_two)
    bob = before["hands"][1]["cards"]
    last = "G2" if duplicate else "Y3"
    assert [card["physical_identity"] for card in bob] == ["R3", "R2", "Y2", "G2", last]
    assert all("G2" not in card["literal_candidates"] for card in bob[1:3])
    assert all(not card["known_trash"] for card in bob[1:3])

    # With Blue already covered, the only useful Two is Bob's new G2.
    clue = before["actions"][21]
    focus = 4 if duplicate else 3
    assert clue["focus"][0]["hand_slot"] == focus
    assert clue["meaning_identities"] == {"immediate_play": ["G2"]}
    assert clue["side_bad_touch_cards"] == []
    assert clue["good_touch"] and clue["follows"] and not clue["violations"]
    selected = game.advance(21)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]

    # Bob can recognize the expendable cards without losing the G2 play.
    bob = _snapshot(game)["hands"][1]["cards"]
    for card in bob[1:focus]:
        assert card["known_trash"] and not card["meanings"]["good_touch"]
        assert not card["meanings"]["play"]
    assert bob[focus]["ready"]["play"] == ["G2"]


@pytest.mark.jax
@pytest.mark.parametrize(
    ("blue_two", "dead_focus"), (("unmarked", False), ("clued", True)),
    ids=("unmarked-b2", "dead-w2"),
)
def test_rank_clue_requires_a_valid_focus_and_an_independent_supplier(blue_two, dead_focus):
    """Reject the same Twos clue if the focus or the outside promise fails.

    Args:
        blue_two: Whether Cathy has an independent clue on her B2.
        dead_focus: Whether Bob's newest touched card is an already played W2.
    """
    # The board stays the same. Either B2 remains useful or the clue misses
    # the G2 focus because the newest touched card has already played.
    game, before = _rank_two_boundary(16 if dead_focus else 7, blue_two)
    clue = before["actions"][21]
    assert clue["focus_bad_touch"] == dead_focus
    assert clue["side_bad_touch_cards"]
    assert not clue["follows"] and clue["violations"]
    assert game.advance(21).violations.tolist() == [True]


@pytest.mark.jax
def test_an_ambiguous_blue_play_or_save_cannot_account_for_blue_two():
    """Keep B2 useful when Alice's own Blue clue could be a B3 Save."""
    # Alice discards a B3 before Cathy clues her Blue on Chop. The earlier
    # Green clue still prevents Bob's two older Twos from being G2.
    game = Scenario(
        3,
        {0: (0, 6, 20, 21, 22), 1: (1, 15, 2, 1, 10), 2: (5, 16, 3, 21, 2)},
        draws=(0, 6, 18, 5, 17, 15, 11, 8, 12),
    )
    before = _snapshot(game, (5, 5, 5, 5, 5, 17, 5, 7, 5, 1, 10, 14))
    blue = before["hands"][0]["cards"][0]["meanings"]
    assert blue["play"] == ["B2"]
    assert blue["critical_save"] == ["B3"]

    # Seeing G2 on Bob's focus cannot settle Alice's hidden Blue card.
    clue = before["actions"][21]
    assert clue["focus_good_touch"] and clue["side_bad_touch_cards"]
    assert not clue["good_touch"] and clue["violations"]
    assert game.advance(21).violations.tolist() == [True]


@pytest.mark.jax
@pytest.mark.parametrize("blocked", (True, False), ids=("last-b3", "live-b4"))
def test_blue_three_only_finishes_the_stack_when_both_fours_are_gone(blocked):
    """Excuse the newly revealed B1 only when B3 completes Blue.

    Args:
        blocked: Whether Alice discards the second B4 or an unrelated G4.
    """
    # The Three clue touches R3 and misses B1. Bob discards B4, draws B3,
    # then plays B2. Alice's discard determines whether B4 can still play.
    game = Scenario(
        2,
        {0: (20, 23 if blocked else 13, 1, 6, 11), 1: (21, 16, 20, 2, 23)},
        draws=(15, 22, 5, 10),
    )
    before = _snapshot(game, (17, 15, 5, 4, 0, 5))
    assert before["board"]["fireworks"]["B"] == 2
    side = before["hands"][1]["cards"][1]
    assert side["physical_identity"] == "B1" and not side["known_trash"]
    assert "B3" not in side["literal_candidates"]

    # The immediate play is identical. Only the last useful rank can explain
    # why this newly touched card was never a possible copy of the focus.
    clue = before["actions"][14]
    assert clue["focus"][0]["hand_slot"] == 3
    assert clue["direct_route"] and clue["focus_good_touch"]
    assert clue["good_touch"] == clue["follows"] == blocked
    assert bool(clue["side_bad_touch_cards"]) == clue["violations"] == (not blocked)
    selected = game.advance(14)
    assert selected.follows.tolist() == [blocked]
    assert selected.violations.tolist() == [not blocked]
    if blocked:
        bob = _snapshot(game)["hands"][1]["cards"]
        assert bob[1]["known_trash"] and not bob[1]["meanings"]["good_touch"]
        assert bob[3]["ready"]["play"] == ["B3"]


@pytest.mark.jax
def test_unique_focus_does_not_excuse_unrelated_trash_on_an_unfinished_stack():
    """Keep a necessary Chop save separate from Good Touch on unfinished Red."""
    # Bob's focus can only be R2, but higher reds are still useful. Revealing
    # the unrelated R1 therefore still costs Good Touch despite the valid play.
    before = _snapshot(prior_trash_boundary(known_before=False))
    clue = before["actions"][8]
    assert clue["direct_route"] and clue["focus_good_touch"]
    assert clue["side_bad_touch_cards"] == [{"card_id": 20, "seat": 1, "hand_slot": 2}]
    assert not clue["good_touch"]
    assert clue["necessary_save_exception"] and clue["follows"]

"""Keep named Saves from introducing new connecting responses."""

import pytest

from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    assert_runtime_complete,
    catalogue_for,
    inspect_boundary,
    runtime_for,
)


EMILY_FIVE_SAVE_PREFIX = (
    10, 28, 20, 8, 4, 13, 7, 7, 42, 6, 4, 40, 6, 25, 6,
    0, 16, 7, 2, 19, 5, 29, 5, 2, 11, 7, 1, 38, 2,
)


@pytest.mark.jax
def test_emilys_five_save_does_not_finesse_alices_hidden_card():
    """Save Donald's R5 without inventing Alice's R4 or Donald's white Prompts."""
    # Replay every public move through the normal runtime. Setup actions need
    # complete calculations, but their convention verdicts are not premises.
    runtime = runtime_for(5)
    runtime.reset(9)
    for action in EMILY_FIVE_SAVE_PREFIX:
        runtime.advance(action)
        assert_runtime_complete(runtime)

    # Emily's catalogue and the selected clue must share the same admission.
    before = runtime.inspect().snapshot
    assert before["boundary"] == 29
    assert before["observer_seat"] == 4
    clue = before["actions"][47]
    assert clue["legal"] is True
    assert clue["follows"] is True
    assert clue["violations"] is False
    assert clue["five_save_meaning"] is True
    assert "R5" in clue["meaning_identities"]["five_save"]
    assert clue["prompt_route"] is False
    assert clue["finesse_route"] is False
    assert clue["meaning_identities"].get("delayed_play", []) == []
    assert runtime.advance(47) == {
        "follows": clue["follows"], "violations": clue["violations"],
    }
    assert_runtime_complete(runtime)

    # Alice's hidden B4 cannot gain a response merely because R4 would connect
    # Donald's saved card. The same save creates no white response in his hand.
    after = runtime.inspect().snapshot
    assert after["boundary"] == 30
    assert after["observer_seat"] == 0
    alice = after["hands"][0]["cards"][0]
    assert alice["physical_identity"] == "B4"
    assert alice["meanings"]["finesse"] == []
    assert alice["ready"]["finesse"] == []
    assert after["required_finesse_cards"] == []
    assert after["actions"][4]["violations"] is True
    donald = after["hands"][3]["cards"]
    assert donald[2]["physical_identity"] == "R5"
    assert "R5" in donald[2]["meanings"]["five_save"]
    assert donald[2]["meanings"]["play"] == []
    for card in donald[:2]:
        assert card["meanings"]["prompt"] == []
        assert card["ready"]["prompt"] == []


def _advance_complete(game, action):
    """Carry a genuine move without assuming an incidental action follows.

    Args:
        game: Current real authority and its returned convention state.
        action: Physically legal action of the naturally acting player.

    Returns:
        The selected verdict from the public transition.
    """
    # Reveals, discards and filler clues supply real public history even when
    # their convention verdict is not a premise of the Save being tested.
    selected = game.advance(action)
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]
    return selected


def _critical_red_three_boundary():
    """Reach Alice's turn with Cathy's R3 critical beside Bob's unclued R2.

    Returns:
        The genuine three-player boundary after six public moves.
    """
    # Alice first plays R1, then discards the other R3. The intervening clues
    # touch only her Y5 and do not promise Bob's newest unclued R2.
    game = scenario_support.Scenario(
        3, {0: (0, 2, 9, 13, 18), 1: (6, 11, 16, 21, 1),
            2: (2, 7, 12, 17, 22)}, draws=(20, 23, 18, 13, 22))
    for action in (5, 29, 24, 0, 29, 24):
        _advance_complete(game, action)
    assert game.authority.fireworks.sum(-1).tolist() == [[1, 0, 0, 0, 0]]
    return game


def _scenario_snapshot(game):
    """Project a genuine current boundary through the canonical snapshot.

    Args:
        game: Three-player public history with its returned tracker state.

    Returns:
        Complete canonical convention facts for the actual current actor.
    """
    # Presentation and these assertions consume the same production projection.
    return inspect_boundary(game.state, game.authority, catalogue_for(3),
                            int(game.authority.turn[0]))


def _assert_original_save_has_no_red_three_play(game, group):
    """Keep the original saved R3 free of an admitted connecting Play.

    Args:
        game: Actual state returned after the latest public event.
        group: Ordinal of the original Critical Save before later clues.
    """
    # Later clues may independently teach R3. They cannot change what the
    # original Save admitted in any giver, receiver or external observer scope.
    routes = game.state.clues.play_routes
    original_red_three = routes.identities[0, :, group] == 2
    assert not bool((routes.alive[0, :, group] & original_red_three).any())


def _finish_critical_save_history(game, group):
    """Retire the Save through a new direct clue, then depart its original card.

    Args:
        game: Genuine Bob boundary immediately after Cathy's Critical Save.
        group: Ordinal of that original Save, whose rejected route stays absent.
    """
    # Bob reveals R2 by playing it. Cathy's side discard returns the turn to
    # Alice, whose new Red clue can now independently teach an immediate R3.
    for action in (9, 4, 15):
        _advance_complete(game, action)
        _assert_original_save_has_no_red_three_play(game, group)
    current = _scenario_snapshot(game)
    assert current["hands"][2]["cards"][0]["meanings"]["play"] == ["R3"]
    saves = game.state.clues.save_routes
    original_red_three = saves.identities[0, :, group] == 2
    assert bool(original_red_three.any())
    assert bool((~original_red_three | saves.retired[0, :, group]).all())

    # A further real rotation lets Cathy discard the original. Its replacement
    # must receive neither the retired Save nor the never-admitted connection.
    for action in (4, 0):
        _advance_complete(game, action)
        _assert_original_save_has_no_red_three_play(game, group)
    assert not bool((game.state.hand_card_ids == 10).any())
    replacement = _scenario_snapshot(game)["hands"][2]["cards"][4]
    for meaning in ("play", "prompt", "finesse", "critical_save"):
        assert replacement["meanings"][meaning] == []


@pytest.mark.jax
def test_critical_save_rejects_finesse_through_reclue_and_departure():
    """Protect R3 without inventing R2, including after its protection retires."""
    # The same genuine clue is previewed and selected before inspecting Bob's
    # hidden supplier. No expected masks or records enter the running tracker.
    game = _critical_red_three_boundary()
    before = _scenario_snapshot(game)
    clue = before["actions"][15]
    assert clue["legal"] is True
    assert clue["follows"] is True
    assert clue["critical_save_meaning"] is True
    assert "R3" in clue["meaning_identities"]["critical_save"]
    assert clue["prompt_route"] is False
    assert clue["finesse_route"] is False
    group = int(game.state.clues.count[0])
    selected = _advance_complete(game, 15)
    assert selected.follows.tolist() == [clue["follows"]]
    assert selected.violations.tolist() == [clue["violations"]]
    _assert_original_save_has_no_red_three_play(game, group)

    # Bob must not read the saved R3 as an instruction to play his hidden R2.
    # Cathy may still consider an immediate R2 alongside the protected R3.
    after = _scenario_snapshot(game)
    bob = after["hands"][1]["cards"][4]
    assert bob["physical_identity"] == "R2"
    assert bob["meanings"]["finesse"] == []
    assert bob["ready"]["finesse"] == []
    cathy = after["hands"][2]["cards"][0]
    assert cathy["physical_identity"] == "R3"
    assert "R3" in cathy["meanings"]["critical_save"]
    assert "R3" not in cathy["meanings"]["play"]
    _finish_critical_save_history(game, group)


@pytest.mark.jax
def test_five_save_preserves_an_independently_established_prompt():
    """Keep Emily's original R2 response when Donald saves Bob's unrelated B5."""
    # Alice's earlier Red clue has already prompted Emily's original R2.
    # Replay that real history before Donald gives an unrelated Five Save.
    runtime = runtime_for(5)
    runtime.reset(9)
    for action in EMILY_FIVE_SAVE_PREFIX[:8]:
        runtime.advance(action)
        assert_runtime_complete(runtime)
    before = runtime.inspect().snapshot
    assert before["boundary"] == 8
    assert before["observer_seat"] == 3
    prompt = before["hands"][4]["cards"][2]
    assert (prompt["card_id"], prompt["physical_identity"]) == (19, "R2")
    assert prompt["meanings"]["prompt"] == ["R2"]
    assert prompt["ready"]["prompt"] == ["R2"]

    # Saving original B5 must agree with the prospective catalogue while
    # leaving the already admitted response attached to original R2.
    clue = before["actions"][42]
    assert clue["follows"] is True
    assert clue["violations"] is False
    assert clue["five_save_meaning"] is True
    assert clue["focus"] == [{"card_id": 4, "seat": 1, "hand_slot": 0}]
    assert runtime.advance(42) == {
        "follows": clue["follows"], "violations": clue["violations"],
    }
    assert_runtime_complete(runtime)
    after = runtime.inspect().snapshot
    assert after["boundary"] == 9
    assert after["observer_seat"] == 4
    prompt = after["hands"][4]["cards"][2]
    assert (prompt["card_id"], prompt["physical_identity"]) == (19, "R2")
    assert prompt["meanings"]["prompt"] == ["R2"]
    assert prompt["ready"]["prompt"] == ["R2"]
    saved = after["hands"][1]["cards"][0]
    assert (saved["card_id"], saved["physical_identity"]) == (4, "B5")
    assert "B5" in saved["meanings"]["five_save"]

    # Emily can still answer the same Prompt on her natural next turn.
    play = after["actions"][6]
    assert play["follows"] is True
    assert play["violations"] is False
    assert play["rules"]["prompt_response"]["follows"] is True
    assert runtime.advance(6) == {
        "follows": play["follows"], "violations": play["violations"],
    }
    assert_runtime_complete(runtime)

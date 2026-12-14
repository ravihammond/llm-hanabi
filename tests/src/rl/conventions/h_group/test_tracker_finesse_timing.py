"""Keep delayed finesse timing consistent through real seeded boundaries."""

import pytest

from hanabi_live.profiler_notes import format_card_note
from rl.hsm_profiler.snapshot_display import card_notes

from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    advance_following,
    assert_runtime_complete,
    original_stage,
    runtime_for,
)


def _seed_zero_runtime(boundary):
    """Replay the approved seed-zero prefix through the real profiler runtime.

    Args:
        boundary: Number of actual moves to replay from the reported history.

    Returns:
        The real runtime at that boundary, ready for preview or selected play.
    """
    # These are actual selected actions, not supplied inference permissions.
    actions = (28, 7, 9, 4, 14, 46, 4, 12, 5, 26, 16, 5, 0, 7, 4, 23, 31, 6, 2)
    runtime = runtime_for(5)
    runtime.reset(0)
    for action in actions[:boundary]:
        runtime.advance(action)
        assert_runtime_complete(runtime)
    return runtime


@pytest.mark.jax
def test_seed_zero_yellow_connection_keeps_its_ordinary_prompt():
    """Preserve the existing Yellow Prompt when no new finesse is proposed."""
    # These six actual moves establish Y2 and a later Y3 Prompt. A clue to
    # Emily's Y4 must keep that Prompt even though Y3 can eventually play.
    snapshot = _seed_zero_runtime(6).snapshot()
    clue = next(action for action in snapshot["actions"] if action["action_id"] == 19)
    assert clue["follows"] is True
    assert clue["prompt_route"] is True
    assert clue["direct_route"] is False
    assert clue["finesse_route"] is False


@pytest.mark.jax
def test_seed_zero_white_beliefs_keep_the_established_lower_focus():
    """Keep Cathy's White Two and the original side-card duplication evidence."""
    # Bob sees the focused W2. A conditional delayed response cannot manufacture
    # a higher W3 interpretation and release its existing W2 copy certificate.
    cards = _seed_zero_runtime(11).snapshot()["hands"][2]["cards"]
    for slot in (1, 2):
        assert cards[slot]["meanings"]["good_touch"] == ["W3", "W4", "W5"]
        assert cards[slot]["meanings"]["duplicated"] == ["W1", "W2"]
        assert cards[slot]["note_identities"] == ["W3", "W4", "W5"]

    assert cards[3]["meanings"]["good_touch"] == ["W2"]
    assert cards[3]["meanings"]["play"] == ["W2"]
    assert cards[3]["meanings"]["duplicated"] == ["W1"]
    assert cards[3]["note_identities"] == ["W2"]


@pytest.mark.jax
def test_seed_zero_red_clue_keeps_only_its_delayed_two_reading():
    """Keep Emily's legal delayed Red Two clue without a spurious Red Three."""
    # The giver sees Cathy's actual R2. Bob's matching blind R2 cannot justify
    # pretending that the focus is R3 after Emily's established R1 completes.
    snapshot = _seed_zero_runtime(19).snapshot()
    clue = next(action for action in snapshot["actions"] if action["action_id"] == 18)
    assert clue["follows"] is True
    assert clue["direct_route"] is True
    assert clue["prompt_route"] is False
    assert clue["finesse_route"] is False
    assert clue["meaning_identities"] == {"delayed_play": ["R2"]}


@pytest.mark.jax
def test_seed_three_new_finesse_cannot_establish_a_later_yellow_prompt():
    """Keep Bob's White and Blue readings without a self-justifying Yellow chain."""
    # These actual moves leave Cathy holding ambiguous Twos. Alice's imagined
    # blind Y1 cannot turn a later Y2 Prompt into an already established Play.
    runtime = runtime_for(5)
    runtime.reset(3)
    for action in (43, 29, 12, 5, 4, 47, 0, 2, 29, 4, 0, 0, 2, 17, 21, 13, 7, 7):
        runtime.advance(action)
        assert_runtime_complete(runtime)
    before = runtime.snapshot()
    clue = next(row for row in before["actions"] if row["action_id"] == 40)
    assert clue["follows"] is True
    assert clue["direct_route"] is True
    assert clue["finesse_route"] is False
    assert clue["meaning_identities"]["delayed_play"] == ["W3"]
    white = next(row for row in before["actions"] if row["action_id"] == 21)
    assert white["follows"] is True
    assert white["meaning_identities"]["delayed_play"] == ["W3"]
    group = int(runtime.state.clues.count[0])
    assert runtime.advance(40) == {"follows": True, "violations": False}
    assert_runtime_complete(runtime)

    # Inspect the returned original bank as well as its eventual canonical
    # projection: suppressing a note must not leave the rejected route alive.
    routes = runtime.state.clues.play_routes
    yellow = routes.identities[0, :, group] == 7
    assert not bool((routes.alive[0, :, group] & yellow).any())
    advance_following(runtime, (5,))
    after = runtime.snapshot()
    assert after["boundary"] == 20
    assert after["observer_seat"] == 0
    focus = after["hands"][1]["cards"][0]
    assert focus["card_id"] == before["hands"][1]["cards"][0]["card_id"]
    assert focus["meanings"]["good_touch"] == ["W3", "B3"]
    assert focus["meanings"]["play"] == ["W3", "B3"]
    assert focus["note_identities"] == ["W3", "B3"]
    assert focus["ready"]["play"] == ["W3"]


@pytest.mark.jax
def test_seed_zero_rank_three_cannot_reverse_finesse_cathy_after_emilys_one():
    """Reject the delayed R3 whose blind R2 response comes after Bob's turn."""
    # Emily's R1 starts the clock. Alice and then Bob act before Cathy, so
    # the Three clue cannot create a blind R2 duty even with known focus rank.
    runtime = _seed_zero_runtime(19)
    before = runtime.snapshot()
    clue = next(row for row in before["actions"] if row["action_id"] == 35)
    assert clue["follows"] is False
    assert clue["violations"] is True
    assert clue["finesse_route"] is False
    assert "R3" not in clue.get("meaning_identities", {}).get("delayed_play", [])
    focus = before["hands"][1]["cards"][0]["card_id"]
    blind = before["hands"][2]["cards"][3]["card_id"]

    # The real selected update keeps the same verdict and adds literal rank
    # information without retaining the rejected higher interpretation.
    assert runtime.advance(35) == {"follows": False, "violations": True}
    assert_runtime_complete(runtime)
    after = runtime.snapshot()
    cards = {card["card_id"]: card for hand in after["hands"] for card in hand["cards"]}
    assert "R3" not in cards[focus]["meanings"]["play"]
    assert "R2" not in cards[blind]["meanings"]["finesse"]
    assert "R2" not in cards[blind]["ready"]["finesse"]


@pytest.mark.jax
def test_seed_one_rank_three_cannot_wait_for_emilys_second_green_turn():
    """Reject the actual G3 clue when Emily owns both G1 and blind G2."""
    # The existing immediate Red reading cannot authorize the actual Green
    # focus. Bob's intervening turn excludes Emily's second Green response.
    runtime = runtime_for(5)
    runtime.reset(1)
    for action in (28, 4, 21, 45, 7, 6, 5, 33):
        runtime.advance(action)
        assert_runtime_complete(runtime)
    before = runtime.snapshot()
    clue = next(row for row in before["actions"] if row["action_id"] == 40)
    assert clue["follows"] is False
    assert clue["violations"] is True
    assert "G3" not in clue.get("meaning_identities", {}).get("delayed_play", [])

    # Rejecting Green does not remove coherent receiver interpretations. The
    # ordinary literal update still leaves Bob's possible original Red reading.
    assert runtime.advance(40) == {"follows": False, "violations": True}
    assert_runtime_complete(runtime)
    after = runtime.snapshot()
    focus = after["hands"][1]["cards"][3]
    assert focus["card_id"] == 23
    assert "G3" not in focus["meanings"]["play"]
    assert after["hands"][4]["cards"][3]["ready"]["finesse"] == []


def _seed_fourteen_boundary():
    """Replay the reported six moves without supplying convention premises.

    Returns:
        Genuine Bob boundary carrying the original White connection cards.
    """
    # Each selected update owns its verdict and returned state. The reported
    # setup does not need an assumed Follow verdict to establish its facts.
    runtime = runtime_for(5)
    runtime.reset(14)
    for action in (20, 28, 5, 4, 9, 6):
        runtime.advance(action)
        assert_runtime_complete(runtime)
    return runtime


def _assert_shared_white_prefix(state, focus, prerequisite, blind):
    """Keep Cathy's lower and higher readings behind the same original White One.

    Args:
        state: Returned tracker state after the actual White clue.
        focus: Cathy's original focused White Three.
        prerequisite: Cathy's original established White One.
        blind: Alice's original blind White Two.
    """
    # Cathy can read her focus as W2 or W3. Both readings must retain W1
    # before opening their shared W2 response window.
    lower = original_stage(state, 2, focus, 16, 15)
    higher = original_stage(state, 2, focus, 17, 15)
    assert lower == higher == {
        "role": 1,
        "candidates": (prerequisite,),
        "done": False,
        "fulfilled_by": -1,
    }

    # The same original Alice card precedes the receiver's fallback. Looking
    # at retained membership checks the dependency without inventing a route.
    lower = original_stage(state, 2, focus, 16, 16)
    higher = original_stage(state, 2, focus, 17, 16)
    assert lower == higher
    assert lower["role"] == 3
    assert blind in lower["candidates"]
    assert lower["candidates"][-1] == focus
    assert lower["done"] is False

    # A turn before W1 completes cannot consume either reading's W2 window.
    group = state.clues.focus_card_ids[0, 2].tolist().index(focus)
    routes = state.clues.play_routes
    for lane, identity in enumerate(routes.identities[0, 2, group].tolist()):
        if identity in (16, 17):
            stage = routes.stage_identity_masks[0, 2, group, lane].tolist().index(1 << 16)
            assert int(routes.cursor[0, 2, group, lane, stage]) == 0


def _postpone_white_one(runtime, focus, prerequisite, blind):
    """Carry the original White connection through a real postponed rotation.

    Args:
        runtime: Actual Cathy boundary after Bob's White clue.
        focus: Cathy's original White Three.
        prerequisite: Cathy's original White One.
        blind: Alice's original White Two.
    """
    # Cathy instead clues Emily's playable Y3. Donald's unrelated discard
    # restores a clue token; its incidental convention verdict is not a premise.
    for action in (14, 0, 38):
        runtime.advance(action)
        assert_runtime_complete(runtime)
    waiting = runtime.snapshot()
    assert waiting["boundary"] == 10
    assert waiting["observer_seat"] == 0
    alice = waiting["hands"][0]["cards"][3]
    assert alice["card_id"] == blind
    assert alice["meanings"]["finesse"] == ["W2"]
    assert alice["note_identities"] == ["W2"]
    assert format_card_note(alice) == "[f][p2]"
    assert alice["ready"]["finesse"] == []
    assert blind not in [card["card_id"] for card in waiting["required_finesse_cards"]]
    play = next(row for row in waiting["actions"] if row["action_id"] == 7)
    assert play["rules"]["finesse_response"]["follows"] is False
    assert play["violations"] is True

    # Alice and Bob repeat the safe One clue. Cathy now reaches another turn
    # with both focus readings and their original prerequisite still pending.
    advance_following(runtime, (33, 28))
    waiting = runtime.snapshot()
    assert waiting["boundary"] == 12
    assert waiting["observer_seat"] == 2
    cathy = waiting["hands"][2]["cards"][1]
    assert cathy["card_id"] == focus
    assert cathy["meanings"]["play"] == ["W2", "W3"]
    assert cathy["ready"]["play"] == []
    _assert_shared_white_prefix(runtime.state, focus, prerequisite, blind)


@pytest.mark.jax
def test_seed_fourteen_white_clue_retains_the_receiver_owned_prerequisite():
    """Accept Bob's White clue while Cathy and Alice wait for Cathy's White One."""
    # Replay the reported game through actual selected updates. Incidental
    # setup verdicts supply no assumed permissions to the incoming clue.
    runtime = _seed_fourteen_boundary()
    before = runtime.snapshot()
    assert before["boundary"] == 6
    assert before["observer_seat"] == 1
    cathy = before["hands"][2]["cards"]
    alice = before["hands"][0]["cards"]
    assert cathy[1]["physical_identity"] == "W3"
    assert cathy[2]["physical_identity"] == "W1"
    assert alice[3]["physical_identity"] == "W2"
    focus, prerequisite, blind = (
        cathy[1]["card_id"], cathy[2]["card_id"], alice[3]["card_id"])
    clue = next(action for action in before["actions"] if action["action_id"] == 11)
    assert clue["legal"] is True
    assert clue["follows"] is True
    assert clue["violations"] is False
    assert clue["finesse_route"] is True
    assert clue["focus"] == [{"card_id": focus, "seat": 2, "hand_slot": 1}]

    # The selected verdict must agree with the canonical preview. Cathy's
    # genuine next boundary then exposes both waiting focus interpretations.
    assert runtime.advance(11) == {
        "follows": clue["follows"], "violations": clue["violations"]}
    assert_runtime_complete(runtime)
    after = runtime.snapshot()
    assert after["boundary"] == 7
    assert after["observer_seat"] == 2
    focused = after["hands"][2]["cards"][1]
    assert focused["card_id"] == focus
    assert focused["meanings"]["play"] == ["W2", "W3"]
    assert focused["ready"]["play"] == []
    _assert_shared_white_prefix(runtime.state, focus, prerequisite, blind)

    # Cathy sees Alice's original connection even while her own W1 must wait.
    # The same canonical record supplies its existing label and compact note.
    alice = after["hands"][0]["cards"][3]
    assert alice["observed_finesse"] == ["W2"]
    assert alice["note_identities"] == ["W2"]
    assert alice["ready"]["finesse"] == []
    assert format_card_note(alice) == "[f][p2]"
    assert any(note["label"] == "Finesse" and note.get("observation")
               for note in card_notes(alice))


@pytest.mark.jax
@pytest.mark.parametrize("response", (6, 14), ids=("play-white-one", "postpone-white-one"))
def test_seed_fourteen_donald_keeps_the_visible_white_finesse(response):
    """Keep Alice's W2 note after either genuine response from Cathy.

    Args:
        response: Cathy plays her W1 or clues Emily's Yellow card instead.
    """
    # Both public histories retain Alice's original card; neither identifies
    # Donald's hidden newest card as W2 just because it could fill that window.
    runtime = _seed_fourteen_boundary()
    advance_following(runtime, (11, response))
    snapshot = runtime.snapshot()
    assert snapshot["boundary"] == 8
    assert snapshot["observer_seat"] == 3
    alice = snapshot["hands"][0]["cards"][3]
    assert alice["observed_finesse"] == ["W2"]
    assert alice["note_identities"] == ["W2"]
    assert format_card_note(alice) == "[f][p2]"
    cathy = snapshot["hands"][2]["cards"][1]
    assert cathy["meanings"]["play"] == ["W2", "W3"]
    assert cathy["note_identities"] == ["W2", "W3"]
    for card in snapshot["hands"][3]["cards"]:
        assert not card.get("observed_finesse")
        assert card["note_identities"] != ["W2"]


@pytest.mark.jax
def test_seed_fourteen_postponed_white_one_activates_the_original_finesse():
    """Wait a complete rotation, then play the original White chain in order."""
    # Keep references from the canonical boundary before any new clue or draw.
    runtime = _seed_fourteen_boundary()
    before = runtime.snapshot()
    cathy = before["hands"][2]["cards"]
    focus, prerequisite = cathy[1]["card_id"], cathy[2]["card_id"]
    blind = before["hands"][0]["cards"][3]["card_id"]
    advance_following(runtime, (11,))
    _postpone_white_one(runtime, focus, prerequisite, blind)

    # Cathy finally plays W1. Donald repeats Yellow to Emily, who plays Y3;
    # their real responses leave Alice's original W2 ready at her next turn.
    advance_following(runtime, (6, 9, 7))
    responding = runtime.snapshot()
    assert responding["boundary"] == 15
    assert responding["observer_seat"] == 0
    alice = responding["hands"][0]["cards"][3]
    assert alice["card_id"] == blind
    assert alice["ready"]["finesse"] == ["W2"]
    assert alice["note_identities"] == ["W2"]
    assert format_card_note(alice) == "[f][p2]"
    play = next(row for row in responding["actions"] if row["action_id"] == 7)
    assert play["rules"]["finesse_response"]["follows"] is True
    assert play["follows"] is True
    assert blind in [card["card_id"] for card in responding["required_finesse_cards"]]
    advance_following(runtime, (7,))

    # Bob's unrelated discard advances the real turn. Cathy can now play her
    # original W3, which did not move when her W1 left the later hand slot.
    runtime.advance(0)
    assert_runtime_complete(runtime)
    finishing = runtime.snapshot()
    assert finishing["boundary"] == 17
    assert finishing["observer_seat"] == 2
    cathy = finishing["hands"][2]["cards"][1]
    assert cathy["card_id"] == focus
    assert cathy["ready"]["play"] == ["W3"]
    assert finishing["board"]["fireworks"]["W"] == 2
    advance_following(runtime, (5,))
    assert runtime.snapshot()["board"]["fireworks"]["W"] == 3

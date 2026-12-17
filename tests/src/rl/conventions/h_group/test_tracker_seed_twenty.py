"""Follow the green and red connections and white receiver beliefs in seed twenty."""

import pytest

from hanabi_live.profiler_notes import format_card_note
from tests.src.rl.conventions.h_group.test_tracker_seed_five_recovery import (
    _cards,
    _observer_snapshots,
)
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    advance_following,
    assert_runtime_complete,
    original_stage,
    runtime_for,
    seeded_scenario_with_exchange,
)


GREEN_PREFIX = (33, 10, 5, 15)
COMPLETE_PREFIX = GREEN_PREFIX + (18, 5, 21)
RED_PREFIX = COMPLETE_PREFIX + (4, 22, 6, 8)


@pytest.mark.jax
def test_conditional_finesse_keeps_alices_visible_green_four_fresh():
    """Focus the newer green when Donald passes his possible G2 response."""
    runtime = runtime_for(5)
    runtime.reset(20)
    advance_following(runtime, GREEN_PREFIX[:2])

    # Cathy can still imagine Donald supplying G2. The other green in her
    # hand already has a useful G3 reading, independent of that response.
    cathy = runtime.snapshot()["hands"][2]["cards"]
    assert cathy[0]["meanings"]["play"] == ["G2", "G3"]
    assert cathy[3]["meanings"]["good_touch"] == ["G3"]
    advance_following(runtime, (5,))
    assert runtime.state.ready.role_masks[0, 2, 2, 0, 0] == (1 << 11) | (1 << 12)
    window = original_stage(runtime.state, 2, focus=8, identity=12, required=11)
    assert window["role"] == 3
    assert 3 in window["candidates"] and 8 in window["candidates"]

    # Alice's visible G4 cannot be a G2 Finesse. Both greens are new, so
    # all observers should identify her newer original as Donald's focus.
    alice = runtime.snapshot()["hands"][0]["cards"]
    assert alice[3]["physical_identity"] == "G4"
    advance_following(runtime, (15,))
    assert runtime.state.clues.focus_card_ids[0, :, 2].tolist() == [alice[3]["card_id"]] * 5


@pytest.mark.jax
def test_cathys_green_play_leaves_the_other_original_for_the_prompt():
    """Connect G4 through two originals without losing the later red response."""
    runtime = runtime_for(5)
    runtime.reset(20)
    advance_following(runtime, GREEN_PREFIX)

    # Once card 8 supplies G2, its other possible identity cannot supply G3.
    play = original_stage(runtime.state, 2, focus=3, identity=13, required=11)
    prompt = original_stage(runtime.state, 2, focus=3, identity=13, required=12)
    assert (play["role"], play["candidates"]) == (1, (8,))
    assert (prompt["role"], prompt["candidates"]) == (2, (11,))
    assert not runtime.state.ready.simplified.any()

    # Alice answers Emily's red clue with R1, confirming Cathy's new R2.
    advance_following(runtime, (18,))
    assert runtime.snapshot()["hands"][0]["cards"][1]["ready"]["finesse"] == ["R1"]
    advance_following(runtime, (5,))
    assert runtime.state.ready.ready_masks[0, 2, 2, 3, 0] == 1 << 1


@pytest.mark.jax
@pytest.mark.parametrize("actions", [(33, 21), COMPLETE_PREFIX])
def test_emilys_hidden_white_one_cannot_rule_out_her_white_two(actions):
    """Keep Cathy's private useful-copy deduction out of Emily's reading.

    Args:
        actions: Either the two clues alone or the complete seed-twenty prefix.
    """
    runtime = runtime_for(5)
    runtime.reset(20)
    advance_following(runtime, actions)
    assert not runtime.state.ready.simplified.any()

    # Cathy sees the W1 and can exclude it from her own One. When she hides
    # Emily's cards, that very deduction can no longer disprove a W2 reading.
    observers = _observer_snapshots(runtime)
    cathy = _cards(observers[2])
    assert "W1" not in cathy[2, 1]["meanings"]["good_touch"]
    focus, side = cathy[4, 2], cathy[4, 1]
    assert focus["meanings"]["play"] == ["W1", "W2"]
    assert focus["meanings"]["good_touch"] == ["W1", "W2"]
    assert side["meanings"]["good_touch"] == ["W2", "W3", "W4", "W5"]
    assert format_card_note(focus) == "p1,p2"
    assert format_card_note(side) == "p2,p3,p4,p5"

    # The selected update must agree with inspection. Emily herself sees B1.
    white = (1 << 15) | (1 << 16)
    assert runtime.state.ready.role_masks[0, 2, 4, 2, 0] == white
    assert runtime.state.ready.good_touch_masks[0, 2, 4, 2] == white
    assert _cards(observers[4])[4, 2]["meanings"]["play"] == ["W1"]


@pytest.mark.jax
def test_cathy_can_play_green_two_and_red_two_but_must_wait_on_green_three():
    """Keep physical possibilities distinct from Cathy's ready permissions."""
    runtime = runtime_for(5)
    runtime.reset(20)
    advance_following(runtime, COMPLETE_PREFIX)
    snapshot = runtime.snapshot()

    # Physical counts still allow either green on either original. Only
    # the connection tells Cathy which to play first.
    expected = (
        (["G2", "G3"], ["G2"], "play", ["G2"]),
        (["Y1", "W1", "B1"], ["Y1", "B1"], "play", ["Y1", "B1"]),
        (["G2", "G3"], ["G3"], "prompt", []),
        (["R1", "R2", "R4"], ["R2"], "play", ["R2"]),
    )
    for card, facts in zip(snapshot["hands"][2]["cards"], expected, strict=True):
        grounded, useful, role, ready = facts
        assert card["grounded"] == grounded
        assert card["meanings"]["good_touch"] == card["meanings"][role] == useful
        assert card["ready"][role] == ready

    # The compact verdict must agree with inspection even for a premature G3.
    actions = snapshot["actions"]
    following = [i for i, action in enumerate(actions) if action["follows"]]
    assert following == [4, 5, 7, 13, 16, 33, 35, 41, 42, 44, 45]
    assert actions[6]["violations"]
    for action in (6, *following):
        runtime.reset(20)
        advance_following(runtime, COMPLETE_PREFIX)
        verdict = runtime.advance(action)
        assert verdict == {key: actions[action][key] for key in ("follows", "violations")}


@pytest.mark.jax
def test_a_visible_focus_cannot_be_restricted_to_incompatible_lower_ranks():
    """Let Alice understand a red clue even when she cannot prove the route."""
    runtime = runtime_for(5)
    runtime.reset(20)

    # Leave Alice's One ambiguous. Donald sees her R1 and Cathy's newly
    # drawn R2 when he clues Emily's R3. Alice cannot prove both suppliers.
    advance_following(runtime, (33, 43, 5, 8))
    clues = runtime.state.clues
    assert clues.accepted[0, 3, 2]
    assert not clues.accepted[0, 0, 2]
    assert clues.interpreted[0, 0, 2]
    assert clues.play_routes.masks[0, 0, 2] == (1 << 0) | (1 << 1)
    assert not clues.play_routes.evidence_allowed[0, 0, 2].any()
    assert not runtime.state.ready.simplified.any()


def _assert_waiting_red_connection(snapshot, *, red_height):
    """Check the delayed Play and Prompt while the red stack catches up.

    Args:
        snapshot: One observer's canonical boundary after Bob's red clue.
        red_height: Expected top rank before or after Cathy plays the Two.
    """
    # The clue identifies the Five immediately. Alice and Bob must both wait
    # for the lower ranks before playing the two newly connected cards.
    cards = _cards(snapshot)
    five, four, three = cards[0, 0], cards[1, 2], cards[1, 1]
    assert (five["card_id"], four["card_id"], three["card_id"]) == (0, 6, 5)
    assert five["meanings"]["good_touch"] == five["meanings"]["play"] == ["R5"]
    assert four["meanings"]["good_touch"] == four["meanings"]["prompt"] == ["R4"]
    assert five["ready"]["play"] == four["ready"]["prompt"] == []
    assert format_card_note(five) == "r5"
    assert format_card_note(four) == "r4"

    # Cathy's R2 makes only Bob's R3 ready.
    assert snapshot["board"]["fireworks"]["R"] == red_height
    if red_height == 1:
        two = cards[2, 2]
        assert two["card_id"] == 20
        assert two["meanings"]["play"] == two["ready"]["play"] == ["R2"]
    assert three["meanings"]["play"] == ["R3"]
    assert three["ready"]["play"] == (["R3"] if red_height == 2 else [])


@pytest.mark.jax
def test_alice_resolves_bobs_red_four_when_he_clues_her_only_useful_red():
    """Keep all five perspectives on the original red chain through Alice's turn."""
    runtime = runtime_for(5)
    runtime.reset(20)
    advance_following(runtime, RED_PREFIX)

    # Bob can see Alice's unique R5. Alice cannot yet explain how he knows R4.
    before = _observer_snapshots(runtime)
    assert _cards(before[0])[1, 2]["meanings"]["good_touch"] == ["R4", "R5"]
    assert _cards(before[1])[1, 2]["meanings"]["good_touch"] == ["R4"]
    assert before[1]["actions"][23]["meaning_identities"] == {"delayed_play": ["R5"]}

    # Bob's clue connects to the existing R2 and R3 Plays, then prompts R4.
    advance_following(runtime, (23,))
    for observer, snapshot in enumerate(_observer_snapshots(runtime)):
        _assert_waiting_red_connection(snapshot, red_height=1)
        for required, role, card_id in ((1, 1, 20), (2, 1, 5), (3, 2, 6)):
            stage = original_stage(
                runtime.state, observer, focus=0, identity=4, required=required)
            assert (stage["role"], stage["candidates"]) == (role, (card_id,))

    # Cathy plays R2, Donald discards, and Emily clues yellow. None of these
    # events releases Bob's Prompt or lets Alice play her Five prematurely.
    for action in (6, 0, 24):
        advance_following(runtime, (action,))
        observers = _observer_snapshots(runtime)
        for snapshot in observers:
            _assert_waiting_red_connection(snapshot, red_height=2)

    alice = observers[0]
    cards = _cards(alice)
    assert cards[0, 0]["grounded"] == ["R1", "R2", "R4", "R5"]
    assert cards[0, 0]["meanings"]["trash"] == ["R1", "R2"]
    assert cards[0, 0]["meanings"]["duplicated"] == ["R4"]
    assert cards[1, 1]["meanings"]["duplicated"] == ["R4"]
    assert cards[1, 2]["meanings"]["duplicated"] == []
    assert [row["action_id"] for row in alice["actions"] if row["follows"]] == [3]

    # Alice discards on chop. If Bob now discards the prompted R4, neither
    # the shifted card nor his new draw can inherit the original response.
    advance_following(runtime, (3,))
    runtime.advance(2)
    assert_runtime_complete(runtime)
    assert runtime.state.hand_card_ids[0, 1, 2:].tolist() == [7, 27]
    assert not runtime.state.ready.role_masks[0, :, 1, :, 1].any()


@pytest.mark.jax
def test_rejected_red_clue_cannot_establish_bobs_prompt():
    """Keep a mistaken reading separate from the giver's original evidence."""
    # Exchange Alice's R5 for an undealt R1. Alice sees the same hands, but
    # Bob can no longer rule out R5 on his side card and now clues Trash.
    game = seeded_scenario_with_exchange(20, seat=0, slot=0, identity=0)
    for action in RED_PREFIX:
        game.advance(action)
    group = int(game.state.clues.count[0])
    assert int(game.state.ready.support_masks[0, 1, 1, 2]) == (1 << 3) | (1 << 4)

    # The rejected clue still marks Alice's red card. It cannot teach an
    # identity to Bob or establish a Prompt in any observer's records.
    result = game.advance(23)
    assert result.violations.tolist() == [True]
    assert result.follows.tolist() == [False]
    assert_runtime_complete(game)
    assert game.state.literal_positive[0, 0]
    assert int(game.state.literal_masks[0, 0]) == 0b11111
    assert not game.state.clues.play_routes.evidence_allowed[0, :, group].any()
    assert not game.state.ready.role_masks[0, :, 1, 2, 1].any()
    assert int(game.state.ready.support_masks[0, 1, 1, 2]) == (1 << 3) | (1 << 4)

"""Verify canonical preset actions against ordinary Hanabi.live action geometry."""

from hanabi_live.action_codec import ActionCodec, decode_action_prefix


def test_preset_actions_keep_card_orders_after_draws_and_clues() -> None:
    """Decode the user's five-player prefix with stable server card orders."""
    # Exercise the preset actions keep card orders after draws and clues scenario and check
    # its observable outcome.
    assert decode_action_prefix([28, 7, 9, 4, 14, 46, 4], num_players=5) == [
        {"type": 3, "target": 1, "value": 1},
        {"type": 0, "target": 7, "value": 0},
        {"type": 2, "target": 3, "value": 1},
        {"type": 0, "target": 12, "value": 0},
        {"type": 2, "target": 1, "value": 1},
        {"type": 3, "target": 4, "value": 4},
        {"type": 0, "target": 4, "value": 0},
    ]


def test_six_player_presets_use_the_live_roster_geometry() -> None:
    """Keep preset translation available without enabling the five-player profiler."""
    # Exercise the six player presets use the live roster geometry scenario and check its
    # observable outcome.
    codec = ActionCodec(6)
    assert codec.decode(57, actor=5) == {"type": 3, "target": 4, "value": 5}


def test_live_actions_preserve_shifted_slots_when_the_deck_is_empty() -> None:
    """Preserve the existing bot/profiler geometry after cards stop being drawn."""
    # Exercise the live actions preserve shifted slots when the deck is empty scenario and
    # check its observable outcome.
    codec = ActionCodec(2, deck_size=10)
    assert codec.encode({"type": 0, "target": 1}, actor=0) == 6
    assert codec.encode({"type": 1, "target": 4}, actor=0) == 3
    assert codec.encode({"type": 0, "target": 0}, actor=0) == 5
    assert codec.encode({"type": 2, "target": 0, "value": 3}, actor=1) == 14
    assert codec.encode({"type": 3, "target": 0, "value": 5}, actor=1) == 19


def test_action_descriptions_leave_boundary_hands_unchanged() -> None:
    """Catalogue inspection never draws or removes the described physical card."""
    # Exercise the action descriptions leave boundary hands unchanged scenario and check its
    # observable outcome.
    from hanabi_live.action_codec import describe_action

    codec = ActionCodec(5)
    hands = tuple(tuple(hand) for hand in codec.hands)
    assert describe_action(4, actor=1, hands=hands) == {
        "type": 0,
        "target": 4,
        "value": 0,
    }
    assert describe_action(0, actor=1, hands=hands) == {
        "type": 1,
        "target": 4,
        "value": 0,
    }
    assert describe_action(11, actor=1, hands=hands) == {
        "type": 2,
        "target": 2,
        "value": 4,
    }
    assert describe_action(12, actor=1, hands=hands) == {
        "type": 2,
        "target": 2,
        "value": 3,
    }
    assert describe_action(32, actor=1, hands=hands) == {
        "type": 3,
        "target": 2,
        "value": 5,
    }
    assert hands[1] == (4, 5, 6, 7)
    assert codec.decode(4, actor=1) == {"type": 0, "target": 4, "value": 0}
    assert codec.hands[1] == [5, 6, 7, 20]

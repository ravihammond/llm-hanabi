"""Check that shared convention scenarios use a consistent real authority."""

from collections import Counter

import jax
import numpy as np
import pytest

from rl.game.game_layout import extract_deck_order
from tests.src.rl.conventions.h_group import assertion_support, scenario_support


@pytest.mark.jax
def test_arranged_deal_preserves_every_physical_copy():
    """Arrange known hands while leaving exactly the unused standard copies."""
    # These independent seat hands include every unique five exactly once.
    hands = {
        0: (0, 5, 10, 15, 20),
        1: (1, 6, 11, 16, 21),
        2: (4, 9, 14, 19, 24),
    }
    authority = scenario_support.arranged_authority(3, hands)

    # The environment deals the supplied prefix and clears it from its deck.
    physical = np.asarray(authority.player_hands).reshape(3, 5, 25)
    assert np.argmax(physical, axis=-1).tolist() == list(map(list, hands.values()))
    assert int(authority.deck.sum()) == 35
    assert int(authority.num_cards_dealt) == 15
    assert not np.asarray(authority.deck[:15]).any()

    # Rejoining hands and deck must recover the actual standard 50-card supply.
    full = extract_deck_order(authority, num_players=3, hand_size=5)
    counts = Counter(5 * color + rank for color, rank in full)
    assert [counts[identity] for identity in range(25)] == [3, 2, 2, 2, 1] * 5
    assert authority.num_cards_dealt.dtype == np.dtype("int32")
    assert authority.terminal.dtype == np.dtype("bool")


@pytest.mark.jax
def test_selected_transition_keeps_reveal_and_replacement_ids_separate():
    """Carry the actual update while giving the replacement its own clean ID."""
    # An unsupported opening play still reveals R1 and draws an original new card.
    scenario = scenario_support.Scenario(
        2, {0: (0, 5, 10, 15, 20), 1: (1, 6, 11, 16, 21)})
    original = scenario.state
    update = scenario.advance(5)

    # The selected verdict precedes learning, while the real game owns movement.
    assert update.follows.tolist() == [False]
    assert update.violations.tolist() == [True]
    assert scenario.state is update.next_state
    assert original.hand_card_ids[0, 0].tolist() == [0, 1, 2, 3, 4]
    assert scenario.state.hand_card_ids[0, 0].tolist() == [1, 2, 3, 4, 10]
    assert int(scenario.state.revealed_identities[0, 0]) == 0
    assertion_support.assert_card_facts(
        scenario.state, 0, 10, literal=(1 << 25) - 1, positive=False)
    assert not scenario.state.ready.role_masks[0, :, 0, -1].any()
    assert int(scenario.authority.fireworks[0, 0].sum()) == 1
    assert int(scenario.authority.num_cards_dealt[0]) == 11


@pytest.mark.jax
def test_initial_roster_permutation_preserves_physical_seats_and_moves():
    """Assign a real roster permutation before the same physical deal advances."""
    # The actual initial authority maps physical Alice to roster player one.
    scenario = scenario_support.Scenario(2, {
        0: (0, 5, 10, 15, 20),
        1: (1, 6, 11, 16, 21),
    }, draws=(24,), roster_by_seat=(1, 0))
    before = scenario.authority
    assert before.seat_order.tolist() == [[1, 0]]
    assert int(np.argmax(np.asarray(before.cur_player_idx[0]))) == 0
    assert scenario.state.hand_card_ids[0].tolist() == [
        [0, 1, 2, 3, 4], [5, 6, 7, 8, 9],
    ]
    raw = jax.tree.map(lambda value: value[0], before)
    deck = extract_deck_order(raw, num_players=2, hand_size=5)
    counts = Counter(5 * color + rank for color, rank in deck)
    assert [counts[identity] for identity in range(25)] == [3, 2, 2, 2, 1] * 5

    # Scenario must send the action to roster one while moving physical seat zero.
    update = scenario.advance(5)
    assert update.follows.tolist() == [False]
    assert update.violations.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]
    assert update.unresolved.tolist() == [False]
    assert scenario.authority.seat_order.tolist() == [[1, 0]]
    assert int(np.argmax(np.asarray(scenario.authority.cur_player_idx[0]))) == 1
    assert scenario.state.hand_card_ids[0].tolist() == [
        [1, 2, 3, 4, 10], [5, 6, 7, 8, 9],
    ]
    assert int(scenario.state.revealed_identities[0, 0]) == 0
    assert int(scenario.authority.fireworks[0, 0].sum()) == 1
    assert int(np.argmax(np.asarray(scenario.authority.player_hands[0, 0, 4]))) == 24


@pytest.mark.jax
def test_unspecified_hands_preserve_reserved_unique_cards():
    """Fill other seats without taking copies reserved for a later recipient."""
    # Every rank five is reserved before the earlier seats receive filler cards.
    authority = scenario_support.arranged_authority(
        3, {2: (4, 9, 14, 19, 24)})
    physical = np.argmax(np.asarray(authority.player_hands).reshape(3, 5, 25), -1)
    assert physical[2].tolist() == [4, 9, 14, 19, 24]
    assert not np.any(physical[:2] % 5 == 4)

    # Missing seats are filled from the same actual supply, never invented cards.
    full = extract_deck_order(authority, num_players=3, hand_size=5)
    counts = Counter(5 * color + rank for color, rank in full)
    assert [counts[identity] for identity in range(25)] == [3, 2, 2, 2, 1] * 5


@pytest.mark.jax
def test_draw_prefix_is_reserved_before_filler_and_drawn_by_the_authority():
    """Deal a valid game while reserving its unique B5 for the next real draw."""
    # A requested draw cannot be consumed while the unspecified seat is filled.
    scenario = scenario_support.Scenario(
        2, {0: (0, 5, 10, 15, 20)}, draws=(24,))
    before = scenario.authority
    physical = np.asarray(before.player_hands).reshape(1, 2, 5, 25)
    assert not physical[..., 24].any()
    assert int(np.argmax(np.asarray(before.deck[0, 10]).reshape(25))) == 24

    # The complete original deck still has exactly the standard copy counts.
    raw = jax.tree.map(lambda value: value[0], before)
    full = extract_deck_order(raw, num_players=2, hand_size=5)
    counts = Counter(5 * color + rank for color, rank in full)
    assert [counts[identity] for identity in range(25)] == [3, 2, 2, 2, 1] * 5

    # JAXMARL draws the reserved card; no fixture edits the resulting hand.
    update = scenario.advance(5)
    assert update.follows.tolist() == [False]
    assert update.violations.tolist() == [True]
    assert int(np.argmax(np.asarray(scenario.authority.player_hands[0, 0, 4]))) == 24
    assert int(scenario.state.hand_card_ids[0, 0, 4]) == 10
    assert int(scenario.state.literal_masks[0, 10]) == (1 << 25) - 1
    assert not bool(scenario.state.literal_positive[0, 10])


@pytest.mark.parametrize(
    ("hands", "draws", "roster", "message"),
    (
        ({0: (24, 24, 0, 5, 10)}, (), None, "exceed the standard copies"),
        ({0: (0, 5, 10, 15)}, (), None, "standard hand size"),
        ({2: (0, 5, 10, 15, 20)}, (), None, "actual physical seats"),
        ({}, (0,) * 41, None, "undealt deck length"),
        ({}, (), (0, 0), "complete seat permutation"),
    ),
    ids=("over-copy", "hand-width", "seat", "draw-length", "roster"),
)
def test_invalid_arrangements_fail_before_an_authority_can_be_initialized(
        hands, draws, roster, message):
    """Reject each malformed deal at the shared fixture's input boundary.

    Args:
        hands: Deliberately invalid seats, width or physical-copy allocation.
        draws: Reserved draw sequence, optionally exceeding the undealt length.
        roster: Optional invalid initial physical-seat permutation.
        message: Independent description of the violated arrangement contract.
    """
    # These guards precede JAXMARL reset and HSM initialization. A rejected
    # fixture must not quietly turn an impossible requested deal into filler.
    with pytest.raises(ValueError, match=message):
        scenario_support.arranged_authority(
            2, hands, draws=draws, roster_by_seat=roster)


@pytest.mark.jax
@pytest.mark.parametrize(
    "control", ("opening-discard", "negative-id", "out-of-range-id", "terminal"))
def test_rejected_scenario_moves_preserve_state_authority_and_random_key(control):
    """Stop invalid movement before either authority or tracker can advance.

    Args:
        control: Actual illegal action, invalid ID or explicit terminal guard input.
    """
    # The shared fixture owns genuine legality. Its eight-token opening forbids
    # discarding, while negative and past-end IDs are not environment actions.
    scenario = scenario_support.Scenario(
        2, {0: (0, 5, 10, 15, 20), 1: (1, 6, 11, 16, 21)})
    action = {"opening-discard": 0, "negative-id": -1,
              "out-of-range-id": scenario.environment.num_moves, "terminal": 10}[control]
    if control == "terminal":
        # This is deliberately supplied upstream terminal input, not a claimed
        # completed history. The clue is legal before only that flag changes.
        raw = jax.tree.map(lambda value: value[0], scenario.authority)
        legal = scenario.environment.get_legal_moves(raw)["agent_0"]
        assert bool(legal[action])
        scenario.authority = scenario.authority.replace(
            terminal=np.ones((1,), np.bool_))
    original = [np.asarray(leaf).copy() for leaf in jax.tree.leaves(
        (scenario.state, scenario.authority, scenario.key))]

    # Rejection must happen before an environment step, selected learning or
    # random-key split; compare the entire returned input boundary, not one ID.
    with pytest.raises(ValueError, match="Illegal scenario action"):
        scenario.advance(action)
    actual = jax.tree.leaves((scenario.state, scenario.authority, scenario.key))
    for before, after in zip(original, actual, strict=True):
        np.testing.assert_array_equal(before, after)


@pytest.mark.jax
@pytest.mark.parametrize("players", (2, 3, 4, 5))
def test_shared_authority_transition_preserves_roster_and_normalized_scalars(players):
    """Move the actual acting roster through the reusable physical adapter.

    Args:
        players: Every supported standard topology and its actual hand width.
    """
    # Arrange a nonidentity roster and reserve B5 for the actual next draw.
    # This exercises the adapter independently of an HSM classification.
    hand = 5 if players < 4 else 4
    roster = (1, 0) + tuple(range(2, players))
    raw = scenario_support.arranged_authority(
        players, {0: (0, 5, 10, 15, 20)[:hand], 1: (1, 6, 11, 16, 21)[:hand]},
        draws=(24,), roster_by_seat=roster)
    before = jax.tree.map(lambda value: value[None], raw)
    key = jax.random.PRNGKey(7)
    after, next_key = scenario_support.advance_authority(before, hand, key)

    # Physical seat zero owns the successful Red1 despite being roster one.
    # Every strong scalar retains its signature across reset and movement.
    assert before.seat_order.tolist() == after.seat_order.tolist() == [list(roster)]
    assert before.turn.tolist() == [0] and after.turn.tolist() == [1]
    assert after.cur_player_idx.tolist() == [[0, 1] + [0] * (players - 2)]
    assert int(after.fireworks[0, 0].sum()) == 1
    assert int(after.player_hands[0, 0, -1].argmax()) == 24
    assert int(after.num_cards_dealt[0]) == players * hand + 1
    assert not np.array_equal(key, next_key)
    integers = ("num_cards_dealt", "num_cards_discarded", "last_round_count", "turn", "score")
    for authority in (before, after):
        for name in integers + ("terminal", "out_of_lives", "bombed"):
            value = getattr(authority, name)
            assert value.shape == (1,)
            assert value.dtype == np.dtype("int32" if name in integers else "bool")
            assert not value.weak_type


@pytest.mark.jax
def test_runtime_deals_share_topology_operations_without_sharing_game_state():
    """Reuse wrappers while keeping each arranged physical game independent."""
    # Only two physical cards change between valid initial runtime inputs.
    # No deck, seed or action becomes part of a newly created JIT closure.
    first = scenario_support.Scenario(
        2, {0: (0, 5, 10, 15, 20), 1: (1, 6, 11, 16, 21)})
    second = scenario_support.Scenario(
        2, {0: (24, 5, 10, 15, 20), 1: (1, 6, 11, 16, 21)})
    assert first.operations is second.operations
    original = [np.asarray(value).copy()
                for value in jax.tree.leaves((second.state, second.authority))]

    # Advancing one holder carries only its returned next_state. The other
    # instance keeps every physical and convention input, despite shared code.
    selected = first.advance(5)
    assert first.state is selected.next_state
    assert int(first.authority.turn[0]) == 1
    assert int(second.authority.turn[0]) == 0
    actual = jax.tree.leaves((second.state, second.authority))
    for before, after in zip(original, actual, strict=True):
        np.testing.assert_array_equal(before, after)

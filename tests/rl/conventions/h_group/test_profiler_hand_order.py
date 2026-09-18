# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check how profiler displays order players' hands.

Build fake states with reversed roster order and compare physical hand rows and
belief rows across every acting seat. Verify that requested rotation starts at
the chosen seat while the default display keeps physical seat order.
"""

import types

import numpy as np
import pytest

from rl import hanabi_render
from rl.conventions.h_group.profiler import report as report_lib
from rl.conventions.h_group.profiler import report_text

_SEAT_ORDERS = (
    (0, (0, 1)),
    (1, (1, 0)),
    (0, (0, 1, 2)),
    (1, (1, 2, 0)),
    (2, (2, 0, 1)),
    (0, (0, 1, 2, 3)),
    (1, (1, 2, 3, 0)),
    (2, (2, 3, 0, 1)),
    (3, (3, 0, 1, 2)),
    (0, (0, 1, 2, 3, 4)),
    (1, (1, 2, 3, 4, 0)),
    (2, (2, 3, 4, 0, 1)),
    (3, (3, 4, 0, 1, 2)),
    (4, (4, 0, 1, 2, 3)),
)
_NAMES = ("Alice", "Bob", "Cathy", "Donald", "Emily")


def _display_inputs(
    num_players: int, acting_seat: int
) -> tuple[types.SimpleNamespace, types.SimpleNamespace]:
    """Build fake display inputs with identifiable cards at every seat.

    Choose the standard hand size, give each seat cards of its own color, and
    reverse the roster mapping. Mark the requested actor while leaving clues,
    fireworks, and score at reset values.

    Args:
        num_players: Number of seats, from two through five.
        acting_seat: Physical seat to mark as the current player.

    Returns:
        A tuple (environment, state) of SimpleNamespace objects for text
        rendering.
    """

    # Give every physical seat distinctive cards so display rotation can be observed.
    hand_size = 5 if num_players < 4 else 4
    env = types.SimpleNamespace(
        num_agents=num_players,
        hand_size=hand_size,
        num_colors=5,
        num_ranks=5,
        max_info_tokens=8,
        max_life_tokens=3,
        color_map=tuple("RYGWB"),
    )
    hands = np.zeros((num_players, hand_size, 5, 5), dtype=int)
    for seat in range(num_players):
        for slot in range(hand_size):
            hands[seat, slot, seat, slot] = 1
    state = types.SimpleNamespace(
        player_hands=hands,
        colors_revealed=np.zeros((num_players, hand_size, 5), dtype=int),
        ranks_revealed=np.zeros((num_players, hand_size, 5), dtype=int),
        card_knowledge=np.ones((num_players, hand_size, 25), dtype=int),
        seat_order=np.arange(num_players)[::-1],
        cur_player_idx=np.eye(num_players, dtype=int)[acting_seat],
        score=0,
        info_tokens=np.ones(8, dtype=int),
        life_tokens=np.ones(3, dtype=int),
        deck=np.ones(50 - num_players * hand_size, dtype=int),
        fireworks=np.zeros((5, 5), dtype=int),
        num_cards_discarded=0,
    )
    return env, state


@pytest.mark.parametrize(("acting_seat", "expected_seats"), _SEAT_ORDERS)
def test_game_state_starts_at_requested_seat(
    acting_seat: int, expected_seats: tuple[int, ...]
) -> None:
    """Check that physical-hand rows start at the requested seat.

    Render a fake game with first_seat set to the parameterized actor. Build the
    complete expected hand text in expected_seats order, including roster
    numbers, card slots, knowledge, and the current-player marker, then compare
    the rows exactly.

    Args:
        acting_seat: Physical seat where rendered hand order should begin.
        expected_seats: Expected rotated seat order; its length also sets the
            player count.
    """

    # Render from the requested seat and compare the resulting hand-row order.
    num_players = len(expected_seats)
    env, state = _display_inputs(num_players, acting_seat)

    rows = hanabi_render.format_profiler_game_state(
        env,
        state,
        turn=7,
        player_names=_NAMES[:num_players],
        first_seat=acting_seat,
    )

    expected = []
    for seat in expected_seats:
        marker = " <- current player" if seat == acting_seat else ""
        expected.append(
            f"{_NAMES[seat]} — Player {state.seat_order[seat]} "
            f"seat {seat}{marker}"
        )
        expected.extend(
            f"  {slot} {env.color_map[seat]}{slot + 1} || XX|RYGWB12345"
            for slot in range(env.hand_size)
        )
    assert rows[5:] == tuple(expected)


def _belief_rows(num_players: int) -> tuple[dict, ...]:
    """Create four identifiable reported cards for each player.

    List cards in physical seat and hand-slot order. Give each card a physical
    color matching its seat and one Grounded note with the corresponding red
    rank.

    Args:
        num_players: Number of player hands to include.

    Returns:
        A tuple of belief dictionaries covering four slots per player.
    """

    # Build four distinguishable card rows for each reported player.
    return tuple(
        {
            "seat": seat,
            "hand_slot": slot,
            "physical": f"{'RYGWB'[seat]}{slot + 1}",
            "notes": ({"label": "Grounded", "possibilities": f"R{slot + 1}"},),
            "literal_clued": False,
            "ready": {"play": [], "prompt": [], "finesse": []},
        }
        for seat in range(num_players)
        for slot in range(4)
    )


def _boundary_report(
    num_players: int, acting_seat: int
) -> report_lib.BoundaryReport:
    """Build a report with reversed roster numbers and fixed beliefs.

    Fill a turn-seven BoundaryReport with named physical seats, the requested
    actor, and the fake belief rows. Leave actions, hands, timing measurements,
    and state-size values empty or zero where this ordering test does not use
    them.

    Args:
        num_players: Number of named physical seats in the report.
        acting_seat: Physical seat to mark as acting.

    Returns:
        A BoundaryReport containing the hand-order test data.
    """

    # Pair fixed beliefs with reversed roster numbers to distinguish roster and seat
    # order.
    names = _NAMES[:num_players]
    report = report_lib.BoundaryReport(
        run_seed=0,
        game_index=0,
        game_seed=0,
        replay_boundary=7,
        num_players=num_players,
        hand_size=4,
        action_count=0,
        turn=7,
        played_actions=(),
        observer_seat=0,
        acting_seat=acting_seat,
        acting_roster_player=num_players - acting_seat - 1,
        player_names_by_seat=names,
        physical_turn_order=names,
        roster_player_by_seat=tuple(reversed(range(num_players))),
        players=tuple(
            {
                "name": name,
                "seat": seat,
                "roster_player": num_players - seat - 1,
            }
            for seat, name in enumerate(names)
        ),
        authority_hands=(),
        game_state_rows=(),
        beliefs=_belief_rows(num_players),
        actions=(),
        snapshot=_hand_snapshot(num_players),
        hsm_state_bytes=0,
        existing_capacity_overflow=False,
        legal_action_count=0,
        hsm_call_count=1,
        timings=dict.fromkeys(
            (
                "initialization",
                "selected_step_compilation",
                "prefix_replay",
                "catalogue_compilation",
                "catalogue_hsm_call",
                "host_projection",
            ),
            0.0,
        ),
    )
    return report


def _hand_snapshot(num_players: int) -> dict:
    """Supply the canonical card values for the hand-order display fixture.

    Args:
        num_players: Number of physical hands represented by the report.

    Returns:
        Explicit semantic fixture values matching the reported card labels.
    """
    # Give the deliberately simple display cards their own semantic coordinates.
    hands = []
    for seat in range(num_players):
        cards = []
        for slot in range(4):
            cards.append({
                "card_id": seat * 4 + slot,
                "hand_slot": slot,
                "physical_identity": f"{'RYGWB'[seat]}{slot + 1}",
                "grounded": [f"R{slot + 1}"],
                "meanings": {name: [] for name in (
                    "good_touch", "play", "prompt", "finesse", "five_save",
                    "two_save", "critical_save", "trash",
                )},
                "ready": {"play": [], "prompt": [], "finesse": []},
                "conditions": [],
                "known_trash": False,
                "literal_clued": False,
            })
        hands.append({"seat": seat, "cards": cards})
    return {
        "boundary": 7, "observer_seat": 0, "hands": hands, "actions": [],
        "board": {}, "early_game_active": True, "actions_available": False,
        "required_finesse_cards": [], "prioritized_finesse_card_id": None,
    }


@pytest.mark.parametrize(("acting_seat", "expected_seats"), _SEAT_ORDERS)
def test_boundary_beliefs_start_with_acting_seat(
    acting_seat: int, expected_seats: tuple[int, ...]
) -> None:
    """Check that belief text rotates hands to the acting seat.

    Render the fake report and compare its complete belief section with hands in
    expected_seats order. Require the correct current-player marker, physical
    card labels, and Grounded notes, while checking that the reported turn-order
    line remains in physical order.

    Args:
        acting_seat: Physical actor whose hand should appear first.
        expected_seats: Expected rotated seat order, also determining the number
            of players.
    """

    # Render the belief rows and check that the acting physical seat appears first.
    num_players = len(expected_seats)
    names = _NAMES[:num_players]
    report = _boundary_report(num_players, acting_seat)
    output = report_text.render_boundary(report)

    belief_section = output.split("BELIEF\n──────\n", 1)[1].split(
        "\nACTIONS", 1
    )[0]
    expected = ["Perspective: Alice"]
    for seat in expected_seats:
        marker = " <- current player" if seat == acting_seat else ""
        expected.append(f"Hand: {names[seat]}{marker}")
        for slot in range(4):
            expected.extend(
                (
                    f"Card {slot} ({'RYGWB'[seat]}{slot + 1}):",
                    f"  Grounded: R{slot + 1}",
                )
            )
    assert [line for line in belief_section.splitlines() if line] == expected
    assert f"Turn order: {' → '.join(names)}" in output


def test_default_hand_order_remains_physical() -> None:
    """Check that default hand displays keep physical seat order.

    Render profiler and compact game-state text for a three-player state whose
    actor is seat two and whose roster is reversed. Omit first_seat and compare
    the three hand headers in seat-zero, seat-one, seat-two order.
    """

    # Use the default display request and retain the original physical seat order.
    env, state = _display_inputs(3, acting_seat=2)
    arguments = {"turn": 7, "player_names": _NAMES[:3]}

    for rows in (
        hanabi_render.format_profiler_game_state(env, state, **arguments),
        hanabi_render.format_compact_game_state(
            env, state, replay_boundary=7, final_round=-1, **arguments
        ),
    ):
        assert [line for line in rows if " — Player " in line] == [
            "Alice — Player 2 seat 0",
            "Bob — Player 1 seat 1",
            "Cathy — Player 0 seat 2 <- current player",
        ]

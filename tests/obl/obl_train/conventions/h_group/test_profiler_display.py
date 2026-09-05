"""Profiler hand ordering through public presentation interfaces."""

from types import SimpleNamespace

import numpy as np
import pytest

from obl.obl_train.conventions.h_group.profiler.report import BoundaryReport
from obl.obl_train.conventions.h_group.profiler.text import render_boundary
from obl.obl_train.hanabi_render import (
    format_compact_game_state,
    format_profiler_game_state,
)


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
) -> tuple[SimpleNamespace, SimpleNamespace]:
    """Build distinct physical hands with nonidentity roster seating."""
    hand_size = 5 if num_players < 4 else 4
    env = SimpleNamespace(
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
    state = SimpleNamespace(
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
    """Hands rotate together with their identities, cards, and actor marker."""
    num_players = len(expected_seats)
    env, state = _display_inputs(num_players, acting_seat)

    rows = format_profiler_game_state(
        env, state, turn=7, player_names=_NAMES[:num_players], first_seat=acting_seat
    )

    expected = []
    for seat in expected_seats:
        marker = " <- current player" if seat == acting_seat else ""
        expected.append(
            f"{_NAMES[seat]} — Player {state.seat_order[seat]} seat {seat}{marker}"
        )
        expected.extend(
            f"  {slot} {env.color_map[seat]}{slot + 1} || XX|RYGWB12345"
            for slot in range(env.hand_size)
        )
    assert rows[5:] == tuple(expected)


@pytest.mark.parametrize(("acting_seat", "expected_seats"), _SEAT_ORDERS)
def test_boundary_beliefs_start_with_acting_seat(
    acting_seat: int, expected_seats: tuple[int, ...]
) -> None:
    """Beliefs follow the actor's circular order while keeping their contents."""
    num_players = len(expected_seats)
    names = _NAMES[:num_players]
    report = BoundaryReport(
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
            {"name": name, "seat": seat, "roster_player": num_players - seat - 1}
            for seat, name in enumerate(names)
        ),
        authority_hands=(),
        game_state_rows=(),
        beliefs=tuple(
            {
                "seat": seat,
                "hand_slot": slot,
                "physical": f"{'RYGWB'[seat]}{slot + 1}",
                "notes": ({"label": "Grounded", "possibilities": f"R{slot + 1}"},),
            }
            for seat in range(num_players)
            for slot in range(4)
        ),
        actions=(),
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

    output = render_boundary(report)

    belief_section = output.split("BELIEF\n──────\n", 1)[1].split("\nACTIONS", 1)[0]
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
    """Existing renderer callers retain seat-zero ordering on Cathy's turn."""
    env, state = _display_inputs(3, acting_seat=2)
    arguments = {"turn": 7, "player_names": _NAMES[:3]}

    for rows in (
        format_profiler_game_state(env, state, **arguments),
        format_compact_game_state(
            env, state, replay_boundary=7, final_round=-1, **arguments
        ),
    ):
        assert [line for line in rows if " — Player " in line] == [
            "Alice — Player 2 seat 0",
            "Bob — Player 1 seat 1",
            "Cathy — Player 0 seat 2 <- current player",
        ]

# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Arrange supplied host facts for report-formatting tests without inference."""

from rl.conventions.h_group import game_topology
from rl.hsm_profiler import report
from rl.hsm_profiler import snapshot_display


def conditional_snapshot() -> dict:
    """Arrange supplied card evidence with separate original blocker references.

    Returns:
        Host-only canonical facts; these do not establish tracker inference.
    """
    # The card identity and current slot differ from each blocker's reference.
    card = {
        "card_id": 15, "hand_slot": 3, "physical_identity": "W1",
        "grounded": ["G2", "W1"], "known_trash": False,
        "literal_clued": False, "literal_candidates": ["G2", "W1"],
        "literal_clues": {"colors": [], "ranks": []}, "note_identities": [],
        "meanings": {name: [] for name in (
            "good_touch", "play", "prompt", "finesse", "five_save",
            "two_save", "critical_save", "trash", "duplicated",
        )},
        "ready": {"play": [], "prompt": [], "finesse": []},
        "conditions": [
            {"meaning": "finesse", "identities": ["W1"], "condition": {
                "kind": "non_response", "card_id": 17,
                "seat": 3, "hand_slot": 1,
            }},
            {"meaning": "finesse", "identities": ["G2"], "condition": {
                "kind": "non_response", "card_id": 18,
                "seat": 2, "hand_slot": 2,
            }},
        ],
    }

    # The report contains no established duty merely because conditions exist.
    return {
        "boundary": 1, "observer_seat": 3, "board": {}, "actions": [],
        "early_game_active": True, "actions_available": False,
        "required_finesse_cards": [], "prioritized_finesse_card_id": None,
        "hands": [{"seat": 4, "cards": [card]}],
    }


def boundary_report(
    snapshot: dict,
    names: tuple[str, ...] = ("Alice", "Bob", "Cathy", "Donald", "Emily"),
    *,
    topology: game_topology.Topology = game_topology.Topology.standard(5),
    roster: tuple[int, ...] = (2, 3, 1, 0, 4),
    acting_seat: int = 1,
    actions: tuple[dict, ...] = (),
) -> report.BoundaryReport:
    """Wrap supplied canonical facts in the current public report record.

    Args:
        snapshot: Host-only facts to publish without running the tracker.
        names: Display names indexed by physical seat.
        topology: Explicit player, hand and action geometry.
        roster: Stable roster coordinates indexed by physical seat.
        acting_seat: Physical seat choosing the next action.
        actions: Already projected host action rows for terminal presentation.

    Returns:
        A named report with display rows derived from those supplied facts.
    """
    # Names follow physical seats while the roster can follow another order.
    return report.BoundaryReport(
        run_seed=0, game_index=0, game_seed=0, replay_boundary=1,
        num_players=topology.num_players, hand_size=topology.hand_size,
        action_count=topology.action_count, turn=1,
        played_actions=(23,), observer_seat=snapshot["observer_seat"],
        acting_seat=acting_seat, acting_roster_player=roster[acting_seat],
        player_names_by_seat=names, physical_turn_order=names,
        roster_player_by_seat=roster,
        players=tuple(
            {"name": name, "seat": seat, "roster_player": roster[seat]}
            for seat, name in enumerate(names)
        ),
        authority_hands=(), game_state_rows=(),
        beliefs=snapshot_display.belief_rows(snapshot), actions=actions,
        hsm_state_bytes=0, existing_capacity_overflow=False,
        legal_action_count=len(actions), hsm_call_count=1, snapshot=snapshot,
        timings=dict.fromkeys((
            "initialization", "selected_step_compilation", "prefix_replay",
            "catalogue_compilation", "catalogue_hsm_call", "host_projection",
        ), 0.0),
    )

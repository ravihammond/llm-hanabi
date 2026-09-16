# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check finesse response explanations through the profiler report."""

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from obl.obl_train.conventions.h_group import rule_hierarchy
from obl.obl_train.conventions.h_group import semantic_model
from obl.obl_train.conventions.h_group.profiler import boundary_inspection
from obl.obl_train.conventions.h_group.profiler import report as report_lib
from obl.obl_train.conventions.h_group.profiler import report_text
from obl.obl_train.conventions.h_group.profiler import snapshot_display
from tests.obl.obl_train.conventions.h_group import (
    profiler_test_support as profiler_cases,
)
from tests.obl.obl_train.conventions.h_group import semantic_test_fixtures
from tests.obl.obl_train.conventions.h_group import (
    test_finesse_connections as finesse_cases,
)

FINESSE_BOUNDARY_PREFIX = (
    28,
    7,
    9,
    4,
    14,
    46,
    4,
    12,
    5,
    26,
    16,
    5,
    0,
    7,
    4,
    23,
    31,
    6,
    2,
    7,
    29,
    7,
    5,
    2,
    17,
    0,
    40,
)


@pytest.mark.jax
def test_boundary_27_explains_every_competing_finesse_action() -> None:
    """Show why Cathy must play G2 instead of her chop or known W4."""
    # Reach the reported game through its exact real action history.
    report = profiler_cases.inspect_prefix(FINESSE_BOUNDARY_PREFIX)
    actions = {action["action_id"]: action for action in report.actions}
    output = report_text.render_boundary(report)

    # The chop remains factual, but the report must explain its refusal.
    assert actions[1].get("finesse_blocked") is True
    assert actions[1]["chop"] is True
    assert set(actions) == set(range(8))
    assert report.hsm_call_count == 1

    # Every competing legal action carries the same final blocking reason.
    expected_blocker = {
        "heading": "Blocked",
        "facts": ({"label": "Finesse", "established": True},),
    }
    for action_id, action in actions.items():
        blocked = action_id != 7
        assert action["finesse_blocked"] is blocked
        assert action["follows"] is (not blocked)
        assert action["violations"] is blocked
        assert (
            action["rule_violations"][
                int(rule_hierarchy.RuleKind.FINESSE_RESPONSE)
            ]
            is blocked
        )
        blocking_rows = [
            row
            for row in action["explanations"]
            if row["heading"] == "Blocked"
        ]
        assert blocking_rows == ([expected_blocker] if blocked else [])

    # A known play keeps its meaning even when the required G2 takes priority.
    white_meaning = actions[4]["explanations"][0]["facts"]
    assert (
        next(fact for fact in white_meaning if fact["label"] == "Direct")[
            "established"
        ]
        is True
    )
    assert output.count("Blocked: Finesse ✓") == 7
    assert "Play card 3 (7)  ✓ FOLLOWS" in output


def _conditional_report(
    beliefs: tuple[dict[str, Any], ...],
    snapshot: dict[str, Any],
) -> report_lib.BoundaryReport:
    """Build a completed report containing conditional card notes.

    Args:
        beliefs: Structured card beliefs already projected for the report.
        snapshot: Explicit canonical semantic values before presentation.

    Returns:
        A named five-player report with shuffled roster coordinates.
    """
    # Keep physical names independent of the shuffled roster's player numbers.
    names = ("Alice", "Bob", "Cathy", "Donald", "Emily")
    roster = (2, 3, 1, 0, 4)
    return report_lib.BoundaryReport(
        run_seed=0,
        game_index=0,
        game_seed=0,
        replay_boundary=1,
        num_players=5,
        hand_size=4,
        action_count=0,
        turn=1,
        played_actions=(23,),
        observer_seat=1,
        acting_seat=1,
        acting_roster_player=3,
        player_names_by_seat=names,
        physical_turn_order=names,
        roster_player_by_seat=roster,
        players=tuple(
            dict(name=name, seat=seat, roster_player=roster[seat])
            for seat, name in enumerate(names)
        ),
        authority_hands=(),
        game_state_rows=(),
        beliefs=beliefs,
        actions=(),
        snapshot=snapshot,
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


def _conditional_snapshot(condition: dict) -> dict:
    """Describe one conditional card before any terminal presentation.

    Args:
        condition: The original blocking card and its current coordinates.

    Returns:
        Canonical fixture facts with no unconditional finesse obligation.
    """
    # The promised identity stays paired with the response that would establish it.
    annotation = {
        "meaning": "finesse", "identities": ["R1"], "condition": condition,
    }
    return {
        "boundary": 1, "observer_seat": 1, "actions": [], "board": {},
        "early_game_active": True, "actions_available": False,
        "required_finesse_cards": [], "prioritized_finesse_card_id": None,
        "hands": [{"seat": 3, "cards": [{
            "card_id": 15, "hand_slot": 3, "physical_identity": "R1",
            "grounded": ["R1"], "known_trash": False,
            "literal_clued": False,
            "meanings": {name: [] for name in (
                "good_touch", "play", "prompt", "finesse", "five_save",
                "two_save", "critical_save", "trash",
            )},
            "ready": {"play": [], "prompt": [], "finesse": []},
            "conditions": [annotation],
        }]}],
    }


def test_conditional_finesse_renders_its_structured_response_condition() -> (
    None
):
    """Show a conditional identity with its named current blocking card."""
    # The condition carries a stable ID and separately resolved current slot.
    condition = {
        "kind": "non_response",
        "card_id": 17,
        "seat": 2,
        "hand_slot": 2,
    }
    note = {
        "label": "Conditional Finesse",
        "identity_mask": 1,
        "possibilities": "R1",
        "condition": condition,
    }
    snapshot = _conditional_snapshot(condition)
    report = _conditional_report(
        ({
            "seat": 3, "hand_slot": 3, "physical": "R1", "notes": (note,),
            "literal_clued": False,
            "ready": {"play": [], "prompt": [], "finesse": []},
        },),
        snapshot,
    )

    # Text explains the wait; JSON keeps the identity and condition paired.
    output = report_text.render_boundary(report)
    assert "Conditional Finesse: R1 if Cathy does not play Card 2" in output
    document = report_lib.structured_boundary(report)
    assert document["schema"] == "hsm-profiler-boundary-v10"
    card = document["result"]["snapshot"]["hands"][0]["cards"][0]
    serialized = card["conditions"][0]
    assert serialized == {
        "meaning": "finesse", "identities": ["R1"], "condition": condition,
    }
    assert serialized["condition"] is not condition
    assert report.hsm_call_count == 1


@pytest.mark.parametrize("literal_clued", (False, True))
def test_finesse_display_separates_waiting_and_ready_meanings(
    literal_clued: bool,
) -> None:
    """Show readiness and a clue marker only when the card received a clue.

    Args:
        literal_clued: Whether a positive clue has touched the finesse card.
    """
    # Bob's card retains two meanings, but only R1 is currently ready to play.
    snapshot = _conditional_snapshot({
        "kind": "non_response", "card_id": 17, "seat": 2, "hand_slot": 2,
    })
    snapshot["hands"][0]["seat"] = 1
    card = snapshot["hands"][0]["cards"][0]
    card["grounded"] = ["R1", "R2"]
    card["meanings"]["finesse"] = ["R1", "R2"]
    card["ready"]["finesse"] = ["R1"]
    card["ready"]["play"] = ["R1"]
    card["literal_clued"] = literal_clued
    snapshot["required_finesse_cards"] = [
        {"card_id": 15, "seat": 1, "hand_slot": 3},
    ]
    snapshot["prioritized_finesse_card_id"] = 15
    report = _conditional_report(snapshot_display.belief_rows(snapshot), snapshot)

    # The terminal exposes exact ready sets without replacing waiting notes.
    output = report_text.render_boundary(report)
    assert "\n  Finesse: R1,R2\n" in output
    assert "\n  Ready Finesse: R1\n" in output
    assert "\n  Ready Finesse: R1,R2\n" not in output
    assert "\n  Ready Play: R1\n" in output
    assert ("\n  Clued ✓\n" in output) == literal_clued
    assert "Clued ✗" not in output
    assert "State:" not in output
    assert "Required Finesse: Card 3 (ID 15)" in output
    assert "Prioritized Finesse: Card 3 (ID 15)" in output


def _red_clue_boundary() -> tuple[Any, Any, Any]:
    """Advance Alice's clue while three intervening R1 cards remain possible.

    Returns:
        The topology, engine boundary, and matching HSM state before Bob acts.
    """
    # Share hands and the remaining deck with the semantic regressions.
    machine, authority, state = finesse_cases.three_responder_boundary()

    # The real clue creates every reported convention interpretation.
    after, update = semantic_test_fixtures.selected_turn(
        state, authority, 23, num_players=5
    )
    return machine.topology, after, update.next_state


@pytest.mark.jax
def test_profiled_ambiguous_clue_reports_a_finesse_connection() -> None:
    """Explain Alice's accepted red clue as a finesse with a pending responder."""
    # Three visible R1 positions support Emily's R2 before anyone must respond.
    machine, authority, state = finesse_cases.three_responder_boundary()
    profiled = jax.jit(
        semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
    )(
        state,
        authority,
        jnp.asarray([[23]], dtype=jnp.int32),
        jnp.asarray([[True]]),
        topology=machine.topology,
    )

    # Pending ownership changes response timing while retaining Finesse meaning.
    assert profiled.result.follows.tolist() == [[True]]
    assert profiled.result.violations.tolist() == [[False]]
    assert profiled.evidence.finesse_route.tolist() == [[True]]
    assert profiled.evidence.prompt_route.tolist() == [[False]]
    assert profiled.evidence.direct_route.tolist() == [[False]]


def _profile_current_boundary(
    topology: Any, authority: Any, state: Any
) -> report_lib.BoundaryReport:
    """Inspect an aligned current boundary through the public profiler seam.

    Args:
        topology: Static five-player game layout.
        authority: Current batched engine facts.
        state: Matching HSM state with retained stable references.

    Returns:
        A completed report from one actual catalogue classification.
    """
    # Classify current facts before formatting their retained evidence.
    environment = jaxmarl.make(
        "hanabi", num_agents=5, shuffle_player_order=False
    )
    raw_authority = jax.tree.map(lambda value: value[0], authority)
    acting_seat, _, legal = boundary_inspection.acting_legal(
        environment, raw_authority
    )

    # Classify once, then project only facts retained by that completed call.
    profiled = jax.jit(
        semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
    )(
        state,
        authority,
        jnp.arange(topology.action_count)[None],
        legal[None],
        topology=topology,
    )
    config = dataclasses.replace(
        profiler_cases.boundary_config(), turn=1, preset_actions=(23,)
    )
    projection, _ = boundary_inspection.project_boundary(
        config,
        topology,
        environment,
        raw_authority,
        state,
        profiled,
        legal,
        0,
        acting_seat,
    )
    return dataclasses.replace(
        _conditional_report((), projection["snapshot"]), **projection
    )


@pytest.mark.jax
def test_profiled_clue_retains_the_conditional_owner_and_blocking_card() -> (
    None
):
    """Carry Bob's actual conditional inference through one profiler call."""
    # The actual clue transition supplies the connection shown in the report.
    topology, authority, state = _red_clue_boundary()
    report = _profile_current_boundary(topology, authority, state)
    belief = next(
        row
        for row in report.beliefs
        if row["seat"] == 3 and row["hand_slot"] == 3
    )

    # Donald's possible R1 stays paired with Cathy's original blocking card.
    note = profiler_cases.note(belief, "Conditional Finesse")
    assert note == {
        "label": "Conditional Finesse",
        "identity_mask": 1,
        "possibilities": "R1",
        "condition": {
            "kind": "non_response",
            "card_id": int(state.hand_card_ids[0, 2, 3]),
            "seat": 2,
            "hand_slot": 3,
        },
    }
    assert "Conditional Finesse: R1 if Cathy does not play Card 3" in (
        report_text.render_boundary(report)
    )
    assert all(not action["finesse_blocked"] for action in report.actions)
    assert report.hsm_call_count == 1


def _reorder_current_hand(
    authority: Any, state: Any, seat: int, order: tuple[int, ...]
) -> tuple[Any, Any]:
    """Construct a consistently reordered current hand for a reference check.

    Args:
        authority: Current batched physical and literal card facts.
        state: Aligned HSM state with stable references and observer guards.
        seat: Physical owner whose current hand slots are rearranged.
        order: Original slot indices in the constructed current order.

    Returns:
        Aligned authority and HSM states, without claiming a played transition.
    """
    # Move slot-based facts together while retaining stable Route references.
    slots = jnp.asarray(order)
    fields = {}
    for field in (
        "player_hands",
        "card_knowledge",
        "colors_revealed",
        "ranks_revealed",
    ):
        values = getattr(authority, field)
        fields[field] = values.at[:, seat].set(values[:, seat][:, slots])
    guards = state.variant_guard_masks
    state = state.replace(
        hand_card_ids=state.hand_card_ids.at[:, seat].set(
            state.hand_card_ids[:, seat][:, slots]
        ),
        variant_guard_masks=jnp.where(
            state.variant_outer[..., None] == seat,
            guards[..., slots],
            guards,
        ),
    )
    return authority.replace(**fields), state


@pytest.mark.jax
def test_conditional_report_resolves_original_ids_in_current_slots() -> None:
    """Keep both ends of a condition attached to their current physical cards."""
    # This constructed current boundary checks coordinates, not turn history.
    topology, authority, state = _red_clue_boundary()
    blocker_id = int(state.hand_card_ids[0, 2, 3])
    responder_id = int(state.hand_card_ids[0, 3, 3])
    authority, state = _reorder_current_hand(authority, state, 2, (0, 1, 3, 2))
    authority, state = _reorder_current_hand(authority, state, 3, (3, 0, 1, 2))
    report = _profile_current_boundary(topology, authority, state)

    # Donald's original card now waits for Cathy's original card in slot two.
    assert int(state.hand_card_ids[0, 3, 0]) == responder_id
    by_slot = {
        row["hand_slot"]: row for row in report.beliefs if row["seat"] == 3
    }
    conditional = profiler_cases.note(by_slot[0], "Conditional Finesse")
    assert conditional["identity_mask"] == 1
    assert conditional["condition"] == {
        "kind": "non_response",
        "card_id": blocker_id,
        "seat": 2,
        "hand_slot": 2,
    }
    assert "Conditional Finesse" not in {
        note["label"] for note in by_slot[3]["notes"]
    }
    assert "Conditional Finesse: R1 if Cathy does not play Card 2" in (
        report_text.render_boundary(report)
    )
    snapshot = report_lib.structured_boundary(report)["result"]["snapshot"]
    hand = next(hand for hand in snapshot["hands"] if hand["seat"] == 3)
    card = next(card for card in hand["cards"] if card["hand_slot"] == 0)
    assert card["card_id"] == responder_id
    assert card["conditions"] == [{
        "meaning": "finesse", "identities": ["R1"],
        "condition": conditional["condition"],
    }]

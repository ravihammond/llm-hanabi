# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve original suppliers and scoped facts through real clue prefixes."""

import dataclasses
import json

import pytest

from hanabi_live import profiler_notes
from rl.conventions.h_group import rule_hierarchy
from rl.hsm_profiler import report as report_lib
from rl.hsm_profiler import report_text, snapshot_display
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    advance_following,
    assert_runtime_complete,
    original_stage,
    runtime_for,
)

GREEN_WAITING_PREFIX = (28, 4, 21, 45, 7, 6, 5, 33, 40)
WHITE_RESPONSE_PREFIX = (28, 4, 21, 45, 7, 6, 5, 33)
SEED_ZERO_FINESSE_PREFIX = (
    28, 7, 9, 4, 14, 46, 4, 12, 5, 26, 16, 5, 0, 7,
    4, 23, 31, 6, 2, 7, 29, 7, 5, 2, 17, 0, 40,
)


@pytest.fixture(scope="module")
def cathys_reports():
    """Collect real reports while Cathy's original white connection resolves.

    Returns:
        Reports at each actual actor boundary from four through eight.
    """
    # One real replay supplies every actor's view of the same retained clue.
    runtime = runtime_for(5)
    runtime.reset(1)
    reports = {}
    for boundary, action in enumerate(WHITE_RESPONSE_PREFIX, 1):
        advance_following(runtime, (action,))
        if boundary >= 4:
            state = runtime.state
            reports[boundary] = runtime.inspect()
            assert runtime.state is state
    return reports


@pytest.mark.jax
def test_predecessor_play_preserves_emilys_finesse() -> None:
    """Move the same waiting G2 into readiness after its real G1 predecessor."""
    # The accepted history leaves the original G2 waiting behind original G1.
    runtime = runtime_for(5)
    runtime.reset(1)
    advance_following(runtime, GREEN_WAITING_PREFIX)
    before_report = runtime.inspect()
    original = before_report.snapshot["hands"][4]["cards"][3]
    assert original["meanings"]["finesse"] == ["G2"]
    assert original["ready"]["finesse"] == []
    assert "\n  Finesse: G2\n" in report_text.render_boundary(before_report)
    assert profiler_notes.format_card_note(original) == "[f][g2]"

    # Emily's own successful G1 response moves the same supplier left, never
    # passing its future obligation or appointing a replacement candidate.
    advance_following(runtime, (6,))
    assert int(runtime.state.hand_card_ids[0, 4, 2]) == original["card_id"]
    assert int(runtime.state.ready.role_masks[0, 4, 4, 2, 2]) == 1 << 11
    assert int(runtime.state.ready.ready_masks[0, 4, 4, 2, 2]) == 1 << 11
    after = runtime.inspect().snapshot
    assert after["observer_seat"] == 0
    assert after["board"]["fireworks"]["G"] == 1
    supplier = after["hands"][4]["cards"][2]
    assert supplier["card_id"] == original["card_id"]
    assert supplier["meanings"]["finesse"] == ["G2"]
    assert supplier["ready"]["finesse"] == ["G2"]
    assert profiler_notes.format_card_note(supplier) == "[f][g2]"

    # Alice can observe another player's ready supplier without acquiring its duty.
    assert after["hands"][0]["cards"][3]["meanings"]["finesse"] == []
    assert after["required_finesse_cards"] == []


@pytest.mark.jax
def test_approved_owner_finesse_survives_canonical_json_transport() -> None:
    """Transport actual approved owner permission without supplemental evidence."""
    # Approved seed-one boundary three supplies owner W1, superseding the old
    # observed-only assertion while retaining the capture and transport contract.
    runtime = runtime_for(5)
    runtime.reset(1)
    original = int(runtime.state.hand_card_ids[0, 4, 3])
    advance_following(runtime, (28, 4, 21))
    completed = runtime.inspect()
    assert runtime.snapshot() == completed.snapshot
    document = json.loads(json.dumps(report_lib.structured_boundary(completed)))
    decoded = document["result"]["snapshot"]
    assert decoded == completed.snapshot
    assert "observed_finesses" not in document["result"]

    # Both consumers reconstruct their views from exactly the transported facts.
    transported = dataclasses.replace(
        completed, snapshot=decoded, beliefs=snapshot_display.belief_rows(decoded),
    )
    emily = decoded["hands"][4]["cards"][3]
    assert emily["card_id"] == original
    assert emily["meanings"]["finesse"] == ["W1"]
    assert emily["ready"]["finesse"] == ["W1"]
    assert emily["conditions"] == []
    assert "observed_finesse" not in emily
    assert decoded["required_finesse_cards"] == []
    output = report_text.render_boundary(transported)
    assert "\n  Finesse: W1\n" in output
    assert "\n  Ready Finesse: W1\n" in output
    assert "Finesse (Donald’s observation): W1" not in output
    assert "Conditional Finesse: W1" not in output
    assert profiler_notes.format_card_note(emily) == "[f][p1]"


@pytest.mark.jax
def test_observed_green_supplier_leaves_without_marking_its_replacement() -> None:
    """Retire actual positive observation on the original successful G2 play."""
    # Unlike the overridden W1 premise, approved boundary ten really observes G2.
    runtime = runtime_for(5)
    runtime.reset(1)
    advance_following(runtime, GREEN_WAITING_PREFIX + (6,))
    supplier = runtime.inspect().snapshot["hands"][4]["cards"][2]
    original = supplier["card_id"]
    assert supplier["observed_finesse"] == ["G2"]
    assert supplier["meanings"]["finesse"] == ["G2"]
    assert supplier["ready"]["finesse"] == ["G2"]

    # Its own eventual turn requires the same original ID, after intervening moves.
    advance_following(runtime, (41, 5, 6, 19))
    required = runtime.inspect().snapshot
    assert required["observer_seat"] == 4
    assert required["required_finesse_cards"] == [{
        "card_id": original, "seat": 4, "hand_slot": 2,
    }]
    advance_following(runtime, (6,))
    after = runtime.inspect().snapshot
    assert after["board"]["fireworks"]["G"] == 2
    assert all(card["card_id"] != original
               for hand in after["hands"] for card in hand["cards"])
    assert after["hands"][4]["cards"][3]["card_id"] != original
    for card in after["hands"][4]["cards"]:
        assert "G2" not in card.get("observed_finesse", [])
        assert "G2" not in card["meanings"]["finesse"]
        assert "G2" not in card["ready"]["finesse"]
    assert after["required_finesse_cards"] == []


@pytest.mark.jax
def test_deferred_finesse_stays_established_for_bob_and_cathy() -> None:
    """Retain original ready G2 and Bob's G3 through two actual later actors."""
    # This original supplemental five-clue continuation differs from approved41.
    runtime = runtime_for(5)
    runtime.reset(1)
    advance_following(runtime, GREEN_WAITING_PREFIX + (6,))
    before = runtime.inspect().snapshot
    original = before["hands"][4]["cards"][2]["card_id"]
    focus = before["hands"][1]["cards"][3]["card_id"]

    # Neither the clue nor Bob's response replaces the still pending green supplier.
    for action, observer, bob_slot in ((42, 1, 3), (5, 2, 2)):
        advance_following(runtime, (action,))
        after = runtime.inspect().snapshot
        assert after["observer_seat"] == observer
        supplier = after["hands"][4]["cards"][2]
        assert supplier["card_id"] == original
        assert supplier["meanings"]["finesse"] == ["G2"]
        assert supplier["ready"]["finesse"] == ["G2"]
        bob = after["hands"][1]["cards"][bob_slot]
        assert bob["card_id"] == focus
        assert bob["meanings"]["good_touch"] == ["G3"]
        assert bob["meanings"]["play"] == ["G3"]


@pytest.mark.jax
def test_tentative_supplier_is_not_an_established_card_for_another_clue() -> None:
    """Keep hypothetical R2 out of minimum-value and Prompt qualification."""
    # Emily's current W1 duty does not establish Alice's hypothetical red supplier.
    runtime = runtime_for(5)
    runtime.reset(1)
    advance_following(runtime, (28, 4, 21, 45))
    actions = {row["action_id"]: row for row in runtime.inspect().snapshot["actions"]}

    # These local clue facts stay independent of the final required-response verdict.
    assert actions[29]["minimum_value"] is True
    assert actions[39]["minimum_value"] is False
    assert actions[40]["prompt_route"] is False
    assert actions[40]["minimum_value"] is False


def assert_red_reveal_preserves_both_original_stages(state, focus, red, white):
    """Keep successful public R2 fulfillment separate from pending original W2.

    Args:
        state: Actual returned tracker after the untrusted successful original R2.
        focus: Cathy's original rank-three focus card ID.
        red: Original Alice R2 card ID, learned only through its real public play.
        white: Original Alice W2 card ID, still waiting in her actual hand.
    """
    # Real original-card success records its answering ID even without trusted
    # convention evidence; it does not answer a different surviving White stage.
    assert original_stage(state, 2, focus, 2, 1) == {
        "role": 3, "candidates": (red,), "done": True, "fulfilled_by": red,
    }
    assert original_stage(state, 2, focus, 17, 16) == {
        "role": 1, "candidates": (white,), "done": False, "fulfilled_by": -1,
    }


@pytest.mark.jax
@pytest.mark.parametrize(
    ("alice_action", "identities", "mask", "following"),
    [(6, ["W3"], 1 << 17, True), (7, ["R3", "W3"], (1 << 2) | (1 << 17), False)],
    ids=["ordinary-white-response", "untrusted-original-red-response"],
)
def test_alice_response_inference_requires_her_frozen_permission(
    alice_action: int, identities: list[str], mask: int, following: bool,
) -> None:
    """Distinguish trusted resolution from physical fulfillment in both owner views.

    Args:
        alice_action: Actual W2 play or supplemental original R2 blind play.
        identities: Independently expected remaining conventional focus identities.
        mask: Packed independently expected SELF Good Touch and Play identities.
        following: Approved pre-action Follow verdict for the selected original card.
    """
    # The exact approved boundary permits W2 and forbids Alice's blind original R2.
    runtime = runtime_for(5)
    runtime.reset(1)
    advance_following(runtime, (28, 4, 21, 45, 7))
    original = int(runtime.state.hand_card_ids[0, 2, 2])
    red = int(runtime.state.hand_card_ids[0, 0, 3])
    white = int(runtime.state.hand_card_ids[0, 0, 2])
    preview = runtime.inspect().snapshot["actions"][alice_action]
    assert preview["follows"] is following
    assert preview["violations"] is (not following)
    assert runtime.advance(alice_action) == {
        "follows": following, "violations": not following,
    }
    assert_runtime_complete(runtime)
    assert runtime.inspect().observer_seat == 1
    assert int(runtime.state.ready.good_touch_masks[0, 2, 2, 2]) == mask
    assert int(runtime.state.ready.role_masks[0, 2, 2, 2, 0]) == mask
    if not following:
        assert runtime.state.ready.ready_masks[0, 2, 2, 2].tolist() == [0, 0, 0]
        assert_red_reveal_preserves_both_original_stages(runtime.state, original, red, white)

    # Bob's intervening move preserves the evidence. No compliance assumption
    # lets an untrusted R2 choose between still-compatible R3/W3 meanings.
    runtime.advance(5)
    assert_runtime_complete(runtime)
    completed = runtime.inspect()
    assert completed.observer_seat == 2
    focus = completed.snapshot["hands"][2]["cards"][2]
    assert focus["card_id"] == original
    assert focus["meanings"]["good_touch"] == identities
    assert focus["meanings"]["play"] == identities
    if following:
        assert focus["ready"]["play"] == ["W3"]
        assert all("R2" not in card["meanings"]["finesse"]
                   for card in completed.snapshot["hands"][0]["cards"])
    else:
        # The diagnostic names individually ready R3 while W3 still waits.
        # This projection never permits playing their unresolved whole union.
        assert focus["ready"]["play"] == ["R3"]
    play = next(row for row in completed.actions if row["action_id"] == 6)
    assert play["follows"] is following
    assert play["violations"] is (not following)


@pytest.mark.jax
@pytest.mark.parametrize(
    ("boundary", "identities", "ready"),
    [(4, ["R3", "W3"], []), (5, ["W3"], []),
     (6, ["W3"], ["W3"]), (7, ["W3"], ["W3"]), (8, ["W3"], ["W3"])],
)
def test_each_observer_keeps_cathys_current_play(
    cathys_reports, boundary: int, identities: list[str], ready: list[str],
) -> None:
    """Keep exact focus roles and readiness at all five original actor boundaries.

    Args:
        cathys_reports: Actual immutable reports from the same accepted replay.
        boundary: Number of accepted moves before this original actor's report.
        identities: Independently expected Good Touch and Play identities.
        ready: Independently expected identities currently ready to play.
    """
    # Every actor receives its own canonical view of the one retained clue.
    snapshot = cathys_reports[boundary].snapshot
    focus = snapshot["hands"][2]["cards"][2]
    assert focus["meanings"]["good_touch"] == identities
    assert focus["meanings"]["play"] == identities
    assert focus["ready"]["play"] == ready

    # The recipient's possibilities never appoint an unconditional Alice duty.
    assert all(not card["meanings"]["finesse"]
               for card in snapshot["hands"][0]["cards"])
    assert any(row["follows"] or row["violations"]
               for row in snapshot["actions"] if row["legal"])
    if boundary == 6:
        for slot in (1, 2):
            assert snapshot["hands"][1]["cards"][slot]["meanings"]["good_touch"]


@pytest.mark.jax
def test_completed_connection_retains_the_same_focus_meaning(cathys_reports) -> None:
    """Retain original W3 after completion without requiring erased provenance.

    Args:
        cathys_reports: Actual reports whose inspections kept returned state intact.
    """
    # Remember the same original focus before and after W2 completes its chain.
    original = cathys_reports[5].snapshot["hands"][2]["cards"][2]["card_id"]
    for boundary in (6, 7, 8):
        card = cathys_reports[boundary].snapshot["hands"][2]["cards"][2]
        assert card["card_id"] == original
        assert card["meanings"]["good_touch"] == ["W3"]
        assert card["meanings"]["play"] == ["W3"]
        assert card["ready"]["play"] == ["W3"]


@pytest.mark.jax
def test_alices_clues_reuse_the_established_green_supplier() -> None:
    """Reuse G2 for both eligible clues without charging it as a new card."""
    # Original G1 has completed, leaving the same ready Finesse supplier G2.
    runtime = runtime_for(5)
    runtime.reset(1)
    advance_following(runtime, GREEN_WAITING_PREFIX + (6,))
    completed = runtime.inspect()
    snapshot = completed.snapshot
    supplier = snapshot["hands"][4]["cards"][2]
    assert supplier["meanings"]["finesse"] == ["G2"]
    actions = {row["action_id"]: row for row in snapshot["actions"]}

    # Both real clues reuse its exact original reference and remain valid plays.
    for action_id in (25, 44):
        clue = actions[action_id]
        assert clue["focus"] == [{
            "card_id": supplier["card_id"], "seat": 4, "hand_slot": 2,
        }]
        assert clue["minimum_value"] is False
        assert clue["good_touch"] is True
        assert clue["play_meaning"] is True
        assert clue["follows"] is True
        assert clue["violations"] is False

    # Capture, JSON and live consumers use the same real report; selected25 agrees.
    assert runtime.snapshot() == snapshot
    decoded = json.loads(json.dumps(report_lib.structured_boundary(completed)))["result"]
    assert decoded["snapshot"] == snapshot
    transported = decoded["snapshot"]["hands"][4]["cards"][2]
    assert profiler_notes.format_card_note(transported) == "[f][g2]"
    advance_following(runtime, (25,))


@pytest.mark.jax
def test_later_clues_resolve_play_beliefs_without_creating_finesse() -> None:
    """Resolve original seed-zero Play alternatives without promoting blind duty."""
    # One genuine replay supplies the three original clue-resolution checkpoints.
    runtime = runtime_for(5)
    runtime.reset(0)
    reports = {}
    for boundary, action in enumerate(SEED_ZERO_FINESSE_PREFIX[:11], 1):
        advance_following(runtime, (action,))
        if boundary in (5, 10, 11):
            reports[boundary] = runtime.inspect()
    bob = reports[5].snapshot["hands"][1]["cards"][0]
    assert bob["meanings"]["good_touch"] == ["Y2"]
    assert bob["meanings"]["play"] == ["Y2"]
    assert bob["conditions"] == []

    # Donald retains the same original card while Cathy's new promise narrows it.
    before = reports[10].snapshot["hands"][3]["cards"][3]
    assert before["meanings"]["play"] == ["W1", "W2"]
    assert before["meanings"]["finesse"] == []
    assert before["ready"]["finesse"] == []
    assert before["conditions"] == []
    after = reports[11].snapshot["hands"][3]["cards"][3]
    assert after["card_id"] == before["card_id"]
    assert after["meanings"]["good_touch"] == ["W1"]
    assert after["meanings"]["play"] == ["W1"]
    assert after["conditions"] == []
    assert reports[11].snapshot["hands"][2]["cards"][3]["meanings"]["play"] == ["W2"]
    assert all(not report.snapshot["required_finesse_cards"]
               for report in reports.values())

    # Established ambiguity stays on the Play line, not a conditional Finesse line.
    assert "Finesse: Y2" not in report_text.render_boundary(reports[5])
    donald = next(row for row in reports[10].beliefs
                  if row["seat"] == 3 and row["hand_slot"] == 3)
    play = next(note for note in donald["notes"] if note["label"] == "Play")
    assert play["possibilities"] == "W1,W2"
    assert " if Alice does not play card 3" not in report_text.render_boundary(reports[10])
    assert "Finesse: W1" not in report_text.render_boundary(reports[11])


@pytest.mark.jax
def test_ready_finesse_preserves_independent_verdicts_across_snapshot_consumers() -> None:
    """Keep ordinary permissions and violations consistent through live projection."""
    from hanabi_live.profiler_actions import project_action_snapshot

    # This original supplemental history diverges from approved seed zero at25.
    # Replay its legal moves without assuming every supplemental setup follows.
    runtime = runtime_for(5)
    runtime.reset(0)
    for action in SEED_ZERO_FINESSE_PREFIX:
        runtime.advance(action)
        assert_runtime_complete(runtime)
    completed = runtime.inspect()
    actions = {row["action_id"]: row for row in completed.actions}
    output = report_text.render_boundary(completed)
    assert set(actions) == set(range(8))
    assert actions[1]["chop"] is True
    assert completed.hsm_call_count == 1

    # White4 and the original G2 have independent play permissions. Every other
    # action keeps its ordinary verdict without acquiring a Finesse blocker.
    for action in actions.values():
        assert action["finesse_blocked"] is False
        assert action["rule_violations"][int(rule_hierarchy.RuleKind.FINESSE_RESPONSE)] is False
        rows = [row for row in action["explanations"] if row["heading"] == "Blocked"]
        assert rows == []
    for action_id in (4, 7):
        assert actions[action_id]["follows"] is True
        assert actions[action_id]["violations"] is False
    assert any(action["violations"] for action in actions.values())

    # The Direct reason and rendered verdict describe the same permitted W4.
    meaning = actions[4]["explanations"][0]["facts"]
    assert next(fact for fact in meaning if fact["label"] == "Direct")["established"] is True
    assert "Blocked: Finesse" not in output
    assert "Play card 0 (4)  ✓ FOLLOWS" in output
    assert "Play card 3 (7)  ✓ FOLLOWS" in output

    # Transport the one canonical snapshot before both downstream consumers
    # read its verdicts. Live coordinates come from the frozen original hands.
    document = json.loads(json.dumps(report_lib.structured_boundary(completed)))
    snapshot = document["result"]["snapshot"]
    assert snapshot == completed.snapshot
    hands = tuple(tuple(hand) for hand in runtime.state.hand_card_ids[0].tolist())
    live = project_action_snapshot(document["result"], hands)
    legal = [row for row in snapshot["actions"] if row["legal"]]
    for source, native in zip(legal, live["actions"], strict=True):
        for field in ("follows", "violations"):
            assert native[field] is actions[source["action_id"]][field] is source[field]


@pytest.mark.jax
def test_original_yellow_prompt_releases_emilys_delayed_four() -> None:
    """Keep connection-lifecycle48's original Y3 response and waiting Y4."""
    # This exact seed-zero branch establishes Bob's Y2 before Donald's Y3
    # Prompt. Emily's original Y4 must wait for that same public predecessor.
    runtime = runtime_for(5)
    runtime.reset(0)
    advance_following(runtime, (28, 7, 9, 4, 14, 46, 4))
    waiting = runtime.inspect()
    donald = waiting.snapshot["hands"][3]["cards"]
    focus = waiting.snapshot["hands"][4]["cards"][0]
    assert waiting.acting_seat == 2
    assert donald[1]["meanings"]["prompt"] == ["Y3"]
    assert focus["meanings"]["play"] == ["Y4"]
    assert any("Fireworks:" in row and "Y2" in row
               for row in waiting.game_state_rows)
    assert waiting.hsm_call_count == 1
    assert not waiting.existing_capacity_overflow
    original_prompt, original_blue = donald[1]["card_id"], donald[2]["card_id"]
    original_hand = {card["card_id"] for card in donald}

    # Cathy's incidental discard supplies only its real returned evidence.
    # Donald then genuinely answers the original Prompt by successfully playing Y3.
    runtime.advance(0)
    assert_runtime_complete(runtime)
    advance_following(runtime, (5,))
    completed = runtime.inspect()
    snapshot = completed.snapshot
    after_donald = snapshot["hands"][3]["cards"]
    after_focus = snapshot["hands"][4]["cards"][0]
    assert completed.acting_seat == 4
    assert after_focus["card_id"] == focus["card_id"]
    assert after_focus["meanings"]["play"] == ["Y4"]
    play = next(row for row in completed.actions if row["action_id"] == 4)
    facts = {fact["label"]: fact["established"]
             for fact in play["explanations"][0]["facts"]}
    assert play["follows"] is True and play["violations"] is False
    assert facts["Direct"] and not facts["Prompt"] and not facts["Finesse"]

    # The B3 in slot1 is the shifted original, rather than a new supplier.
    # Neither it nor the actual replacement may inherit the departed Y3 Prompt.
    assert after_donald[1]["physical_identity"] == "B3"
    assert after_donald[1]["card_id"] == original_blue
    assert after_donald[1]["meanings"]["prompt"] == []
    assert original_prompt not in {card["card_id"] for card in after_donald}
    replacement = [card for card in after_donald if card["card_id"] not in original_hand]
    assert len(replacement) == 1 and replacement[0]["meanings"]["prompt"] == []
    assert completed.hsm_call_count == 1
    assert not completed.existing_capacity_overflow

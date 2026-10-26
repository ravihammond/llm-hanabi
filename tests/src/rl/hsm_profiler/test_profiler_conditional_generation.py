# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Generate conditional response promotion from genuine public moves."""

import numpy as np
import pytest

from hanabi_live import profiler_notes
from rl.hsm_profiler import report as report_lib, report_text
from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.conventions.h_group.waiting_connection_test_support import (
    _assert_complete, _waiting_game,
)
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    catalogue_for,
    inspect_boundary,
    inspect_scenario_report,
    reorder_boundary_cards,
)
from tests.src.rl.hsm_profiler import profiler_test_support


def _assert_original_condition(snapshot, cathy_card, bob_card):
    """Require Cathy's own waiting identity to retain its original blocker.

    Args:
        snapshot: Actual owner-scope projection while Bob is the real actor.
        cathy_card: Stable ID of Cathy's original Green3 candidate.
        bob_card: Stable ID of the earlier original Green3 candidate.
    """
    # The owner notebook records a condition without granting ready permission.
    cathy = snapshot["hands"][2]["cards"][3]
    assert snapshot["observer_seat"] == 1
    assert cathy["card_id"] == cathy_card
    assert cathy["meanings"]["finesse"] == []
    assert cathy["ready"]["finesse"] == []
    assert cathy["conditions"] == [{
        "meaning": "finesse", "identities": ["G3"], "condition": {
            "kind": "non_response", "card_id": bob_card,
            "seat": 1, "hand_slot": 0,
        },
    }]
    assert profiler_notes.format_card_note(cathy) == ""
    assert snapshot["required_finesse_cards"] == []


def _assert_cathys_self_scope_waits(state, cathy_card, bob_card):
    """Keep Cathy's actual SELF knowledge conditional on the original blocker.

    Args:
        state: Actual returned tracker state after the accepted Green4 clue.
        cathy_card: Original responder ID, still in Cathy's fourth hand slot.
        bob_card: Earlier original candidate, still in Bob's first hand slot.
    """
    # Cathy's cached SELF facts cannot silently establish the conditional role.
    assert int(state.hand_card_ids[0, 2, 3]) == cathy_card
    assert int(state.ready.role_masks[0, 2, 2, 3, 2]) == 0
    assert int(state.ready.ready_masks[0, 2, 2, 3, 2]) == 0
    assert bool(state.ready.condition_flags[0, 2, 2, 3])

    # Her original clue record retains Bob before Cathy in the same Green3 stage.
    group = int(state.clues.count[0]) - 1
    routes = state.clues.play_routes
    alive = np.asarray(routes.alive[0, 2, group])
    identities = np.asarray(routes.identities[0, 2, group])
    green_four = np.flatnonzero(alive & (identities == 13))
    assert len(green_four) == 1
    lane = int(green_four[0])
    masks = np.asarray(routes.stage_identity_masks[0, 2, group, lane])
    stage = np.flatnonzero(masks == 1 << 12)
    assert len(stage) == 1
    originals = np.asarray(routes.candidate_ids[0, 2, group, lane, int(stage[0])])
    assert originals[:2].tolist() == [bob_card, cathy_card]


@pytest.mark.jax
def test_removed_original_blocker_promotes_the_same_waiting_card():
    """Generate Cathy's waiting G3 in both viewers after Bob's original removal."""
    # Genuine prerequisites create the same two-original-supplier response window.
    game, (alice_card, bob_card, cathy_card) = _waiting_game()
    catalogue = catalogue_for(5)
    clue = game.advance(25)
    _assert_complete(clue)
    assert clue.follows.tolist() == [True]
    assert clue.violations.tolist() == [False]
    _assert_cathys_self_scope_waits(game.state, cathy_card, bob_card)
    before = inspect_boundary(game.state, game.authority, catalogue, 11)
    _assert_original_condition(before, cathy_card, bob_card)
    alice = before["hands"][0]["cards"][1]
    assert alice["card_id"] == alice_card
    assert alice["literal_candidates"] == ["G2"]
    assert alice["meanings"]["play"] == ["G2"]

    # Bob legally removes the original blocker; a new draw receives a different ID.
    discarded = game.advance(0)
    _assert_complete(discarded)
    assert discarded.follows.tolist() == [True]
    assert discarded.violations.tolist() == [False]
    assert not np.any(np.asarray(game.state.hand_card_ids) == bob_card)
    after = inspect_boundary(game.state, game.authority, catalogue, 12)
    established = after["hands"][2]["cards"][3]
    assert (before["boundary"], after["boundary"]) == (11, 12)
    assert after["observer_seat"] == 2
    assert established["card_id"] == cathy_card
    assert established["conditions"] == []
    assert established["meanings"]["finesse"] == ["G3"]
    assert established["ready"]["finesse"] == []
    assert before["board"]["fireworks"]["G"] == after["board"]["fireworks"]["G"] == 1
    assert after["required_finesse_cards"] == []
    assert after["prioritized_finesse_card_id"] is None
    assert profiler_notes.format_card_note(established) == "[f][g3]"

    # Waiting-conditional116 also requires a following unrelated discard. This
    # genuine prefix clued original8 Yellow and original9 Red. Its actual Chop
    # is original10 in slot2; the archived injected prefix had Chop in slot0.
    assert int(game.state.literal_masks[0, 8]) == 992
    assert game.state.literal_positive[0, (8, 9, 10, 11)].tolist() == [True, True, False, False]
    assert after["actions"][0]["chop"] is False
    assert (after["actions"][0]["follows"], after["actions"][0]["violations"]) == (False, True)
    for action in (0, 2, 7):
        assert after["actions"][action]["rules"]["finesse_response"]["violations"] is False
    ordinary = after["actions"][2]
    assert ordinary["chop"] is True
    assert ordinary["follows"] is True, ordinary
    assert ordinary["violations"] is False
    selected = game.advance(2)
    _assert_complete(selected)
    assert selected.follows.tolist() == [ordinary["follows"]]
    assert selected.violations.tolist() == [ordinary["violations"]]
    assert int(game.state.hand_card_ids[0, 2, 2]) == cathy_card
    assert int(game.state.ready.role_masks[0, 2, 2, 2, 2]) == 1 << 12
    assert int(game.state.ready.ready_masks[0, 2, 2, 2, 2]) == 0


@pytest.mark.jax
def test_genuine_red_clue_keeps_the_original_later_responder_conditional():
    """Generate the original R1/Cathy waiting pair before coordinate projection."""
    # This exact independent deal gives Alice a real R2 focus and three original
    # intervening R1 candidates. The real clue, rather than supplied role masks,
    # must create Donald's later response condition on Cathy's original candidate.
    game = _red_conditional_game()
    blocker = int(game.state.hand_card_ids[0, 2, 3])
    responder = int(game.state.hand_card_ids[0, 3, 3])
    clue = game.advance(23)
    _assert_complete(clue)
    assert clue.follows.tolist() == [True]
    assert clue.violations.tolist() == [False]
    snapshot = inspect_boundary(game.state, game.authority, catalogue_for(5), 1)

    # Canonical owner uncertainty stays paired with the actual original blocker.
    assert snapshot["observer_seat"] == 1
    donald = snapshot["hands"][3]["cards"][3]
    assert donald["card_id"] == responder
    assert donald["meanings"]["finesse"] == []
    assert donald["ready"]["finesse"] == []
    assert donald["conditions"] == [{
        "meaning": "finesse", "identities": ["R1"], "condition": {
            "kind": "non_response", "card_id": blocker,
            "seat": 2, "hand_slot": 3,
        },
    }]
    assert profiler_notes.format_card_note(donald) == ""


def _red_conditional_game(*, bob_has_red=True, donald_has_yellow=False):
    """Arrange the same three original R1 responders before Emily's R2.

    Args:
        bob_has_red: Put R1 or the original unrelated Y1 in Bob's blind position.
        donald_has_yellow: Put original Y1 before Donald's waiting R1 supplier.

    Returns:
        A genuine fresh five-player scenario with the original source deal.
    """
    # The complete standard deck belongs to Scenario, not an injected runtime.
    return scenario_support.Scenario(5, {
        0: (6, 11, 16, 21), 1: (7, 12, 17, 0 if bob_has_red else 5),
        2: (8, 13, 18, 0), 3: (5 if donald_has_yellow else 9, 14, 19, 0),
        4: (1, 22, 23, 24),
    })


def _counted_red_report(game, actions):
    """Count the actual canonical inspection while preserving its full result.

    Args:
        game: Genuine tracker/authority boundary or coherent coordinate input.
        actions: Actual history preceding this supplied boundary coordinate view.

    Returns:
        Production report and the observed number of real catalogue invocations.
    """
    # The wrapper observes the production call; it returns no fabricated facts.
    calls = []

    def inspect(*arguments):
        """Execute the canonical profiler and record this one real invocation.

        Args:
            *arguments: Actual current state, authority and canonical legality.

        Returns:
            The unchanged production profile containing numerical card facts.
        """
        # The same runtime arrays reach the same cached canonical executable.
        calls.append(True)
        return catalogue_for(5)(*arguments)

    report = inspect_scenario_report(game, actions, inspect)
    assert calls == [True]
    assert report.hsm_call_count == len(calls)
    return report


@pytest.mark.jax
def test_original_red_clue_reports_only_its_ambiguous_finesse_route() -> None:
    """Keep the accepted Finesse without Direct or Prompt categories."""
    # The same original three-responder deal supplies the actual native question.
    game = _red_conditional_game()
    report = _counted_red_report(game, ())
    clue = report.snapshot["actions"][23]
    assert clue["legal"] is True
    assert clue["follows"] is True
    assert clue["violations"] is False
    assert clue["finesse_route"] is True
    assert clue["prompt_route"] is False
    assert clue["direct_route"] is False
    assert game.state.capacity_overflow.tolist() == [False]
    assert game.state.unresolved.tolist() == [False]


@pytest.mark.jax
def test_original_conditional_owner_keeps_its_exact_blocker_and_no_actor_veto() -> None:
    """Keep the original R1 condition and one actual inspection call."""
    # A genuine selected Red clue creates the same original Cathy/Donald pair.
    game = _red_conditional_game()
    selected = game.advance(23)
    _assert_complete(selected)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    report = _counted_red_report(game, (23,))
    belief = next(row for row in report.beliefs
                  if row["seat"] == 3 and row["hand_slot"] == 3)
    assert profiler_test_support.note(belief, "Conditional Finesse") == {
        "label": "Conditional Finesse", "identity_mask": 1, "possibilities": "R1",
        "condition": {"kind": "non_response", "card_id": 11,
                      "seat": 2, "hand_slot": 3},
    }
    assert "  Conditional Finesse: R1 if Cathy does not play card 3" in report_text.render_boundary(report)
    assert all(not action["finesse_blocked"] for action in report.actions)


@pytest.mark.jax
@pytest.mark.parametrize("incomplete", (False, True), ids=("complete-window", "unresolved-window"))
def test_original_condition_keeps_its_pair_and_explicit_window_completion(incomplete):
    """Retain owner-inspection78 without an exact-witness visitation policy.

    Args:
        incomplete: Declared current unresolved status after the genuine producer.
    """
    # The accepted public Red clue generates the actual original response pair.
    # Only operational completion is supplied; no card or meaning is inserted.
    game = _red_conditional_game()
    selected = game.advance(23)
    _assert_complete(selected)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert int(game.state.ready.ready_masks[0, 3, 3, 3, 2]) == 0
    game.state = game.state.replace(
        unresolved=game.state.unresolved.at[0].set(incomplete))
    report = _counted_red_report(game, (23,))
    card = report.snapshot["hands"][3]["cards"][3]
    assert card["card_id"] == 15
    assert card["conditions"] == [{
        "meaning": "finesse", "identities": ["R1"], "condition": {
            "kind": "non_response", "card_id": 11,
            "seat": 2, "hand_slot": 3,
        },
    }]

    # Displaying a pair never creates the actor's compulsory response. A failed
    # window keeps its origin visible but explicitly cannot certify completion.
    assert card["meanings"]["finesse"] == card["ready"]["finesse"] == []
    assert report.snapshot["required_finesse_cards"] == []
    assert report.snapshot["prioritized_finesse_card_id"] is None
    assert ("conditions" in card.get("unresolved_evidence", ())) is incomplete
    assert "grounded" not in card.get("unresolved_evidence", ())
    assert ("required_finesse_cards" in report.snapshot.get("unresolved_evidence", ())) is incomplete
    assert game.state.capacity_overflow.tolist() == [False]
    assert game.state.unresolved.tolist() == [incomplete]


@pytest.mark.jax
def test_original_conditional_pair_resolves_both_coherent_current_coordinates() -> None:
    """Keep the blocker and responder attached to their original IDs."""
    # This is a supplied coordinate consumer after a genuine producer. It does
    # not claim played movement, changed card age or future Chop equivalence.
    game = _red_conditional_game()
    selected = game.advance(23)
    _assert_complete(selected)
    assert selected.follows.tolist() == [True]
    game.authority, game.state = reorder_boundary_cards(
        game.authority, game.state, 2, (0, 1, 3, 2))
    game.authority, game.state = reorder_boundary_cards(
        game.authority, game.state, 3, (3, 0, 1, 2))
    assert int(game.state.hand_card_ids[0, 2, 2]) == 11
    assert int(game.state.hand_card_ids[0, 3, 0]) == 15
    report = _counted_red_report(game, (23,))
    beliefs = {row["hand_slot"]: row for row in report.beliefs if row["seat"] == 3}
    condition = profiler_test_support.note(beliefs[0], "Conditional Finesse")
    assert condition["identity_mask"] == 1
    assert condition["condition"] == {
        "kind": "non_response", "card_id": 11, "seat": 2, "hand_slot": 2,
    }
    assert not any("condition" in note for note in beliefs[3]["notes"])
    assert "  Conditional Finesse: R1 if Cathy does not play card 2" in report_text.render_boundary(report)
    card = report_lib.structured_boundary(report)["result"]["snapshot"]["hands"][3]["cards"][0]
    assert card["card_id"] == 15
    assert card["conditions"] == [{
        "meaning": "finesse", "identities": ["R1"], "condition": condition["condition"],
    }]


@pytest.mark.jax
def test_focusing_cathys_original_one_preserves_donalds_conditional_supplier() -> None:
    """Keep the new Play without erasing another original explanation."""
    # Bob's actual rank-one retouch names only Cathy's original candidate.
    game = _red_conditional_game()
    first = game.advance(23)
    _assert_complete(first)
    assert first.follows.tolist() == [True]
    assert bool(game.state.ready.condition_flags[0, 3, 3, 3])
    second = game.advance(28)
    _assert_complete(second)
    assert second.follows.tolist() == [True]
    assert second.violations.tolist() == [False]
    assert game.state.hand_card_ids[0, 2, 3].tolist() == 11
    assert game.state.hand_card_ids[0, 3, 3].tolist() == 15
    report = _counted_red_report(game, (23, 28))
    cathy = report.snapshot["hands"][2]["cards"][3]
    assert "R1" in cathy["meanings"]["play"]
    assert cathy["meanings"]["finesse"] == []
    assert "R2" in report.snapshot["hands"][4]["cards"][0]["meanings"]["play"]
    assert report.snapshot["actions"][7]["follows"] is True
    assert report.snapshot["actions"][7]["violations"] is False
    assert int(game.state.ready.support_masks[0, 2, 2, 3]) & ~1

    # Immutable old grammar retains Donald in its conditional original window;
    # old packed-owner -1 and in-place route-kind rewriting are not required.
    routes = game.state.clues.play_routes
    red = (np.asarray(routes.identities[0, 2, 0]) == 1) & np.asarray(routes.alive[0, 2, 0])
    member = np.asarray(routes.candidate_ids[0, 2, 0]) == 15
    conditional = np.asarray(routes.conditional[0, 2, 0])
    original = red[:, None] & conditional & (np.asarray(routes.stage_roles[0, 2, 0]) == 3)
    assert bool((original & member.any(axis=-1)).any())


def _advance_red_response(game, action, expected=None):
    """Carry a genuine original response while retaining its frozen status.

    Args:
        game: Actual three-responder authority and returned current tracker.
        action: Legal physical action to perform before inspecting the next turn.
        expected: Optional independently required Follow Boolean for this move.

    Returns:
        Frozen actual selected update, including its next immutable boundary.
    """
    # Incidental waiting actions need not earn a new trusted meaning. Their
    # real public turn still occurs, while every calculation must remain complete.
    preview = game.evaluate((action,))
    result = game.advance(action)
    _assert_complete(result)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(result, name).tolist() == getattr(preview, name)[:, 0].tolist()
    if expected is not None:
        assert result.follows.tolist() == [expected]
        assert result.violations.tolist() == [not expected]
    return result


@pytest.mark.jax
@pytest.mark.parametrize("bob_has_red", (True, False), ids=("three-originals", "two-originals"))
def test_actual_waiting_turns_leave_only_donalds_original_red_response(bob_has_red):
    """Keep connection52's two physical controls and complete original response.

    Args:
        bob_has_red: Whether Bob's original7 can physically supply the first R1.
    """
    # The same genuine Red23 is supported with either two or three original
    # suppliers. Later replacement draws never join that original response set.
    game = _red_conditional_game(bob_has_red=bob_has_red)
    _advance_red_response(game, 23, True)
    actions = [23]
    for action in (0, 19):
        report = _counted_red_report(game, tuple(actions))
        assert report.snapshot["actions"][action]["rules"]["finesse_response"]["violations"] is False
        _advance_red_response(game, action)
        actions.append(action)
    assert int(game.state.hand_card_ids[0, 3, 3]) == 15
    response = game.evaluate(tuple(range(8)))
    assert response.follows.tolist() == [[False] * 7 + [True]]
    assert response.violations.tolist() == [[True] * 7 + [False]]
    assert response.capacity_overflow.tolist() == [[False] * 8]
    assert response.unresolved.tolist() == [[False] * 8]
    _advance_red_response(game, 7, True)
    assert int(game.state.revealed_identities[0, 15]) == 0
    assert int(game.state.hand_card_ids[0, 4, 0]) == 16
    focus = game.evaluate((4,))
    assert focus.follows.tolist() == [[True]]
    assert focus.violations.tolist() == focus.unresolved.tolist() == [[False]]


@pytest.mark.jax
def test_retained_original_red_finesse_supplies_other_copies_without_self_duplication():
    """Keep connection265's refused original response and exact duplicate sources."""
    # Donald violates the original obligation by discarding his different Chop.
    # Its public movement keeps original15, whose promise must count only once.
    game = _red_conditional_game()
    for action in (23, 0, 19):
        _advance_red_response(game, action, True if action == 23 else None)
    _advance_red_response(game, 0, False)
    assert int(game.state.hand_card_ids[0, 3, 2]) == 15
    assert int(game.state.hand_card_ids[0, 1, 2]) == 7
    assert int(game.state.hand_card_ids[0, 2, 3]) == 11
    report = _counted_red_report(game, (23, 0, 19, 0))
    cards = report.snapshot["hands"]
    assert cards[3]["cards"][2]["meanings"]["finesse"] == ["R1"]
    assert "R1" in cards[1]["cards"][2]["meanings"]["duplicated"]
    assert "R1" in cards[2]["cards"][3]["meanings"]["duplicated"]
    assert "R1" not in cards[3]["cards"][2]["meanings"]["duplicated"]
    assert report.snapshot["actions"][43]["minimum_value"] is False


@pytest.mark.jax
def test_literal_side_rank_touch_preserves_the_same_original_red_finesse():
    """Keep connection300's separate Y1 focus and unchanged original R1 duty."""
    # Donald's original Y1 supplies a different rank-one focus. Retouching the
    # original R1 on its side must not turn that waiting supplier into the focus.
    game = _red_conditional_game(donald_has_yellow=True)
    for action in (23, 0, 19, 1):
        _advance_red_response(game, action, True if action == 23 else None)
    assert int(game.state.hand_card_ids[0, 3, 0]) == 12
    assert int(game.state.hand_card_ids[0, 3, 2]) == 15
    before = _counted_red_report(game, (23, 0, 19, 1))
    focus = before.snapshot["actions"][43]["focus"]
    assert focus == [{"card_id": 12, "seat": 3, "hand_slot": 0}]
    assert before.snapshot["hands"][3]["cards"][2]["meanings"]["finesse"] == ["R1"]
    _advance_red_response(game, 43)
    assert int(game.authority.ranks_revealed[0, 3, 2, 0]) == 1
    after = _counted_red_report(game, (23, 0, 19, 1, 43))
    supplier = after.snapshot["hands"][3]["cards"][2]
    assert supplier["card_id"] == 15
    assert supplier["meanings"]["finesse"] == ["R1"]
    assert supplier["ready"]["finesse"] == ["R1"]

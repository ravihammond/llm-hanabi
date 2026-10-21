"""Keep incomplete inspection evidence explicit without changing complete JSON."""

from types import SimpleNamespace

import numpy as np
import pytest

from rl.conventions.h_group import game_topology, hsm_types, profiler_evidence, rule_hierarchy
from rl.conventions.h_group.inspection_boundary import BoundaryCompleteness
from rl.hsm_profiler import action_report, report, report_text, snapshot, snapshot_display
from rl.hsm_profiler import runtime as runtime_lib


def _prepared_runtime():
    """Arrange an already prepared runtime without constructing an HSM executable.

    Returns:
        The real runtime object at its selected-transition host boundary.
    """
    # This fixture supplies existing operations, leaving advance and its state
    # handoff unchanged while the test replaces only the numerical boundary.
    runtime = runtime_lib.BoundaryRuntime.__new__(runtime_lib.BoundaryRuntime)
    runtime._measure = False
    runtime._performance = None
    runtime._selected_step = object()
    runtime._authority_step = object()
    runtime._timings = {"prefix_replay": 0.0}
    runtime.environment = object()
    runtime.authority = object()
    runtime.state = SimpleNamespace(capacity_overflow=np.asarray([False]))
    runtime.rng = object()
    runtime.played_actions = (3,)
    return runtime


@pytest.mark.parametrize("follows,violations,unresolved", [
    (False, False, True), (False, False, False),
    (True, False, False), (False, True, False),
], ids=["unresolved", "neutral", "follow", "violation"])
def test_runtime_advance_preserves_sparse_unresolved_status(
    monkeypatch, follows, violations, unresolved,
):
    """Keep selected uncertainty visible while exact replay dictionaries stay intact.

    Args:
        monkeypatch: Pytest fixture replacing the external numerical transition.
        follows: Completed lower Follow value for this transition.
        violations: Completed lower Violation value for this transition.
        unresolved: Whether the selected verdict remains unsettled.
    """
    # The selected operation has already decided; the host adapter must carry
    # its status beside the same returned state and original action history.
    runtime = _prepared_runtime()
    next_state = SimpleNamespace(capacity_overflow=np.asarray([False]))
    update = hsm_types.HSMUpdate(next_state, np.asarray([follows]),
        np.asarray([violations]), np.asarray([False]), np.asarray([unresolved]))
    next_authority, next_rng = object(), object()

    def complete_transition(*args):
        """Return the recorded numerical result at the real adapter boundary.

        Args:
            *args: Original environment, operations, states, action and RNG.

        Returns:
            Authority, HSM update and RNG produced by the selected transition.
        """
        # Confirm the real method delegates exactly the requested original move.
        assert args[0] is runtime.environment
        assert args[4] == 7
        return next_authority, update, next_rng

    monkeypatch.setattr(runtime_lib.boundary_inspection, "advance_action", complete_transition)
    actual = runtime.advance(7)
    expected = {"follows": follows, "violations": violations}
    if unresolved:
        expected["unresolved"] = True
    assert actual == expected
    assert runtime.state is next_state
    assert runtime.authority is next_authority
    assert runtime.rng is next_rng
    assert runtime.played_actions == (3, 7)


def _host_boundary():
    """Prepare recorded public facts without executing a convention query.

    Returns:
        A host authority, Stable Card registry and already completed evidence.
    """
    # Both cards are physically R1, while no convention meaning is established.
    hands = np.eye(25, dtype=np.float32)[np.zeros((2, 1), dtype=int)]
    authority = SimpleNamespace(
        player_hands=hands, card_knowledge=hands,
        colors_revealed=np.zeros((2, 1, 5)), ranks_revealed=np.zeros((2, 1, 5)),
        cur_player_idx=np.asarray([1, 0]), terminal=False,
        fireworks=np.zeros((5, 5)), discard_pile=np.zeros((50, 25)),
        num_cards_discarded=0, info_tokens=np.ones(8), life_tokens=np.ones(3),
        deck=np.zeros((1, 25)), last_round_count=0, score=0,
    )
    state = SimpleNamespace(hand_card_ids=np.asarray([[[0], [1]]]))
    actions = np.zeros((1, 2), bool)
    conditions = hsm_types.ConditionalFinesseProjection(
        np.full((1, 1, 2, 1), -1), np.zeros((1, 1, 2, 1), np.uint32),
        np.full((1, 1, 2, 1), -1),
    )
    evidence = SimpleNamespace(
        **{name: actions for name in snapshot.ACTION_FACTS},
        rule_follows=np.zeros((1, 2, len(rule_hierarchy.RuleKind)), bool),
        rule_violations=np.zeros((1, 2, len(rule_hierarchy.RuleKind)), bool),
        focus_card_ids=np.full((1, 2, 1), -1),
        focus_bad_touch_card_ids=np.full((1, 2, 1), -1),
        side_bad_touch_card_ids=np.full((1, 2, 1), -1),
        meaning_identities=profiler_evidence.ClueMeaningMasks(*(
            np.zeros((1, 2), np.uint32) for _ in range(5)
        )),
        card_note_masks=np.zeros((1, 2, 1, hsm_types.NUM_CARD_NOTES), np.uint32),
        ready_masks=np.zeros((1, 2, 1, 3), np.uint32),
        known_trash_by_card=np.zeros((1, 2, 1), bool),
        note_identities=np.zeros((1, 2, 1), np.uint32),
        predicted_note_masks=np.zeros((1, 2, 1), np.uint32),
        predicted_note_kinds=np.zeros((1, 2, 1), np.uint8),
        observer_sees_trash=np.zeros((1, 2, 1), bool),
        observed_finesse_masks=np.zeros((1, 2, 1), np.uint32),
        conditional_finesses=conditions, early_game_active=np.asarray([True]),
        actions_available=np.asarray([False]),
        required_finesse_card_ids=np.asarray([[-1]]),
        prioritized_finesse_card_id=np.asarray([-1]),
        completeness=_complete_fields(),
    )
    result = hsm_types.HSMClassification(actions, actions, actions, actions)
    return authority, state, profiler_evidence.ProfiledClassification(result, evidence)


def test_snapshot_distinguishes_unresolved_action_without_changing_complete_values():
    """Serialize missing proof as unresolved, preserving every complete field."""
    # Format one completed record first, then change only its proof status.
    authority, state, profiled = _host_boundary()
    complete = snapshot.project_snapshot(authority, state, profiled, [True, True], 3)
    status = profiled.result.replace(unresolved=np.asarray([[True, False]]))
    unknown = snapshot.project_snapshot(
        authority, state, profiled._replace(result=status), [True, True], 3,
    )

    # A neutral exact result remains the established v12 shape. Missing proof
    # adds only a truthful sparse status, never Follow or Violation evidence.
    expected_keys = set(snapshot.ACTION_FACTS) | {
        "action_id", "legal", "follows", "violations", "rules", "focus",
        "focus_bad_touch_cards", "side_bad_touch_cards",
    }
    assert set(complete["actions"][0]) == expected_keys
    assert unknown["actions"][0].get("unresolved") is True
    assert unknown["actions"][0]["follows"] is False
    assert unknown["actions"][0]["violations"] is False
    del unknown["actions"][0]["unresolved"]
    assert unknown == complete


def _render_snapshot(document):
    """Render recorded facts through the ordinary public report adapters.

    Args:
        document: Canonical two-seat snapshot with one card in each hand.

    Returns:
        The complete terminal inspection text.
    """
    # Keep the fixture small without replacing either presentation boundary.
    names = ("Alice", "Bob")
    topology = game_topology.Topology(2, 1, 13, 12)
    actions = action_report.action_rows(
        document, topology=topology, names_by_seat=names,
    )
    completed = report.BoundaryReport(
        run_seed=3, game_index=0, game_seed=3, replay_boundary=0,
        num_players=2, hand_size=1, action_count=13, turn=0,
        played_actions=(), observer_seat=0, acting_seat=0,
        acting_roster_player=0, player_names_by_seat=names,
        physical_turn_order=names, roster_player_by_seat=(0, 1),
        players=tuple(
            {"seat": seat, "roster_player": seat, "name": name}
            for seat, name in enumerate(names)
        ),
        authority_hands=(), game_state_rows=(), beliefs=snapshot_display.belief_rows(document),
        actions=tuple({**action, "capacity_overflow": False} for action in actions),
        hsm_state_bytes=0, existing_capacity_overflow=False,
        legal_action_count=2, hsm_call_count=1, snapshot=document,
        timings=dict.fromkeys((
            "initialization", "selected_step_compilation", "prefix_replay",
            "catalogue_compilation", "catalogue_hsm_call", "host_projection",
        ), 0.0),
    )
    return report_text.render_boundary(completed)


def test_terminal_distinguishes_unresolved_action_from_exact_neutral():
    """Show missing action proof explicitly while preserving neutral results."""
    # Both actions are neutral first; only the discard then loses its proof.
    authority, state, profiled = _host_boundary()
    complete = snapshot.project_snapshot(authority, state, profiled, [True, True], 3)
    status = profiled.result.replace(unresolved=np.asarray([[True, False]]))
    unknown = snapshot.project_snapshot(
        authority, state, profiled._replace(result=status), [True, True], 3,
    )
    rendered = _render_snapshot(unknown)
    assert "Discard card 0 (0)  ? UNKNOWN" in rendered
    assert "Play card 0 (1)\n" in rendered
    assert "UNKNOWN" not in _render_snapshot(complete)
    assert "FOLLOWS" not in rendered
    assert "VIOLATES" not in rendered


def test_terminal_keeps_incomplete_evidence_distinct_from_negative_facts():
    """Render proved identities while showing exactly which evidence is open."""
    # These recorded diagnostic gaps do not change the exact neutral verdict.
    authority, state, profiled = _host_boundary()
    document = snapshot.project_snapshot(authority, state, profiled, [True, True], 3)
    complete_text = _render_snapshot(document)
    document["actions"][1]["unresolved_evidence"] = [
        "known_playable", "good_touch_playable",
    ]
    first = document["hands"][0]["cards"][0]
    first["unresolved_evidence"] = ["meanings.finesse", "ready.finesse"]
    second = document["hands"][1]["cards"][0]
    second["meanings"]["play"] = ["R1"]
    second["unresolved_evidence"] = ["meanings.play"]

    # Missing proof is not a cross, and a partial identity set keeps its known
    # member rather than replacing that certified R1 with an empty unknown.
    rendered = _render_snapshot(document)
    assert "Known playable ? UNKNOWN" in rendered
    assert "Good Touch ? UNKNOWN" in rendered
    assert "Finesse: ? UNKNOWN" in rendered
    assert "Ready Finesse: ? UNKNOWN" in rendered
    assert "Play: R1 (incomplete)" in rendered
    assert "Known playable ✗" not in rendered
    assert "UNKNOWN" not in complete_text
    assert "(incomplete)" not in complete_text


def test_terminal_preserves_a_proved_clue_with_incomplete_identity_details():
    """A certified Play meaning can have an unfinished set of focus identities."""
    # Keep the known R1 meaning while another focus identity remains unsettled.
    authority, state, profiled = _host_boundary()
    document = snapshot.project_snapshot(authority, state, profiled, [True, True], 3)
    clue = {
        **document["actions"][1], "action_id": 2, "play_meaning": True,
        "focus": [{"card_id": 1, "seat": 1, "hand_slot": 0}],
        "meaning_identities": {"immediate_play": ["R1"]},
        "unresolved_evidence": ["meaning_identities.immediate_play"],
    }
    document["actions"].append(clue)

    # The meaning stays positive, but its displayed identities cannot look exact.
    rendered = _render_snapshot(document)
    assert "Play ✓ (R1) (incomplete)" in rendered
    assert "Play ? UNKNOWN" not in rendered


def _complete_fields():
    """Prepare completed field certificates on the existing host fixture axes.

    Returns:
        The real diagnostic completeness payload without numerical execution.
    """
    # Each field begins exact; the test below removes only specified proofs.
    cards = np.ones((1, 2, 1), bool)
    boundary = BoundaryCompleteness(
        np.ones(cards.shape + (hsm_types.NUM_CARD_NOTES,), bool),
        np.ones(cards.shape + (3,), bool), cards, cards, cards, cards,
        np.ones(1, bool),
    )
    rules = np.ones((1, 2, len(rule_hierarchy.RuleKind)), bool)
    return profiler_evidence.ProfileCompleteness(
        rules, rules, np.ones((1, 2, len(snapshot.ACTION_FACTS)), bool),
        np.ones((1, 2, 5), bool), np.ones((1, 2, 3), bool), boundary, np.ones(1, bool),
    )


def test_snapshot_marks_only_incomplete_requested_evidence_fields():
    """Preserve exact JSON while exposing uncertainty in the affected evidence."""
    # Displaying a lower false or empty set alone would hide an unresolved
    # diagnostic. Sparse paths retain that distinction without changing v12.
    authority, state, profiled = _host_boundary()
    complete = _complete_fields()
    profiled.evidence.completeness = complete
    original = snapshot.project_snapshot(authority, state, profiled, [True, True], 3)
    facts = complete.facts.copy()
    facts[0, 1, 0] = False
    rules = complete.rule_follows.copy()
    rules[0, 1, int(rule_hierarchy.RuleKind.PLAY_RESPONSE)] = False
    notes = complete.boundary.card_notes.copy()
    notes[0, 1, 0, int(hsm_types.CardNoteKind.FINESSE)] = False
    ready = complete.boundary.ready.copy()
    ready[0, 1, 0, 2] = False
    cards = np.asarray([[[True], [False]]])
    boundary = BoundaryCompleteness(notes, ready, cards, cards, cards, cards, np.asarray([False]))
    profiled.evidence.completeness = complete._replace(
        facts=facts, rule_follows=rules, boundary=boundary,
        actions_available=np.asarray([False]),
    )
    changed = snapshot.project_snapshot(authority, state, profiled, [True, True], 3)

    assert set(changed["actions"][1].get("unresolved_evidence", ())) == {
        "known_playable", "rules.play_response.follows",
    }
    card = changed["hands"][1]["cards"][0]
    assert set(card.get("unresolved_evidence", ())) == {
        "meanings.finesse", "ready.finesse", "conditions", "known_trash",
        "observed_finesse", "note_identities",
    }
    assert set(changed.get("unresolved_evidence", ())) == {
        "actions_available", "required_finesse_cards", "prioritized_finesse_card_id",
    }
    del changed["actions"][1]["unresolved_evidence"]
    del card["unresolved_evidence"]
    del changed["unresolved_evidence"]
    assert changed == original

"""Completed profiler reports reach ordinary player notes through live orchestration."""

from dataclasses import replace

from rl.hsm_profiler.configuration import parse_args

from hanabi_live.control_api import ResearchControlClient
from hanabi_live.live_hsm_profiler import profiler_control_client_factory
from hanabi_live.profiler_report_bridge import ProfilerReportBridge, ReportTarget
import pytest

from profiler_note_test_support import (
    ProfilerTerminal,
    card,
    note_authority,
    profiler_socket,
    report,
)

pytestmark = pytest.mark.parametrize("unified", [False, True])


def test_observed_finesse_clears_without_resolving_owner_condition(unified) -> None:
    """Deliver observation, its removal, and later owner knowledge separately.

    Args:
        unified: Whether the game uses the unified live-session interface.
    """
    # The observer's attribution never replaces the owner's original condition.
    conditional = {**card(4, 3), "card_id": 19}
    conditional["conditions"] = [{
        "meaning": "finesse", "identities": ["W1"],
        "condition": {
            "kind": "non_response", "card_id": 18, "seat": 3, "hand_slot": 3,
        },
    }]
    observed = {
        **conditional, "observed_finesse": ["W1"], "note_identities": ["W1"],
    }
    established = {**card(4, 3, "finesse", ["W1"]), "card_id": 19}
    stages = [
        (observed, "[f][p1]"),
        (conditional, ""),
        (established, "[f][p1]"),
    ]

    # Reports target each acting observer's notebook through the existing bridge.
    with profiler_socket() as worker, note_authority() as authority:
        with ProfilerReportBridge() as bridge:
            client = profiler_control_client_factory(
                ResearchControlClient, ProfilerTerminal(worker.address),
                report_bridge=bridge,
            )(base_url=authority.url, admin_token="test-token")
            create_game(client, unified)
            for turn, (reported_card, expected) in enumerate(stages):
                assert worker.requests.get(timeout=2)["turn"] == turn
                response = report(turn, [reported_card])
                worker.responses.put(response)
                payload = authority.updates.get(timeout=2)[2]
                assert payload["observer_seat"] == turn
                assert payload["notes"] == [{"order": 19, "note": expected}]
                if turn < 2:
                    authority.actions.append({
                        "turn_index": turn, "type": 3, "target": turn + 1, "value": 1,
                    })
                    client.get_session_status("notes")

    assert conditional["meanings"]["finesse"] == []
    assert conditional["conditions"][0]["condition"]["card_id"] == 18


def test_observed_finesse_follows_original_card_after_an_older_play(unified) -> None:
    """Move the original marker without transferring it to the replacement draw.

    Args:
        unified: Whether the game uses the unified live-session interface.
    """
    # Bob's original card moves left when he plays his oldest card, native order 4.
    original = {
        **card(1, 3), "card_id": 7, "observed_finesse": ["W1"],
        "note_identities": ["W1"],
    }
    moved = {**original, "hand_slot": 2}
    replacement = {**card(1, 3), "card_id": 20, "physical_identity": "W1"}
    stages = [([original], [7]), ([original], [7]), ([moved, replacement], [7, 20])]
    actions = [
        {"turn_index": 0, "type": 3, "target": 1, "value": 1},
        {"turn_index": 1, "type": 0, "target": 4, "value": 0},
    ]

    # The report keeps its stable ID while the bridge resolves current live orders.
    with profiler_socket() as worker, note_authority() as authority:
        with ProfilerReportBridge() as bridge:
            client = profiler_control_client_factory(
                ResearchControlClient, ProfilerTerminal(worker.address),
                report_bridge=bridge,
            )(base_url=authority.url, admin_token="test-token")
            create_game(client, unified)
            for turn, (cards, orders) in enumerate(stages):
                assert worker.requests.get(timeout=2)["turn"] == turn
                response = report(turn, cards)
                worker.responses.put(response)
                payload = authority.updates.get(timeout=2)[2]
                assert payload["observer_seat"] == turn
                assert payload["notes"] == [
                    {"order": order, "note": "[f][p1]" if order == 7 else ""}
                    for order in orders
                ]
                if turn < len(actions):
                    authority.actions.append(actions[turn])
                    client.get_session_status("notes")


def create_game(client, unified, num_players=5) -> None:
    """Create the same seeded live game for each delivery scenario.

    Args:
        client: Control client with the profiler bridge attached.
        unified: Whether the live game uses the unified session interface.
        num_players: Number of physical hands in the requested game.
    """
    # Each scenario starts from a fresh attempt with the requested hand geometry.
    client.create_single_game(
        {
            "unified": unified,
            "game": {"game_seed": 0},
            "roster_players": [{}] * num_players,
        }
    )


@pytest.mark.parametrize(
    ("identity", "established_note"), [("G2", "[f][g2]"), ("W1", "[f][p1]")]
)
def test_conditional_finesse_suppression_promotion_and_clearing(
    unified,
    identity,
    established_note,
) -> None:
    """Deliver each semantic stage to the same stable card's ordinary live note.

    Args:
        unified: Whether the live game uses the unified session interface.
        identity: Identity whose conditional and established reports are delivered.
        established_note: Expected live marker, including white-to-purple notation.
    """
    # Each snapshot names the same stable card while only its evidence changes.
    conditional = {**card(4, 3), "card_id": 19}
    conditional["conditions"] = [
        {
            "meaning": "finesse",
            "identities": [identity],
            "condition": {
                "kind": "non_response",
                "card_id": 18,
                "seat": 3,
                "hand_slot": 3,
            },
        },
    ]
    established = {**card(4, 3, "finesse", [identity]), "card_id": 19}
    cleared = {**card(4, 3), "card_id": 19}
    stages = [(conditional, ""), (established, established_note), (cleared, "")]

    # Complete successive reports through the existing live session and note API.
    with profiler_socket() as worker, note_authority() as authority:
        with ProfilerReportBridge() as bridge:
            client = profiler_control_client_factory(
                ResearchControlClient,
                ProfilerTerminal(worker.address),
                report_bridge=bridge,
            )(base_url=authority.url, admin_token="test-token")
            create_game(client, unified)
            for turn, (reported_card, expected) in enumerate(stages):
                assert worker.requests.get(timeout=2)["turn"] == turn
                worker.responses.put(report(turn, [reported_card]))
                payload = authority.updates.get(timeout=2)[2]
                assert payload["observer_seat"] == turn
                assert payload["notes"] == [{"order": 19, "note": expected}]
                if turn < 2:
                    authority.actions.append(
                        {
                            "turn_index": turn,
                            "type": 3,
                            "target": turn + 1,
                            "value": 1,
                        }
                    )
                    client.get_session_status("notes")

    # Sending the suppressed note cannot promote the report's conditional record.
    assert conditional["meanings"]["finesse"] == []


@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_live_report_writes_all_hands_only_after_completion(
    capsys, num_players, unified
) -> None:
    """Write the observer's notebook only after the report completes.

    Args:
        capsys: Capture terminal output to catch unexpected delivery errors.
        num_players: Number of seats whose native hand layout must be respected.
        unified: Whether the live game uses the unified session interface.
    """
    # Hold the report until the bridge has queued the opening boundary.
    with profiler_socket() as worker, note_authority() as authority:
        with ProfilerReportBridge() as bridge:
            client = profiler_control_client_factory(
                ResearchControlClient,
                ProfilerTerminal(worker.address),
                report_bridge=bridge,
            )(base_url=authority.url, admin_token="test-token")
            create_game(client, unified, num_players)
            assert worker.requests.get(timeout=2)["turn"] == 0
            assert authority.updates.empty()
            worker.responses.put(
                report(
                    0,
                    [card(0, 0), card(1, 2, "finesse", ["R1", "Y1"])],
                    actions=[
                        {
                            "action_id": 0,
                            "legal": True,
                            "follows": False,
                            "violations": False,
                        }
                    ],
                )
            )
            path, authorization, payload = authority.updates.get(timeout=2)

    assert path == "/research/sessions/notes/notes"
    assert authorization == "Bearer test-token"
    assert payload == expected_initial_report(num_players)
    assert capsys.readouterr().err == ""


def test_late_reports_keep_turn_order_and_boundary_card_orders(unified) -> None:
    """Keep Bob's delayed notes and Cathy's drawn hand on separate stable cards.

    Args:
        unified: Whether the live game uses the unified session interface.
    """
    # Deliver successive reports after live actions have already shifted a hand.
    with profiler_socket() as worker, note_authority() as authority:
        with ProfilerReportBridge() as bridge:
            client = profiler_control_client_factory(
                ResearchControlClient,
                ProfilerTerminal(worker.address),
                report_bridge=bridge,
            )(base_url=authority.url, admin_token="test-token")
            create_game(client, unified)
            assert worker.requests.get(timeout=2)["turn"] == 0
            worker.responses.put(report(0, []))
            authority.updates.get(timeout=2)
            authority.actions.extend(
                [
                    {"turn_index": 0, "type": 3, "target": 1, "value": 1},
                    {"turn_index": 1, "type": 0, "target": 7, "value": 0},
                ]
            )
            client.get_session_status("notes")
            client.get_session_status("notes")
            assert worker.requests.get(timeout=2)["preset_actions"] == [28]
            assert authority.updates.empty()
            worker.responses.put(
                report(
                    1,
                    [
                        card(1, 2, "good_touch", ["R1", "Y1", "G1", "W1", "B1"]),
                        card(1, 3, "play", ["R1", "Y1", "G1", "W1", "B1"]),
                    ],
                )
            )
            bob = authority.updates.get(timeout=2)[2]
            assert worker.requests.get(timeout=2)["preset_actions"] == [28, 7]
            worker.responses.put(
                report(
                    2,
                    [
                        card(1, 2, "good_touch", ["R1", "Y1", "W1", "B1"]),
                        card(1, 3),
                    ],
                )
            )
            cathy = authority.updates.get(timeout=2)[2]

    assert bob["observer_seat"] == 1
    assert bob["notes"] == [
        {"order": 6, "note": "r1,y1,g1,p1,b1"},
        {"order": 7, "note": "r1,y1,g1,p1,b1"},
    ]
    assert cathy["observer_seat"] == 2
    assert cathy["notes"] == [{"order": 6, "note": "r1,y1,p1,b1"}, {"order": 20, "note": ""}]


@pytest.mark.parametrize("failure", ["calculation", "delivery"])
def test_failed_report_logs_once_and_later_reports_continue(
    failure, caplog, unified
) -> None:
    """Report a failed boundary while allowing later delivery to continue.

    Args:
        failure: Calculation or delivery failure injected into the first report.
        caplog: Capture the single diagnostic identifying the failed boundary.
        unified: Whether the live game uses the unified session interface.
    """
    # Fail one boundary, then let the next completed report use the same bridge.
    with profiler_socket() as worker, note_authority() as authority:
        with ProfilerReportBridge() as bridge:
            client = profiler_control_client_factory(
                ResearchControlClient,
                ProfilerTerminal(worker.address),
                report_bridge=bridge,
            )(base_url=authority.url, admin_token="test-token")
            create_game(client, unified)
            worker.requests.get(timeout=2)
            authority.actions.append(
                {"turn_index": 0, "type": 3, "target": 1, "value": 1}
            )
            client.get_session_status("notes")
            if failure == "calculation":
                worker.responses.put({"error": "deliberate calculation failure"})
            else:
                authority.reject_next = True
                worker.responses.put(report(0, [card(0, 0)]))
                authority.updates.get(timeout=2)
            assert worker.requests.get(timeout=2)["turn"] == 1
            assert authority.updates.empty()
            worker.responses.put(
                report(1, [card(1, 2, "good_touch", ["R1", "Y1", "G1", "W1", "B1"])])
            )
            assert authority.updates.get(timeout=2)[2]["observer_seat"] == 1

    assert len(caplog.records) == 1
    assert "turn 0" in caplog.text and "observer seat 0" in caplog.text
    assert "deliberate" in caplog.text


@pytest.mark.parametrize("completed", [True, False])
def test_restart_skips_old_work_and_delivers_the_new_attempt(
    completed, caplog, unified
) -> None:
    """Prevent late completion from writing into a replacement attempt.

    Args:
        completed: Whether the old report completes successfully or fails.
        caplog: Capture unexpected delivery failures during replacement.
        unified: Whether the live game uses the unified session interface.
    """
    # Reuse the worker while one old report is pending and another is queued.
    with profiler_socket() as worker, note_authority() as authority:
        with ProfilerReportBridge() as bridge:
            terminal = ProfilerTerminal(worker.address)
            client = profiler_control_client_factory(
                ResearchControlClient, terminal, report_bridge=bridge
            )(base_url=authority.url, admin_token="test-token")
            create_game(client, unified)
            old_request = worker.requests.get(timeout=2)
            authority.actions.append(
                {"turn_index": 0, "type": 3, "target": 1, "value": 1}
            )
            client.get_session_status("notes")
            client.restart_single_game("notes", {"game_seed": 0})
            worker.responses.put(
                report(0, [card(0, 0, "play", ["R1"])])
                if completed
                else {"error": "obsolete calculation failed"}
            )
            new_request = worker.requests.get(timeout=2)
            assert new_request["turn"] == 0
            assert new_request["attempt_id"] != old_request["attempt_id"]
            assert worker.requests.empty()
            assert authority.updates.empty()
            worker.responses.put(report(0, [card(0, 0, "play", ["Y1"])]))
            payload = authority.updates.get(timeout=2)[2]

    assert payload["expected_attempt_id"] == 2
    assert payload["notes"] == [{"order": 0, "note": "y1"}]
    assert caplog.text == ""


def test_known_trash_and_clearing_use_the_same_batch_delivery(unified) -> None:
    """Clear an ordinary trash note when a later report withdraws that verdict.

    Args:
        unified: Whether the live game uses the unified session interface.
    """
    # First deliver definite Trash, then retain only a partial Trash identity set.
    with profiler_socket() as worker, note_authority() as authority:
        with ProfilerReportBridge() as bridge:
            client = profiler_control_client_factory(
                ResearchControlClient,
                ProfilerTerminal(worker.address),
                report_bridge=bridge,
            )(base_url=authority.url, admin_token="test-token")
            create_game(client, unified)
            worker.requests.get(timeout=2)
            known = {
                **card(4, 1, "duplicated", ["R3"]), "known_trash": True,
            }
            worker.responses.put(report(0, [known]))
            assert authority.updates.get(timeout=2)[2]["notes"] == [
                {"order": 17, "note": "[trash][r3]"}
            ]
            authority.actions.append(
                {"turn_index": 0, "type": 3, "target": 1, "value": 1}
            )
            client.get_session_status("notes")
            worker.requests.get(timeout=2)
            worker.responses.put(report(1, [card(4, 1, "trash", ["R1", "Y1"])]))
            assert authority.updates.get(timeout=2)[2]["notes"] == [
                {"order": 17, "note": ""}
            ]


def expected_initial_report(num_players):
    """Describe the independently specified initial note and unclassified action batch.

    Args:
        num_players: Player count determining hand size and action geometry.

    Returns:
        Initial note batch and candidate-action snapshot for this player count.
    """

    # Build the initial note and action payload with the topology’s correct physical
    # card order.
    return {
        "expected_table_id": 7,
        "expected_attempt_id": 1,
        "observer_seat": 0,
        "notes": [
            {"order": 0, "note": ""},
            {"order": 7 if num_players <= 3 else 6, "note": "[f][r1,y1]"},
        ],
        "action_snapshot": {
            "boundary": 0,
            "actions": [
                {
                    "type": 1,
                    "target": 0,
                    "value": 0,
                    "follows": False,
                    "violations": False,
                },
            ],
        },
    }


@pytest.mark.parametrize("completed", [True, False])
def test_reused_socket_drops_old_queued_and_awaiting_attempts(
    completed, caplog, unified
) -> None:
    """Keep old jobs and failures out of a new attempt on the same worker socket.

    Args:
        completed: Whether the outstanding old request succeeds or fails.
        caplog: Capture errors that an obsolete attempt must not publish.
        unified: Exercise this contract under both live-session test modes.
    """
    # Freeze one outstanding and one queued request before reusing the worker.
    config = parse_args(["--inspect-boundary", "--seed", "0", "--turn", "0"])
    hands = [[seat * 4 + slot for slot in range(4)] for seat in range(5)]
    with profiler_socket() as worker, note_authority() as authority:
        client = ResearchControlClient(base_url=authority.url, admin_token="test-token")
        old = ReportTarget(client, "notes", 7, 1)
        new = replace(old, attempt_id=2)
        with ProfilerReportBridge() as bridge:
            bridge.activate(worker.address, attempt_id="old-worker-attempt")
            bridge.submit(
                config, worker.address, old, hands, attempt_id="old-worker-attempt"
            )
            assert worker.requests.get(timeout=2)["attempt_id"] == "old-worker-attempt"
            bridge.submit(
                replace(config, turn=1),
                worker.address,
                old,
                hands,
                attempt_id="old-worker-attempt",
            )
            bridge.activate(worker.address, attempt_id="new-worker-attempt")
            bridge.submit(
                config, worker.address, new, hands, attempt_id="new-worker-attempt"
            )
            worker.responses.put(
                report(0, [card(0, 0, "play", ["R1"])])
                if completed
                else {"error": "obsolete calculation"}
            )
            request = worker.requests.get(timeout=2)
            assert request["attempt_id"] == "new-worker-attempt"
            assert request["turn"] == 0
            assert authority.updates.empty()
            worker.responses.put(report(0, [card(0, 0, "play", ["Y1"])]))
            payload = authority.updates.get(timeout=2)[2]

    assert payload["expected_attempt_id"] == 2
    assert payload["notes"] == [{"order": 0, "note": "y1"}]
    assert caplog.text == ""


def test_attempt_is_rechecked_after_note_formatting(monkeypatch, unified) -> None:
    """Drop a report when its attempt changes after calculation but before writing.

    Args:
        monkeypatch: Insert a deterministic restart while card notes are formatted.
        unified: Exercise this contract under both live-session test modes.
    """
    from hanabi_live import profiler_report_bridge as bridge_module

    # Restart within formatting to expose the gap after the first freshness check.
    config = parse_args(["--inspect-boundary", "--seed", "0", "--turn", "0"])
    hands = [[seat * 4 + slot for slot in range(4)] for seat in range(5)]
    format_note = bridge_module.format_card_note
    with profiler_socket() as worker, note_authority() as authority:
        client = ResearchControlClient(base_url=authority.url, admin_token="test-token")
        target = ReportTarget(client, "notes", 7, 1)
        with ProfilerReportBridge() as bridge:

            def restart_before_write(card_report):
                """Replace the attempt after calculating the old report's first note.

                Args:
                    card_report: Card being formatted by the delivery consumer.

                Returns:
                    The same formatted note after scheduling the replacement.
                """
                # Restore formatting immediately so the replacement runs normally.
                monkeypatch.setattr(bridge_module, "format_card_note", format_note)
                bridge.activate(worker.address, attempt_id="new-worker-attempt")
                bridge.submit(
                    config,
                    worker.address,
                    replace(target, attempt_id=2),
                    hands,
                    attempt_id="new-worker-attempt",
                )
                return format_note(card_report)

            monkeypatch.setattr(bridge_module, "format_card_note", restart_before_write)
            bridge.activate(worker.address, attempt_id="old-worker-attempt")
            bridge.submit(
                config, worker.address, target, hands, attempt_id="old-worker-attempt"
            )
            worker.requests.get(timeout=2)
            worker.responses.put(report(0, [card(0, 0, "play", ["R1"])]))
            assert worker.requests.get(timeout=2)["attempt_id"] == "new-worker-attempt"
            assert authority.updates.empty()
            worker.responses.put(report(0, [card(0, 0, "play", ["Y1"])]))
            assert authority.updates.get(timeout=2)[2]["expected_attempt_id"] == 2

"""Completed profiler reports reach ordinary player notes through live orchestration."""

from hanabi_live.control_api import ResearchControlClient
from hanabi_live.live_hsm_profiler import profiler_control_client_factory
import pytest

from profiler_note_test_support import (
    ProfilerTerminal,
    card,
    note_authority,
    profiler_socket,
    report,
)

pytestmark = pytest.mark.parametrize("unified", [False, True])


@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_live_report_writes_all_hands_only_after_completion(
    capsys, num_players, unified
) -> None:
    """A completed report writes the observer's notebook through the control API."""
    from hanabi_live.profiler_report_bridge import ProfilerReportBridge

    with profiler_socket() as worker, note_authority() as authority:
        with ProfilerReportBridge() as bridge:
            client = profiler_control_client_factory(
                ResearchControlClient,
                ProfilerTerminal(worker.address),
                report_bridge=bridge,
            )(base_url=authority.url, admin_token="test-token")
            client.create_single_game(
                {
                    "unified": unified,
                    "game": {"game_seed": 0},
                    "roster_players": [{}] * num_players,
                }
            )
            assert worker.requests.get(timeout=2)["turn"] == 0
            assert authority.updates.empty()
            worker.responses.put(
                report(
                    0,
                    [card(0, 0), card(1, 2, "Finesse", 33)],
                    actions=[{"action_id": 0, "follows": False, "violations": False}],
                )
            )
            path, authorization, payload = authority.updates.get(timeout=2)

    assert path == "/research/sessions/notes/notes"
    assert authorization == "Bearer test-token"
    assert payload == expected_initial_report(num_players)
    assert capsys.readouterr().err == ""


def test_late_reports_keep_turn_order_and_boundary_card_orders(unified) -> None:
    """Bob's delayed report and Cathy's drawn hand keep separate stable cards."""
    from hanabi_live.profiler_report_bridge import ProfilerReportBridge

    with profiler_socket() as worker, note_authority() as authority:
        with ProfilerReportBridge() as bridge:
            client = profiler_control_client_factory(
                ResearchControlClient,
                ProfilerTerminal(worker.address),
                report_bridge=bridge,
            )(base_url=authority.url, admin_token="test-token")
            client.create_single_game(
                {
                    "unified": unified,
                    "game": {"game_seed": 0},
                    "roster_players": [{}] * 5,
                }
            )
            assert worker.requests.get(timeout=2)["turn"] == 0
            worker.responses.put(report(0, []))
            authority.updates.get(timeout=2)
            authority.actions.append(
                {"turn_index": 0, "type": 3, "target": 1, "value": 1}
            )
            authority.actions.append(
                {"turn_index": 1, "type": 0, "target": 7, "value": 0}
            )
            client.get_session_status("notes")
            client.get_session_status("notes")
            assert worker.requests.get(timeout=2)["preset_actions"] == [28]
            assert authority.updates.empty()
            worker.responses.put(
                report(
                    1, [card(1, 2, "Good Touch", 1082401), card(1, 3, "Play", 1082401)]
                )
            )
            bob = authority.updates.get(timeout=2)[2]
            assert worker.requests.get(timeout=2)["preset_actions"] == [28, 7]
            worker.responses.put(
                report(2, [card(1, 2, "Good Touch", 1081377), card(1, 3)])
            )
            cathy = authority.updates.get(timeout=2)[2]

    assert bob["observer_seat"] == 1
    assert bob["notes"] == [
        {"order": 6, "note": "rygpb1"},
        {"order": 7, "note": "rygpb1"},
    ]
    assert cathy["observer_seat"] == 2
    assert cathy["notes"] == [{"order": 6, "note": "rypb1"}, {"order": 20, "note": ""}]


@pytest.mark.parametrize("failure", ["calculation", "delivery"])
def test_failed_report_logs_once_and_later_reports_continue(
    failure, caplog, unified
) -> None:
    """A failed boundary leaves later delivery usable and identifies its cause."""
    from hanabi_live.profiler_report_bridge import ProfilerReportBridge

    with profiler_socket() as worker, note_authority() as authority:
        with ProfilerReportBridge() as bridge:
            client = profiler_control_client_factory(
                ResearchControlClient,
                ProfilerTerminal(worker.address),
                report_bridge=bridge,
            )(base_url=authority.url, admin_token="test-token")
            client.create_single_game(
                {
                    "unified": unified,
                    "game": {"game_seed": 0},
                    "roster_players": [{}] * 5,
                }
            )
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
            worker.responses.put(report(1, [card(1, 2, "Good Touch", 1082401)]))
            assert authority.updates.get(timeout=2)[2]["observer_seat"] == 1

    assert len(caplog.records) == 1
    assert "turn 0" in caplog.text and "observer seat 0" in caplog.text
    assert "deliberate" in caplog.text


@pytest.mark.parametrize("completed", [True, False])
def test_restart_skips_old_work_and_delivers_the_new_attempt(
    completed, caplog, unified
) -> None:
    """Late completion and cancellation cannot write into a replacement attempt."""
    from hanabi_live.profiler_report_bridge import ProfilerReportBridge

    with (
        profiler_socket() as old,
        profiler_socket() as new,
        note_authority() as authority,
    ):
        with ProfilerReportBridge() as bridge:
            terminal = ProfilerTerminal(old.address)
            client = profiler_control_client_factory(
                ResearchControlClient, terminal, report_bridge=bridge
            )(base_url=authority.url, admin_token="test-token")
            client.create_single_game(
                {
                    "unified": unified,
                    "game": {"game_seed": 0},
                    "roster_players": [{}] * 5,
                }
            )
            old.requests.get(timeout=2)
            authority.actions.append(
                {"turn_index": 0, "type": 3, "target": 1, "value": 1}
            )
            client.get_session_status("notes")
            terminal.session_directory = new.address.parent
            client.restart_single_game("notes", {"game_seed": 0})
            old.responses.put(
                report(0, [card(0, 0, "Play", 1)])
                if completed
                else {"error": "worker stopped"}
            )
            assert new.requests.get(timeout=2)["turn"] == 0
            assert old.requests.empty()
            assert authority.updates.empty()
            new.responses.put(report(0, [card(0, 0, "Play", 32)]))
            payload = authority.updates.get(timeout=2)[2]

    assert payload["expected_attempt_id"] == 2
    assert payload["notes"] == [{"order": 0, "note": "y1"}]
    assert caplog.text == ""


def test_known_trash_and_clearing_use_the_same_batch_delivery(unified) -> None:
    """The report Boolean drives trash and its later disappearance for any hand."""
    from hanabi_live.profiler_report_bridge import ProfilerReportBridge

    with profiler_socket() as worker, note_authority() as authority:
        with ProfilerReportBridge() as bridge:
            client = profiler_control_client_factory(
                ResearchControlClient,
                ProfilerTerminal(worker.address),
                report_bridge=bridge,
            )(base_url=authority.url, admin_token="test-token")
            client.create_single_game(
                {
                    "unified": unified,
                    "game": {"game_seed": 0},
                    "roster_players": [{}] * 5,
                }
            )
            worker.requests.get(timeout=2)
            known = {**card(4, 1, "Finesse", 33), "known_trash": True}
            worker.responses.put(report(0, [known]))
            assert authority.updates.get(timeout=2)[2]["notes"] == [
                {"order": 17, "note": "trash"}
            ]
            authority.actions.append(
                {"turn_index": 0, "type": 3, "target": 1, "value": 1}
            )
            client.get_session_status("notes")
            worker.requests.get(timeout=2)
            worker.responses.put(report(1, [card(4, 1, "Trash", 33)]))
            assert authority.updates.get(timeout=2)[2]["notes"] == [
                {"order": 17, "note": ""}
            ]


def expected_initial_report(num_players):
    """Describe the independently specified initial note and unclassified action batch."""
    return {
        "expected_table_id": 7,
        "expected_attempt_id": 1,
        "observer_seat": 0,
        "notes": [
            {"order": 0, "note": ""},
            {"order": 7 if num_players <= 3 else 6, "note": "[f] [ry1]"},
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

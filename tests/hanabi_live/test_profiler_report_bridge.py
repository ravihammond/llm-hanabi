"""Completed profiler reports reach ordinary player notes through live orchestration."""

from hanabi_live.control_api import ResearchControlClient
from hanabi_live.live_hsm_profiler import profiler_control_client_factory
from hanabi_live.profiler_report_bridge import ProfilerReportBridge
import pytest

from profiler_note_test_support import (
    ProfilerTerminal,
    card,
    note_authority,
    profiler_socket,
    report,
)

pytestmark = pytest.mark.parametrize("unified", [False, True])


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
        {"order": 6, "note": "rygpb1"},
        {"order": 7, "note": "rygpb1"},
    ]
    assert cathy["observer_seat"] == 2
    assert cathy["notes"] == [{"order": 6, "note": "rypb1"}, {"order": 20, "note": ""}]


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
        completed: Whether the old report completes or its worker is stopped.
        caplog: Capture unexpected delivery failures during replacement.
        unified: Whether the live game uses the unified session interface.
    """
    # Replace the worker while its old report is still pending.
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
            create_game(client, unified)
            old.requests.get(timeout=2)
            authority.actions.append(
                {"turn_index": 0, "type": 3, "target": 1, "value": 1}
            )
            client.get_session_status("notes")
            terminal.session_directory = new.address.parent
            client.restart_single_game("notes", {"game_seed": 0})
            old.responses.put(
                report(0, [card(0, 0, "play", ["R1"])])
                if completed
                else {"error": "worker stopped"}
            )
            assert new.requests.get(timeout=2)["turn"] == 0
            assert old.requests.empty()
            assert authority.updates.empty()
            new.responses.put(report(0, [card(0, 0, "play", ["Y1"])]))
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
            known = {**card(4, 1, "finesse", ["R1", "Y1"]), "known_trash": True}
            worker.responses.put(report(0, [known]))
            assert authority.updates.get(timeout=2)[2]["notes"] == [
                {"order": 17, "note": "trash"}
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

from __future__ import annotations

from io import BytesIO
from urllib import error

import pytest

from hanabi_live.control_api import ControlApiError, ResearchControlClient


class _FakeResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self) -> bytes:
        return self._body


def test_research_control_client_posts_authorized_single_game_payload(
    monkeypatch,
) -> None:
    captured = {}

    def fake_urlopen(request, *, timeout):
        captured["url"] = request.full_url
        captured["method"] = request.get_method()
        captured["headers"] = dict(request.header_items())
        captured["body"] = request.data
        captured["timeout"] = timeout
        return _FakeResponse(
            b"""
            {
              "game_id": "single_game_102",
              "mode": "single_game",
              "game_seed": 102,
              "layout_source": "payload",
              "seat_order": [1, 0],
              "join_links": {}
            }
            """
        )

    monkeypatch.setattr("hanabi_live.control_api.request.urlopen", fake_urlopen)
    client = ResearchControlClient(
        base_url="http://127.0.0.1:8081", admin_token="secret"
    )

    created = client.create_single_game({"mode": "single_game"})

    assert created.game_id == "single_game_102"
    assert captured["url"] == "http://127.0.0.1:8081/research/single-game"
    assert captured["method"] == "POST"
    assert captured["headers"]["Authorization"] == "Bearer secret"
    assert captured["headers"]["Content-type"] == "application/json"
    assert captured["body"] == b'{"mode": "single_game"}'
    assert captured["timeout"] == 10


def test_research_control_client_mints_bot_join_session(monkeypatch) -> None:
    captured = {}

    def fake_urlopen(request, *, timeout):
        captured["url"] = request.full_url
        captured["method"] = request.get_method()
        captured["headers"] = dict(request.header_items())
        captured["body"] = request.data
        captured["timeout"] = timeout
        return _FakeResponse(
            b"""
            {
              "game_id": "single_game_102",
              "roster_player_id": "roster_player_1",
              "join_credential": "bot-token",
              "server_url": "http://127.0.0.1:1212",
              "our_player_index": 0
            }
            """
        )

    monkeypatch.setattr("hanabi_live.control_api.request.urlopen", fake_urlopen)
    client = ResearchControlClient(
        base_url="http://127.0.0.1:8081", admin_token="secret"
    )

    created = client.create_bot_join_session(
        "single_game_102",
        roster_player_id="roster_player_1",
    )

    assert created.game_id == "single_game_102"
    assert created.roster_player_id == "roster_player_1"
    assert created.join_credential == "bot-token"
    assert created.server_url == "http://127.0.0.1:1212"
    assert created.our_player_index == 0
    assert (
        captured["url"]
        == "http://127.0.0.1:8081/research/sessions/single_game_102/bot-join-session"
    )
    assert captured["method"] == "POST"
    assert captured["headers"]["Authorization"] == "Bearer secret"
    assert captured["headers"]["Content-type"] == "application/json"
    assert captured["body"] == b'{"roster_player_id": "roster_player_1"}'
    assert captured["timeout"] == 10


def test_research_control_client_posts_single_game_restart(monkeypatch) -> None:
    captured = {}

    def fake_urlopen(request, *, timeout):
        captured["url"] = request.full_url
        captured["method"] = request.get_method()
        captured["headers"] = dict(request.header_items())
        captured["body"] = request.data
        captured["timeout"] = timeout
        return _FakeResponse(
            b'{"current_game_index": 3, "game_seed": 103, "restart_request": null}'
        )

    monkeypatch.setattr("hanabi_live.control_api.request.urlopen", fake_urlopen)
    client = ResearchControlClient(
        base_url="http://127.0.0.1:8081", admin_token="secret"
    )
    restart_payload = {
        "request_id": 7,
        "game_index": 3,
        "game_seed": 103,
        "seeded_initial_layout": {"seat_order": [0, 1]},
    }

    status = client.restart_single_game("single_game_102", restart_payload)

    assert status["current_game_index"] == 3
    assert (
        captured["url"]
        == "http://127.0.0.1:8081/research/sessions/single_game_102/restart"
    )
    assert captured["method"] == "POST"
    assert captured["headers"]["Authorization"] == "Bearer secret"
    assert captured["body"] == (
        b'{"request_id": 7, "game_index": 3, "game_seed": 103, '
        b'"seeded_initial_layout": {"seat_order": [0, 1]}}'
    )
    assert captured["timeout"] == 10


def test_research_control_client_publishes_authorized_hsm_snapshot(monkeypatch) -> None:
    captured = {}

    def fake_urlopen(request, *, timeout):
        captured["url"] = request.full_url
        captured["body"] = request.data
        return _FakeResponse(b'{"status": "published"}')

    monkeypatch.setattr("hanabi_live.control_api.request.urlopen", fake_urlopen)
    client = ResearchControlClient(
        base_url="http://127.0.0.1:8081", admin_token="secret"
    )

    result = client.publish_hsm_snapshot(
        "single_game_102",
        request_id=9,
        snapshot={"targetBoundary": 3, "plainText": "[hsm] exact"},
    )

    assert result == {"status": "published"}
    assert captured["url"].endswith(
        "/research/sessions/single_game_102/hsm-snapshot"
    )
    assert captured["body"] == (
        b'{"request_id": 9, "snapshot": '
        b'{"targetBoundary": 3, "plainText": "[hsm] exact"}}'
    )


def test_research_control_client_publishes_hsm_snapshot_failure(monkeypatch) -> None:
    captured = {}

    def fake_urlopen(request, *, timeout):
        captured["url"] = request.full_url
        captured["body"] = request.data
        return _FakeResponse(b'{"status": "published"}')

    monkeypatch.setattr("hanabi_live.control_api.request.urlopen", fake_urlopen)
    client = ResearchControlClient(
        base_url="http://127.0.0.1:8081", admin_token="secret"
    )

    result = client.publish_hsm_snapshot_failure(
        "single_game_102",
        request_id=9,
        error="HSM diagnostics unavailable.",
        failure={"category": "semantic_program_unsatisfiable"},
    )

    assert result == {"status": "published"}
    assert captured["url"].endswith(
        "/research/sessions/single_game_102/hsm-snapshot-failure"
    )
    assert captured["body"] == (
        b'{"request_id": 9, "error": "HSM diagnostics unavailable.", '
        b'"failure": {"category": "semantic_program_unsatisfiable"}}'
    )


def test_research_control_client_reports_rejected_payload(monkeypatch) -> None:
    def fake_urlopen(_request, *, timeout):
        raise error.HTTPError(
            url="http://127.0.0.1:8081/research/single-game",
            code=422,
            msg="unprocessable",
            hdrs=None,
            fp=BytesIO(b'{"detail":"Deck Order must contain 50 cards."}'),
        )

    monkeypatch.setattr("hanabi_live.control_api.request.urlopen", fake_urlopen)
    client = ResearchControlClient(
        base_url="http://127.0.0.1:8081", admin_token="secret"
    )

    with pytest.raises(ControlApiError, match="Deck Order must contain 50 cards"):
        client.create_single_game({"mode": "single_game"})

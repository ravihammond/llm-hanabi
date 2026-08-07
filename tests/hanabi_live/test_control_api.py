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
        return _FakeResponse(b"""
            {
              "game_id": "single_game_102",
              "mode": "single_game",
              "game_seed": 102,
              "layout_source": "payload",
              "seat_order": [1, 0],
              "join_links": {}
            }
            """)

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


def test_research_control_client_returns_the_unified_browser_join_link(
    monkeypatch,
) -> None:
    def fake_urlopen(_request, *, timeout):
        assert timeout == 10
        return _FakeResponse(b"""
            {
              "game_id": "single_game_102",
              "mode": "single_game",
              "game_seed": 102,
              "layout_source": "payload",
              "seat_order": [0, 1],
              "join_links": {},
              "unified_join_link": "http://127.0.0.1:1212/join/unified",
              "capabilities": ["unified_manual_v1"]
            }
            """)

    monkeypatch.setattr("hanabi_live.control_api.request.urlopen", fake_urlopen)
    client = ResearchControlClient(
        base_url="http://127.0.0.1:8081", admin_token="secret"
    )

    created = client.create_single_game({"mode": "single_game", "unified": True})

    assert created.unified_join_link == "http://127.0.0.1:1212/join/unified"
    assert created.capabilities == ("unified_manual_v1",)


def test_research_control_client_rejects_unified_response_without_capability(
    monkeypatch,
) -> None:
    def fake_urlopen(_request, *, timeout):
        assert timeout == 10
        return _FakeResponse(b"""
            {
              "game_id": "single_game_legacy",
              "mode": "single_game",
              "game_seed": 102,
              "layout_source": "payload",
              "seat_order": [0, 1],
              "join_links": {},
              "unified_join_link": "http://127.0.0.1:1212/join/unified"
            }
            """)

    monkeypatch.setattr("hanabi_live.control_api.request.urlopen", fake_urlopen)
    client = ResearchControlClient(
        base_url="http://127.0.0.1:8081", admin_token="secret"
    )

    with pytest.raises(ControlApiError, match="unified_manual_v1.*stale"):
        client.create_single_game({"mode": "single_game", "unified": True})


def test_research_control_client_rejects_unified_response_without_bearer_link(
    monkeypatch,
) -> None:
    def fake_urlopen(_request, *, timeout):
        assert timeout == 10
        return _FakeResponse(b"""
            {
              "game_id": "single_game_incompatible",
              "mode": "single_game",
              "game_seed": 102,
              "layout_source": "payload",
              "seat_order": [0, 1],
              "join_links": {},
              "capabilities": ["unified_manual_v1"]
            }
            """)

    monkeypatch.setattr("hanabi_live.control_api.request.urlopen", fake_urlopen)
    client = ResearchControlClient(
        base_url="http://127.0.0.1:8081", admin_token="secret"
    )

    with pytest.raises(ControlApiError, match="one nonempty unified bearer link"):
        client.create_single_game({"mode": "single_game", "unified": True})


def test_research_control_client_rejects_unified_response_with_player_links(
    monkeypatch,
) -> None:
    def fake_urlopen(_request, *, timeout):
        assert timeout == 10
        return _FakeResponse(b"""
            {
              "game_id": "single_game_incompatible",
              "mode": "single_game",
              "game_seed": 102,
              "layout_source": "payload",
              "seat_order": [0, 1],
              "join_links": {
                "roster_player_0": "http://127.0.0.1:1212/join/alice"
              },
              "unified_join_link": "http://127.0.0.1:1212/join/unified",
              "capabilities": ["unified_manual_v1"]
            }
            """)

    monkeypatch.setattr("hanabi_live.control_api.request.urlopen", fake_urlopen)
    client = ResearchControlClient(
        base_url="http://127.0.0.1:8081", admin_token="secret"
    )

    with pytest.raises(ControlApiError, match="no ordinary player join links"):
        client.create_single_game({"mode": "single_game", "unified": True})


def test_research_control_client_rejects_malformed_unified_capabilities(
    monkeypatch,
) -> None:
    def fake_urlopen(_request, *, timeout):
        assert timeout == 10
        return _FakeResponse(b"""
            {
              "game_id": "single_game_incompatible",
              "mode": "single_game",
              "game_seed": 102,
              "layout_source": "payload",
              "seat_order": [0, 1],
              "join_links": {},
              "unified_join_link": "http://127.0.0.1:1212/join/unified",
              "capabilities": {"unified_manual_v1": false}
            }
            """)

    monkeypatch.setattr("hanabi_live.control_api.request.urlopen", fake_urlopen)
    client = ResearchControlClient(
        base_url="http://127.0.0.1:8081", admin_token="secret"
    )

    with pytest.raises(ControlApiError, match="capabilities.*list of strings"):
        client.create_single_game({"mode": "single_game", "unified": True})


def test_research_control_client_rejects_non_http_unified_bearer_link(
    monkeypatch,
) -> None:
    def fake_urlopen(_request, *, timeout):
        assert timeout == 10
        return _FakeResponse(b"""
            {
              "game_id": "single_game_incompatible",
              "mode": "single_game",
              "game_seed": 102,
              "layout_source": "payload",
              "seat_order": [0, 1],
              "join_links": {},
              "unified_join_link": "javascript:openPlayerTabs()",
              "capabilities": ["unified_manual_v1"]
            }
            """)

    monkeypatch.setattr("hanabi_live.control_api.request.urlopen", fake_urlopen)
    client = ResearchControlClient(
        base_url="http://127.0.0.1:8081", admin_token="secret"
    )

    with pytest.raises(ControlApiError, match=r"HTTP\(S\) URL"):
        client.create_single_game({"mode": "single_game", "unified": True})


def test_research_control_client_mints_bot_join_session(monkeypatch) -> None:
    captured = {}

    def fake_urlopen(request, *, timeout):
        captured["url"] = request.full_url
        captured["method"] = request.get_method()
        captured["headers"] = dict(request.header_items())
        captured["body"] = request.data
        captured["timeout"] = timeout
        return _FakeResponse(b"""
            {
              "game_id": "single_game_102",
              "roster_player_id": "roster_player_1",
              "join_credential": "bot-token",
              "server_url": "http://127.0.0.1:1212",
              "our_player_index": 0
            }
            """)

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

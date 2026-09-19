from __future__ import annotations

from io import BytesIO
from urllib import error

import pytest

from hanabi_live.control_api import ControlApiError, ResearchControlClient


class _FakeResponse:
    def __init__(self, body: bytes) -> None:
        """Exercise init at the test boundary.

        Args:
            body: Scenario value for body.
        """
        # Keep the scenario state on this double for later observations.
        self._body = body

    def __enter__(self) -> "_FakeResponse":
        """Exercise enter at the test boundary.

        Returns:
            The value expected by this scenario's caller.
        """
        # Supply the deterministic response expected at this test boundary.
        return self

    def __exit__(self, *_args: object) -> None:
        """Exercise exit at the test boundary.

        Args:
            _args: Scenario value for args.
        """
        # Supply the deterministic response expected at this test boundary.
        return None

    def read(self) -> bytes:
        """Exercise read at the test boundary.

        Returns:
            The value expected by this scenario's caller.
        """
        # Supply the deterministic response expected at this test boundary.
        return self._body


def test_research_control_client_posts_authorized_single_game_payload(
    monkeypatch,
) -> None:
    """Verify research control client posts authorized single game payload using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the research control client posts authorized single game payload scenario and
    # check its observable outcome.
    captured = {}

    def fake_urlopen(request, *, timeout):
        """Exercise fake urlopen at the test boundary.

        Args:
            request: Scenario value for request.
            timeout: Scenario value for timeout.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the fake urlopen behavior used by this scenario.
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
    """Verify research control client returns the unified browser join link using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the research control client returns the unified browser join link scenario
    # and check its observable outcome.
    def fake_urlopen(_request, *, timeout):
        """Exercise fake urlopen at the test boundary.

        Args:
            _request: Scenario value for request.
            timeout: Scenario value for timeout.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the fake urlopen behavior used by this scenario.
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
    """Verify research control client rejects unified response without capability using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the research control client rejects unified response without capability
    # scenario and check its observable outcome.
    def fake_urlopen(_request, *, timeout):
        """Exercise fake urlopen at the test boundary.

        Args:
            _request: Scenario value for request.
            timeout: Scenario value for timeout.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the fake urlopen behavior used by this scenario.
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
    """Verify research control client rejects unified response without bearer link using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the research control client rejects unified response without bearer link
    # scenario and check its observable outcome.
    def fake_urlopen(_request, *, timeout):
        """Exercise fake urlopen at the test boundary.

        Args:
            _request: Scenario value for request.
            timeout: Scenario value for timeout.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the fake urlopen behavior used by this scenario.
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
    """Verify research control client rejects unified response with player links using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the research control client rejects unified response with player links
    # scenario and check its observable outcome.
    def fake_urlopen(_request, *, timeout):
        """Exercise fake urlopen at the test boundary.

        Args:
            _request: Scenario value for request.
            timeout: Scenario value for timeout.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the fake urlopen behavior used by this scenario.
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
    """Verify research control client rejects malformed unified capabilities using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the research control client rejects malformed unified capabilities scenario
    # and check its observable outcome.
    def fake_urlopen(_request, *, timeout):
        """Exercise fake urlopen at the test boundary.

        Args:
            _request: Scenario value for request.
            timeout: Scenario value for timeout.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the fake urlopen behavior used by this scenario.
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
    """Verify research control client rejects non http unified bearer link using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the research control client rejects non http unified bearer link scenario and
    # check its observable outcome.
    def fake_urlopen(_request, *, timeout):
        """Exercise fake urlopen at the test boundary.

        Args:
            _request: Scenario value for request.
            timeout: Scenario value for timeout.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the fake urlopen behavior used by this scenario.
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
    """Verify research control client mints bot join session using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the research control client mints bot join session scenario and check its
    # observable outcome.
    captured = {}

    def fake_urlopen(request, *, timeout):
        """Exercise fake urlopen at the test boundary.

        Args:
            request: Scenario value for request.
            timeout: Scenario value for timeout.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the fake urlopen behavior used by this scenario.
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
    """Verify research control client posts single game restart using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the research control client posts single game restart scenario and check its
    # observable outcome.
    captured = {}

    def fake_urlopen(request, *, timeout):
        """Exercise fake urlopen at the test boundary.

        Args:
            request: Scenario value for request.
            timeout: Scenario value for timeout.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the fake urlopen behavior used by this scenario.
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
    """Verify research control client reports rejected payload using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the research control client reports rejected payload scenario and check its
    # observable outcome.
    def fake_urlopen(_request, *, timeout):
        """Exercise fake urlopen at the test boundary.

        Args:
            _request: Scenario value for request.
            timeout: Scenario value for timeout.
        """
        # Reproduce the boundary failure that the caller must handle.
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

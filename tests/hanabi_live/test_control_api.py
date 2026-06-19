from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from hanabi_live import control_api
from hanabi_live.control_api import create_control_app
from hanabi_live.layout import CARD_COUNTS_BY_RANK, NUM_COLORS


def _valid_deck() -> list[dict[str, int]]:
    deck = []
    for color in range(NUM_COLORS):
        for rank, count in enumerate(CARD_COUNTS_BY_RANK):
            deck.extend({"color": color, "rank": rank} for _ in range(count))
    return deck


def _single_game_payload() -> dict:
    return {
        "mode": "single_game",
        "game": {
            "seed": 100,
            "game_index": 2,
            "game_seed": 102,
            "identity_display": "anonymous",
            "chat_enabled": False,
        },
        "roster_players": [
            {
                "roster_index": 0,
                "roster_player_id": "roster_player_0",
                "type": "human",
                "location": "local",
            },
            {
                "roster_index": 1,
                "roster_player_id": "roster_player_1",
                "type": "bot",
                "model_path": "/models/random",
            },
        ],
        "seeded_initial_layout": {
            "deck_order": _valid_deck(),
            "seat_order": [1, 0],
            "roster_player_to_seat_id": {"0": "seat_1", "1": "seat_0"},
        },
    }


def test_control_api_creates_layout_injected_single_game(monkeypatch) -> None:
    monkeypatch.setattr(control_api.secrets, "token_urlsafe", lambda _n: "join-token")
    client = TestClient(create_control_app(admin_token="secret"))

    response = client.post(
        "/research/single-game",
        json=_single_game_payload(),
        headers={"Authorization": "Bearer secret"},
    )

    assert response.status_code == 201
    body = response.json()
    assert body["mode"] == "single_game"
    assert body["game_seed"] == 102
    assert body["layout_source"] == "payload"
    assert body["seat_order"] == [1, 0]
    assert body["join_links"] == {
        "roster_player_0": "http://127.0.0.1:8765/join/join-token"
    }


def test_control_api_opens_saved_replay_from_stored_layout() -> None:
    client = TestClient(create_control_app(admin_token="secret"))
    replay = {
        "game_id": "single_game_102",
        "seed": 100,
        "game_index": 2,
        "game_seed": 102,
        "seeded_initial_layout": _single_game_payload()["seeded_initial_layout"],
        "players_by_seat": [
            {
                "seat_id": "seat_0",
                "roster_player_id": "roster_player_1",
                "type": "bot",
            },
            {
                "seat_id": "seat_1",
                "roster_player_id": "roster_player_0",
                "type": "human",
            },
        ],
        "actions": [],
        "final_score": 0,
    }

    response = client.post(
        "/research/replay/open",
        json=replay,
        headers={"Authorization": "Bearer secret"},
    )

    assert response.status_code == 201
    body = response.json()
    assert body == {
        "game_id": "single_game_102",
        "replay_url": "http://127.0.0.1:8765/replay/single_game_102",
        "layout_source": "saved_replay",
        "seat_order": [1, 0],
    }


def test_control_api_serves_imported_saved_replay_for_inspection() -> None:
    client = TestClient(create_control_app(admin_token="secret"))
    replay = {
        "game_id": "single_game_102",
        "seed": 100,
        "game_index": 2,
        "game_seed": 102,
        "seeded_initial_layout": _single_game_payload()["seeded_initial_layout"],
        "players_by_seat": [
            {
                "seat_id": "seat_0",
                "roster_player_id": "roster_player_1",
                "type": "bot",
            },
            {
                "seat_id": "seat_1",
                "roster_player_id": "roster_player_0",
                "type": "human",
            },
        ],
        "actions": [
            {
                "turn_index": 0,
                "roster_player_id": "roster_player_1",
                "seat_id": "seat_0",
                "action": "discard_slot_0",
                "legal_actions": ["discard_slot_0"],
            }
        ],
        "final_score": 3,
        "terminal_reason": "completed",
    }

    opened = client.post(
        "/research/replay/open",
        json=replay,
        headers={"Authorization": "Bearer secret"},
    )
    response = client.get("/replay/single_game_102")

    assert opened.status_code == 201
    assert response.status_code == 200
    assert "single_game_102" in response.text
    assert "Final score" in response.text
    assert "3" in response.text
    assert "discard_slot_0" in response.text


def test_control_api_rejects_incomplete_saved_replay() -> None:
    client = TestClient(create_control_app(admin_token="secret"))
    replay = {
        "game_id": "single_game_102",
        "seed": 100,
        "game_index": 2,
        "game_seed": 102,
        "seeded_initial_layout": _single_game_payload()["seeded_initial_layout"],
        "players_by_seat": [
            {"seat_id": "seat_0", "roster_player_id": "roster_player_1"},
            {"seat_id": "seat_1", "roster_player_id": "roster_player_0"},
        ],
        "final_score": 0,
    }

    response = client.post(
        "/research/replay/open",
        json=replay,
        headers={"Authorization": "Bearer secret"},
    )

    assert response.status_code == 422
    assert "Saved Replay must include an actions list" in response.json()["detail"]


def test_control_api_requires_admin_token_and_rejects_invalid_layouts() -> None:
    client = TestClient(create_control_app(admin_token="secret"))
    payload = _single_game_payload()

    unauthorized = client.post("/research/single-game", json=payload)
    assert unauthorized.status_code == 401

    payload["seeded_initial_layout"]["deck_order"] = payload["seeded_initial_layout"][
        "deck_order"
    ][:-1]
    invalid = client.post(
        "/research/single-game",
        json=payload,
        headers={"Authorization": "Bearer secret"},
    )
    assert invalid.status_code == 422
    assert "Deck Order must contain 50 cards" in invalid.json()["detail"]


@pytest.mark.parametrize(
    ("mutate_payload", "message"),
    [
        (
            lambda payload: payload["seeded_initial_layout"]["deck_order"].__setitem__(
                0, {"color": 9, "rank": 0}
            ),
            "outside JAXMARL card ranges",
        ),
        (
            lambda payload: payload["seeded_initial_layout"]["deck_order"].__setitem__(
                0, {"color": 0, "rank": 4}
            ),
            "Deck Order has",
        ),
        (
            lambda payload: payload["seeded_initial_layout"].__setitem__(
                "seat_order", [0, 0]
            ),
            "Seat Order must be a permutation",
        ),
        (
            lambda payload: payload["seeded_initial_layout"].__setitem__(
                "roster_player_to_seat_id", {"0": "seat_0", "1": "seat_1"}
            ),
            "assignment must be derived from Seat Order",
        ),
    ],
)
def test_control_api_rejects_invalid_layout_details(mutate_payload, message) -> None:
    client = TestClient(create_control_app(admin_token="secret"))
    payload = _single_game_payload()
    mutate_payload(payload)

    response = client.post(
        "/research/single-game",
        json=payload,
        headers={"Authorization": "Bearer secret"},
    )

    assert response.status_code == 422
    assert message in response.json()["detail"]


def test_control_api_rejects_malformed_card_identity() -> None:
    client = TestClient(
        create_control_app(admin_token="secret"), raise_server_exceptions=False
    )
    payload = _single_game_payload()
    payload["seeded_initial_layout"]["deck_order"][0] = {"color": 0}

    response = client.post(
        "/research/single-game",
        json=payload,
        headers={"Authorization": "Bearer secret"},
    )

    assert response.status_code == 422
    assert "Deck Order card must include color and rank" in response.json()["detail"]


def test_control_api_command_defaults_to_localhost(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_run(app, *, host: str, port: int) -> None:
        captured["host"] = host
        captured["port"] = port

    monkeypatch.setenv("HANABI_LIVE_ADMIN_TOKEN", "secret")
    monkeypatch.setattr(sys, "argv", ["hanabi-live-control-api"])
    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=fake_run))

    control_api.main()

    assert captured == {"host": "127.0.0.1", "port": 8765}

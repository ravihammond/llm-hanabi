from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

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


def test_control_api_creates_layout_injected_single_game() -> None:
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
        "roster_player_0": "http://127.0.0.1:8765/join/roster_player_0"
    }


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

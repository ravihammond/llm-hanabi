from __future__ import annotations

import json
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
                "display_name": "Ada",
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


def _pregame_table_payload() -> dict:
    payload = _single_game_payload()
    payload["mode"] = "pregame_table"
    payload["game"] = {
        "seed": 700,
        "game_index": 0,
        "game_seed": 700,
        "identity_display": "anonymous",
        "chat_enabled": False,
    }
    return payload


def _chat_enabled_payload() -> dict:
    payload = _single_game_payload()
    payload["game"] = {
        **payload["game"],
        "chat_enabled": True,
    }
    return payload


def _show_display_names_payload() -> dict:
    payload = _single_game_payload()
    payload["game"] = {
        **payload["game"],
        "identity_display": "show_display_names",
    }
    return payload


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


def test_control_api_runs_private_pregame_table_ready_flow(monkeypatch) -> None:
    monkeypatch.setattr(control_api.secrets, "token_urlsafe", lambda _n: "join-token")
    client = TestClient(create_control_app(admin_token="secret"))

    create_response = client.post(
        "/research/pregame-table",
        json=_pregame_table_payload(),
        headers={"Authorization": "Bearer secret"},
    )
    body = create_response.json()
    join_token = body["join_links"]["roster_player_0"].rsplit("/", 1)[1]

    ready_screen = client.get(f"/join/{join_token}")
    pre_ready_status = client.get(
        f"/research/sessions/{body['table_id']}/status",
        headers={"Authorization": "Bearer secret"},
    )
    ready_response = client.post(f"/join/{join_token}/ready")
    completed_response = client.post(
        f"/research/sessions/{body['table_id']}/complete-game",
        json={
            "score": 0,
            "replay_path": "/tmp/pregame_table_700_game_0.json",
        },
        headers={"Authorization": "Bearer secret"},
    )
    inspection_view = client.get(f"/join/{join_token}")
    premature_ready_response = client.post(f"/join/{join_token}/ready")
    returned_response = client.post(f"/join/{join_token}/return-to-ready")

    assert create_response.status_code == 201
    assert body == {
        "table_id": "pregame_table_700",
        "mode": "pregame_table",
        "seed": 700,
        "current_game_index": 0,
        "join_links": {"roster_player_0": "http://127.0.0.1:8765/join/join-token"},
        "ready_status": {"roster_player_0": False, "roster_player_1": True},
        "uses_public_lobby": False,
    }
    assert ready_screen.json()["view"] == "pregame_ready"
    assert ready_screen.json()["current_game_index"] == 0
    assert ready_screen.json()["ready"] is False
    assert ready_screen.json()["uses_public_lobby"] is False
    assert pre_ready_status.json()["active_game_started"] is False
    assert ready_response.json()["active_game_started"] is True
    assert ready_response.json()["ready_status"] == {
        "roster_player_0": True,
        "roster_player_1": True,
    }
    assert completed_response.json()["current_game_index"] == 1
    assert completed_response.json()["completed_games"] == [
        {
            "game_index": 0,
            "game_seed": 700,
            "score": 0,
            "replay_path": "/tmp/pregame_table_700_game_0.json",
        }
    ]
    assert inspection_view.json()["view"] == "completed_game_inspection"
    assert inspection_view.json()["current_game_index"] == 1
    assert premature_ready_response.status_code == 409
    assert "Pregame Ready Screen" in premature_ready_response.json()["detail"]
    assert returned_response.json()["view"] == "pregame_ready"
    assert returned_response.json()["ready"] is False


def test_pregame_table_join_link_restores_new_game_seat_assignment(
    monkeypatch,
) -> None:
    monkeypatch.setattr(control_api.secrets, "token_urlsafe", lambda _n: "join-token")
    client = TestClient(create_control_app(admin_token="secret"))
    create_response = client.post(
        "/research/pregame-table",
        json=_pregame_table_payload(),
        headers={"Authorization": "Bearer secret"},
    )
    body = create_response.json()
    join_token = body["join_links"]["roster_player_0"].rsplit("/", 1)[1]

    initial_view = client.get(f"/join/{join_token}")
    client.post(f"/join/{join_token}/ready")
    complete_response = client.post(
        f"/research/sessions/{body['table_id']}/complete-game",
        json={
            "score": 0,
            "replay_path": "/tmp/pregame_table_700_game_0.json",
        },
        headers={"Authorization": "Bearer secret"},
    )
    next_layout_response = client.post(
        f"/research/sessions/{body['table_id']}/current-game-layout",
        json={
            "game_index": 1,
            "game_seed": 701,
            "seeded_initial_layout": {
                **_pregame_table_payload()["seeded_initial_layout"],
                "seat_order": [0, 1],
                "roster_player_to_seat_id": {"0": "seat_0", "1": "seat_1"},
            },
        },
        headers={"Authorization": "Bearer secret"},
    )
    ready_view = client.post(f"/join/{join_token}/return-to-ready")
    ready_response = client.post(f"/join/{join_token}/ready")
    restored_view = client.get(f"/join/{join_token}")

    assert initial_view.json()["current_seat_id"] == "seat_1"
    assert complete_response.json()["current_game_index"] == 1
    assert next_layout_response.status_code == 200
    assert ready_view.json()["current_seat_id"] == "seat_0"
    assert ready_response.json()["active_game_started"] is True
    assert restored_view.json()["current_game_index"] == 1
    assert restored_view.json()["current_seat_id"] == "seat_0"
    assert restored_view.json()["seat_order"] == [0, 1]
    assert restored_view.json()["roster_player_to_seat_id"] == {
        "0": "seat_0",
        "1": "seat_1",
    }


def test_control_api_rejects_invalid_pregame_table_layout_update(
    monkeypatch,
) -> None:
    monkeypatch.setattr(control_api.secrets, "token_urlsafe", lambda _n: "join-token")
    client = TestClient(
        create_control_app(admin_token="secret"), raise_server_exceptions=False
    )
    create_response = client.post(
        "/research/pregame-table",
        json=_pregame_table_payload(),
        headers={"Authorization": "Bearer secret"},
    )
    body = create_response.json()
    join_token = body["join_links"]["roster_player_0"].rsplit("/", 1)[1]
    client.post(f"/join/{join_token}/ready")
    client.post(
        f"/research/sessions/{body['table_id']}/complete-game",
        json={
            "score": 0,
            "replay_path": "/tmp/pregame_table_700_game_0.json",
        },
        headers={"Authorization": "Bearer secret"},
    )

    response = client.post(
        f"/research/sessions/{body['table_id']}/current-game-layout",
        json={
            "game_index": 1,
            "game_seed": 701,
            "seeded_initial_layout": {
                "deck_order": [{"color": 0}],
                "seat_order": [0, 1],
                "roster_player_to_seat_id": {"0": "seat_0", "1": "seat_1"},
            },
        },
        headers={"Authorization": "Bearer secret"},
    )

    assert response.status_code == 422
    assert "Deck Order card must include color and rank" in response.json()["detail"]


def test_control_api_rejects_pregame_completion_before_ready_gate(monkeypatch) -> None:
    monkeypatch.setattr(control_api.secrets, "token_urlsafe", lambda _n: "join-token")
    client = TestClient(create_control_app(admin_token="secret"))

    create_response = client.post(
        "/research/pregame-table",
        json=_pregame_table_payload(),
        headers={"Authorization": "Bearer secret"},
    )
    table_id = create_response.json()["table_id"]

    completion_response = client.post(
        f"/research/sessions/{table_id}/complete-game",
        json={
            "score": 0,
            "replay_path": "/tmp/pregame_table_700_game_0.json",
        },
        headers={"Authorization": "Bearer secret"},
    )
    status_response = client.get(
        f"/research/sessions/{table_id}/status",
        headers={"Authorization": "Bearer secret"},
    )

    assert completion_response.status_code == 409
    assert "has not started" in completion_response.json()["detail"]
    assert status_response.json()["current_game_index"] == 0
    assert status_response.json()["completed_games"] == []


def test_join_link_reopens_same_roster_player_game_view(monkeypatch) -> None:
    monkeypatch.setattr(control_api.secrets, "token_urlsafe", lambda _n: "join-token")
    client = TestClient(create_control_app(admin_token="secret"))
    create_response = client.post(
        "/research/single-game",
        json=_single_game_payload(),
        headers={"Authorization": "Bearer secret"},
    )
    join_token = create_response.json()["join_links"]["roster_player_0"].rsplit("/", 1)[
        1
    ]

    first_open = client.get(f"/join/{join_token}")
    second_open = client.get(f"/join/{join_token}")

    assert first_open.status_code == 200
    assert second_open.status_code == 200
    expected_view = {
        "game_id": "single_game_102",
        "mode": "single_game",
        "view": "game",
        "roster_player_id": "roster_player_0",
        "roster_index": 0,
        "current_seat_id": "seat_1",
        "seat_order": [1, 0],
        "roster_player_to_seat_id": {"0": "seat_1", "1": "seat_0"},
        "uses_public_lobby": False,
        "connected": True,
        "waiting_for_reconnect": None,
        "chat_enabled": False,
        "chat_visible": False,
        "identity_display": "anonymous",
        "players_by_seat": [
            {"seat_id": "seat_0", "label": "Player 1"},
            {"seat_id": "seat_1", "label": "Player 2"},
        ],
    }
    assert first_open.json() == expected_view
    assert second_open.json() == expected_view


def test_reused_game_id_invalidates_prior_session_join_link(monkeypatch) -> None:
    tokens = iter(["first-token", "second-token"])
    monkeypatch.setattr(control_api.secrets, "token_urlsafe", lambda _n: next(tokens))
    client = TestClient(create_control_app(admin_token="secret"))

    first_create = client.post(
        "/research/single-game",
        json=_single_game_payload(),
        headers={"Authorization": "Bearer secret"},
    )
    second_create = client.post(
        "/research/single-game",
        json=_single_game_payload(),
        headers={"Authorization": "Bearer secret"},
    )
    first_join_token = first_create.json()["join_links"]["roster_player_0"].rsplit(
        "/", 1
    )[1]
    second_join_token = second_create.json()["join_links"]["roster_player_0"].rsplit(
        "/", 1
    )[1]

    stale_restore = client.get(f"/join/{first_join_token}")
    current_restore = client.get(f"/join/{second_join_token}")

    assert stale_restore.status_code == 404
    assert stale_restore.json()["detail"] == "Join link is not valid."
    assert current_restore.status_code == 200
    assert current_restore.json()["game_id"] == "single_game_102"


def test_disconnect_on_human_turn_pauses_until_reconnect(monkeypatch) -> None:
    monkeypatch.setattr(control_api.secrets, "token_urlsafe", lambda _n: "join-token")
    client = TestClient(create_control_app(admin_token="secret"))
    create_response = client.post(
        "/research/single-game",
        json=_single_game_payload(),
        headers={"Authorization": "Bearer secret"},
    )
    game_id = create_response.json()["game_id"]
    join_token = create_response.json()["join_links"]["roster_player_0"].rsplit("/", 1)[
        1
    ]
    client.get(f"/join/{join_token}")

    turn_response = client.post(
        f"/research/sessions/{game_id}/turn",
        json={"roster_player_id": "roster_player_0"},
        headers={"Authorization": "Bearer secret"},
    )
    disconnect_response = client.post(f"/join/{join_token}/disconnect")
    paused_status = client.get(
        f"/research/sessions/{game_id}/status",
        headers={"Authorization": "Bearer secret"},
    )
    reconnect_response = client.get(f"/join/{join_token}")
    action_response = client.post(
        f"/join/{join_token}/actions",
        json={"action": "human_completed_turn"},
    )
    resumed_status = client.get(
        f"/research/sessions/{game_id}/status",
        headers={"Authorization": "Bearer secret"},
    )

    assert turn_response.status_code == 200
    assert disconnect_response.status_code == 200
    assert paused_status.json() == {
        "game_id": "single_game_102",
        "paused": True,
        "waiting_for_reconnect": "roster_player_0",
        "current_turn_roster_player_id": "roster_player_0",
        "auto_action_taken": False,
        "timeout_action_taken": False,
        "last_action": None,
    }
    assert reconnect_response.json()["waiting_for_reconnect"] is None
    assert action_response.status_code == 202
    assert resumed_status.json() == {
        "game_id": "single_game_102",
        "paused": False,
        "waiting_for_reconnect": None,
        "current_turn_roster_player_id": None,
        "auto_action_taken": False,
        "timeout_action_taken": False,
        "last_action": {
            "roster_player_id": "roster_player_0",
            "action": "human_completed_turn",
        },
    }


def test_join_link_restores_completed_game_inspection_view(monkeypatch) -> None:
    monkeypatch.setattr(control_api.secrets, "token_urlsafe", lambda _n: "join-token")
    client = TestClient(create_control_app(admin_token="secret"))
    create_response = client.post(
        "/research/single-game",
        json=_single_game_payload(),
        headers={"Authorization": "Bearer secret"},
    )
    game_id = create_response.json()["game_id"]
    join_token = create_response.json()["join_links"]["roster_player_0"].rsplit("/", 1)[
        1
    ]

    view_response = client.post(
        f"/research/sessions/{game_id}/view",
        json={"view": "completed_game_inspection"},
        headers={"Authorization": "Bearer secret"},
    )
    restored_response = client.get(f"/join/{join_token}")

    assert view_response.status_code == 200
    assert restored_response.status_code == 200
    assert restored_response.json()["view"] == "completed_game_inspection"
    assert restored_response.json()["current_seat_id"] == "seat_1"
    assert restored_response.json()["uses_public_lobby"] is False


def test_disabled_chat_is_hidden_and_rejected_in_all_session_views(monkeypatch) -> None:
    tokens = iter(["single-token", "pregame-token"])
    monkeypatch.setattr(control_api.secrets, "token_urlsafe", lambda _n: next(tokens))
    client = TestClient(create_control_app(admin_token="secret"))
    single_create = client.post(
        "/research/single-game",
        json=_single_game_payload(),
        headers={"Authorization": "Bearer secret"},
    )
    single_game_id = single_create.json()["game_id"]
    single_join_token = single_create.json()["join_links"]["roster_player_0"].rsplit(
        "/", 1
    )[1]
    pregame_create = client.post(
        "/research/pregame-table",
        json=_pregame_table_payload(),
        headers={"Authorization": "Bearer secret"},
    )
    pregame_join_token = pregame_create.json()["join_links"]["roster_player_0"].rsplit(
        "/", 1
    )[1]

    live_view = client.get(f"/join/{single_join_token}")
    live_chat = client.post(
        f"/join/{single_join_token}/chat", json={"message": "table talk"}
    )
    client.post(
        f"/research/sessions/{single_game_id}/view",
        json={"view": "completed_game_inspection"},
        headers={"Authorization": "Bearer secret"},
    )
    completed_view = client.get(f"/join/{single_join_token}")
    completed_chat = client.post(
        f"/join/{single_join_token}/chat", json={"message": "review talk"}
    )
    ready_view = client.get(f"/join/{pregame_join_token}")
    ready_chat = client.post(
        f"/join/{pregame_join_token}/chat", json={"message": "ready talk"}
    )

    assert live_view.json()["chat_enabled"] is False
    assert live_view.json()["chat_visible"] is False
    assert live_chat.status_code == 403
    assert completed_view.json()["chat_enabled"] is False
    assert completed_view.json()["chat_visible"] is False
    assert completed_chat.status_code == 403
    assert ready_view.json()["chat_enabled"] is False
    assert ready_view.json()["chat_visible"] is False
    assert ready_chat.status_code == 403


def test_enabled_chat_is_visible_and_accepts_session_messages(monkeypatch) -> None:
    monkeypatch.setattr(control_api.secrets, "token_urlsafe", lambda _n: "join-token")
    client = TestClient(create_control_app(admin_token="secret"))
    create_response = client.post(
        "/research/single-game",
        json=_chat_enabled_payload(),
        headers={"Authorization": "Bearer secret"},
    )
    join_token = create_response.json()["join_links"]["roster_player_0"].rsplit("/", 1)[
        1
    ]

    view_response = client.get(f"/join/{join_token}")
    chat_response = client.post(
        f"/join/{join_token}/chat", json={"message": "intentional chat"}
    )

    assert view_response.json()["chat_enabled"] is True
    assert view_response.json()["chat_visible"] is True
    assert chat_response.status_code == 202
    assert chat_response.json() == {"accepted": True}


def test_control_api_rejects_invalid_chat_and_identity_settings() -> None:
    client = TestClient(create_control_app(admin_token="secret"))
    invalid_chat_payload = _single_game_payload()
    invalid_chat_payload["game"] = {
        **invalid_chat_payload["game"],
        "chat_enabled": "false",
    }
    invalid_pregame_chat_payload = _pregame_table_payload()
    invalid_pregame_chat_payload["game"] = {
        **invalid_pregame_chat_payload["game"],
        "chat_enabled": "false",
    }
    invalid_identity_payload = _single_game_payload()
    invalid_identity_payload["game"] = {
        **invalid_identity_payload["game"],
        "identity_display": "debug",
    }
    invalid_pregame_identity_payload = _pregame_table_payload()
    invalid_pregame_identity_payload["game"] = {
        **invalid_pregame_identity_payload["game"],
        "identity_display": "debug",
    }

    invalid_chat_response = client.post(
        "/research/single-game",
        json=invalid_chat_payload,
        headers={"Authorization": "Bearer secret"},
    )
    invalid_identity_response = client.post(
        "/research/single-game",
        json=invalid_identity_payload,
        headers={"Authorization": "Bearer secret"},
    )
    invalid_pregame_chat_response = client.post(
        "/research/pregame-table",
        json=invalid_pregame_chat_payload,
        headers={"Authorization": "Bearer secret"},
    )
    invalid_pregame_identity_response = client.post(
        "/research/pregame-table",
        json=invalid_pregame_identity_payload,
        headers={"Authorization": "Bearer secret"},
    )

    assert invalid_chat_response.status_code == 422
    assert (
        invalid_chat_response.json()["detail"] == "game.chat_enabled must be a boolean."
    )
    assert invalid_pregame_chat_response.status_code == 422
    assert (
        invalid_pregame_chat_response.json()["detail"]
        == "game.chat_enabled must be a boolean."
    )
    assert invalid_identity_response.status_code == 422
    assert (
        invalid_identity_response.json()["detail"]
        == "game.identity_display must be anonymous or show_display_names."
    )
    assert invalid_pregame_identity_response.status_code == 422
    assert (
        invalid_pregame_identity_response.json()["detail"]
        == "game.identity_display must be anonymous or show_display_names."
    )


def test_anonymous_identity_display_uses_seat_labels_without_controller_details(
    monkeypatch,
) -> None:
    tokens = iter(["single-token", "pregame-token"])
    monkeypatch.setattr(control_api.secrets, "token_urlsafe", lambda _n: next(tokens))
    client = TestClient(create_control_app(admin_token="secret"))
    single_create = client.post(
        "/research/single-game",
        json=_single_game_payload(),
        headers={"Authorization": "Bearer secret"},
    )
    single_game_id = single_create.json()["game_id"]
    single_join_token = single_create.json()["join_links"]["roster_player_0"].rsplit(
        "/", 1
    )[1]
    pregame_create = client.post(
        "/research/pregame-table",
        json=_pregame_table_payload(),
        headers={"Authorization": "Bearer secret"},
    )
    pregame_join_token = pregame_create.json()["join_links"]["roster_player_0"].rsplit(
        "/", 1
    )[1]

    live_view = client.get(f"/join/{single_join_token}")
    client.post(
        f"/research/sessions/{single_game_id}/view",
        json={"view": "completed_game_inspection"},
        headers={"Authorization": "Bearer secret"},
    )
    completed_view = client.get(f"/join/{single_join_token}")
    ready_view = client.get(f"/join/{pregame_join_token}")

    expected_players = [
        {"seat_id": "seat_0", "label": "Player 1"},
        {"seat_id": "seat_1", "label": "Player 2"},
    ]
    for response in [live_view, completed_view, ready_view]:
        view = response.json()
        assert view["identity_display"] == "anonymous"
        assert view["players_by_seat"] == expected_players
        serialized = json.dumps(view)
        assert "human" not in serialized
        assert "bot" not in serialized
        assert "/models/random" not in serialized
        assert "Ada" not in serialized


def test_show_display_names_identity_display_exposes_debug_identities(
    monkeypatch,
) -> None:
    tokens = iter(["single-token", "pregame-token"])
    monkeypatch.setattr(control_api.secrets, "token_urlsafe", lambda _n: next(tokens))
    client = TestClient(create_control_app(admin_token="secret"))
    create_response = client.post(
        "/research/single-game",
        json=_show_display_names_payload(),
        headers={"Authorization": "Bearer secret"},
    )
    game_id = create_response.json()["game_id"]
    join_token = create_response.json()["join_links"]["roster_player_0"].rsplit("/", 1)[
        1
    ]
    pregame_payload = _show_display_names_payload()
    pregame_payload["mode"] = "pregame_table"
    pregame_payload["game"] = {
        **pregame_payload["game"],
        "seed": 700,
        "game_index": 0,
        "game_seed": 700,
    }
    pregame_response = client.post(
        "/research/pregame-table",
        json=pregame_payload,
        headers={"Authorization": "Bearer secret"},
    )
    pregame_join_token = pregame_response.json()["join_links"][
        "roster_player_0"
    ].rsplit("/", 1)[1]

    live_view = client.get(f"/join/{join_token}")
    client.post(
        f"/research/sessions/{game_id}/view",
        json={"view": "completed_game_inspection"},
        headers={"Authorization": "Bearer secret"},
    )
    completed_view = client.get(f"/join/{join_token}")
    ready_view = client.get(f"/join/{pregame_join_token}")

    expected_players = [
        {
            "seat_id": "seat_0",
            "label": "/models/random",
            "roster_player_id": "roster_player_1",
            "type": "bot",
        },
        {
            "seat_id": "seat_1",
            "label": "Ada",
            "roster_player_id": "roster_player_0",
            "type": "human",
        },
    ]
    for response in [live_view, completed_view, ready_view]:
        assert response.json()["identity_display"] == "show_display_names"
        assert response.json()["players_by_seat"] == expected_players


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


def test_control_api_exposes_websocket_health_check() -> None:
    client = TestClient(create_control_app(admin_token="secret"))

    with client.websocket_connect("/ws/health") as websocket:
        assert websocket.receive_text() == "ok"

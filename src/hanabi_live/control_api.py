from __future__ import annotations

import argparse
import html
import json
import os
import secrets
from dataclasses import dataclass
from typing import Any
from urllib import error, request

from fastapi import FastAPI, Header, HTTPException, WebSocket, status
from fastapi.responses import HTMLResponse, JSONResponse

from hanabi_live.config import IDENTITY_DISPLAY_MODES
from hanabi_live.layout import SeededInitialLayout, validate_seeded_initial_layout
from hanabi_live.replay import validate_saved_replay


class ControlApiError(RuntimeError):
    """Raised when the research control API rejects a request."""


@dataclass(frozen=True)
class CreatedSingleGame:
    """A created layout-injected Single Game session."""

    game_id: str
    mode: str
    game_seed: int
    layout_source: str
    seat_order: list[int]
    join_links: dict[str, str]


@dataclass(frozen=True)
class CreatedPregameTable:
    """A created private Pregame Table session."""

    table_id: str
    mode: str
    seed: int
    current_game_index: int
    join_links: dict[str, str]
    ready_status: dict[str, bool]
    uses_public_lobby: bool


@dataclass(frozen=True)
class OpenedReplay:
    """A local Saved Replay inspection session."""

    game_id: str
    replay_url: str
    layout_source: str
    seat_order: list[int]


class ResearchControlClient:
    """HTTP client for the localhost research control API."""

    def __init__(self, *, base_url: str, admin_token: str) -> None:
        self._base_url = base_url.rstrip("/")
        self._admin_token = admin_token

    def create_single_game(self, payload: dict[str, Any]) -> CreatedSingleGame:
        """Create a layout-injected Single Game through the control API."""

        body = json.dumps(payload).encode("utf-8")
        http_request = request.Request(
            f"{self._base_url}/research/single-game",
            data=body,
            headers={
                "Authorization": f"Bearer {self._admin_token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with request.urlopen(http_request, timeout=10) as response:
                response_body = json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8")
            raise ControlApiError(
                f"Control API rejected single_game creation: {detail}"
            ) from exc
        except error.URLError as exc:
            raise ControlApiError(f"Control API is unavailable: {exc.reason}") from exc
        return CreatedSingleGame(**response_body)

    def create_pregame_table(self, payload: dict[str, Any]) -> CreatedPregameTable:
        """Create a private Pregame Table through the control API."""

        body = json.dumps(payload).encode("utf-8")
        http_request = request.Request(
            f"{self._base_url}/research/pregame-table",
            data=body,
            headers={
                "Authorization": f"Bearer {self._admin_token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with request.urlopen(http_request, timeout=10) as response:
                response_body = json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8")
            raise ControlApiError(
                f"Control API rejected pregame_table creation: {detail}"
            ) from exc
        except error.URLError as exc:
            raise ControlApiError(f"Control API is unavailable: {exc.reason}") from exc
        return CreatedPregameTable(**response_body)

    def open_replay(self, replay: dict[str, Any]) -> OpenedReplay:
        """Import a Saved Replay for local inspection."""

        body = json.dumps(replay).encode("utf-8")
        http_request = request.Request(
            f"{self._base_url}/research/replay/open",
            data=body,
            headers={
                "Authorization": f"Bearer {self._admin_token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with request.urlopen(http_request, timeout=10) as response:
                response_body = json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8")
            raise ControlApiError(f"Control API rejected replay open: {detail}") from exc
        except error.URLError as exc:
            raise ControlApiError(f"Control API is unavailable: {exc.reason}") from exc
        return OpenedReplay(**response_body)

    def update_pregame_table_layout(
        self, table_id: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        """Publish the current Pregame Table game's resolved layout."""

        body = json.dumps(payload).encode("utf-8")
        http_request = request.Request(
            f"{self._base_url}/research/sessions/{table_id}/current-game-layout",
            data=body,
            headers={
                "Authorization": f"Bearer {self._admin_token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with request.urlopen(http_request, timeout=10) as response:
                return json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8")
            raise ControlApiError(
                f"Control API rejected pregame_table layout update: {detail}"
            ) from exc
        except error.URLError as exc:
            raise ControlApiError(f"Control API is unavailable: {exc.reason}") from exc


def create_control_app(
    *, admin_token: str, public_base_url: str = "http://127.0.0.1:8765"
) -> FastAPI:
    """Create the localhost-only research control API app."""

    app = FastAPI()
    sessions: dict[str, dict[str, Any]] = {}
    replays: dict[str, dict[str, Any]] = {}
    join_tokens: dict[str, tuple[str, str]] = {}

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.websocket("/ws/health")
    async def websocket_health(websocket: WebSocket) -> None:
        await websocket.accept()
        await websocket.send_text("ok")
        await websocket.close()

    @app.post("/research/single-game", status_code=status.HTTP_201_CREATED)
    def create_single_game(
        payload: dict[str, Any], authorization: str | None = Header(default=None)
    ) -> JSONResponse:
        _require_admin_token(authorization, admin_token)
        try:
            created = _create_single_game(payload, public_base_url=public_base_url)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        _invalidate_session_join_tokens(created.game_id, join_tokens=join_tokens)
        sessions[created.game_id] = _session_from_created_game(created, payload)
        for roster_player_id, join_link in created.join_links.items():
            join_token = join_link.rsplit("/", 1)[1]
            join_tokens[join_token] = (created.game_id, roster_player_id)
        return JSONResponse(
            status_code=status.HTTP_201_CREATED,
            content=created.__dict__,
        )

    @app.post("/research/pregame-table", status_code=status.HTTP_201_CREATED)
    def create_pregame_table(
        payload: dict[str, Any], authorization: str | None = Header(default=None)
    ) -> JSONResponse:
        _require_admin_token(authorization, admin_token)
        try:
            created = _create_pregame_table(payload, public_base_url=public_base_url)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        _invalidate_session_join_tokens(created.table_id, join_tokens=join_tokens)
        sessions[created.table_id] = _session_from_created_pregame_table(
            created, payload
        )
        for roster_player_id, join_link in created.join_links.items():
            join_token = join_link.rsplit("/", 1)[1]
            join_tokens[join_token] = (created.table_id, roster_player_id)
        return JSONResponse(
            status_code=status.HTTP_201_CREATED,
            content=created.__dict__,
        )

    @app.post("/research/replay/open", status_code=status.HTTP_201_CREATED)
    def open_replay(
        replay: dict[str, Any], authorization: str | None = Header(default=None)
    ) -> JSONResponse:
        _require_admin_token(authorization, admin_token)
        try:
            opened = _open_replay(replay, public_base_url=public_base_url)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        replays[opened.game_id] = replay
        return JSONResponse(
            status_code=status.HTTP_201_CREATED,
            content=opened.__dict__,
        )

    @app.get("/replay/{game_id}", response_class=HTMLResponse)
    def inspect_replay(game_id: str) -> HTMLResponse:
        replay = replays.get(game_id)
        if replay is None:
            raise HTTPException(status_code=404, detail="Replay not found.")
        return HTMLResponse(_replay_inspection_html(game_id, replay))

    @app.get("/join/{join_token}")
    def restore_join_link(join_token: str) -> dict[str, Any]:
        session, roster_player_id = _session_for_join_token(
            join_token, sessions=sessions, join_tokens=join_tokens
        )
        session["connected_humans"][roster_player_id] = True
        if session["waiting_for_reconnect"] == roster_player_id:
            session["waiting_for_reconnect"] = None
        return _human_game_view(session, roster_player_id)

    @app.post("/join/{join_token}/disconnect")
    def disconnect_join_link(join_token: str) -> dict[str, Any]:
        session, roster_player_id = _session_for_join_token(
            join_token, sessions=sessions, join_tokens=join_tokens
        )
        session["connected_humans"][roster_player_id] = False
        if session["current_turn_roster_player_id"] == roster_player_id:
            session["waiting_for_reconnect"] = roster_player_id
        return _session_status(session)

    @app.post("/join/{join_token}/actions", status_code=status.HTTP_202_ACCEPTED)
    def submit_human_action(join_token: str, payload: dict[str, Any]) -> dict[str, Any]:
        session, roster_player_id = _session_for_join_token(
            join_token, sessions=sessions, join_tokens=join_tokens
        )
        if session["waiting_for_reconnect"] is not None:
            raise HTTPException(
                status_code=409, detail="Session is paused for reconnect."
            )
        if session["current_turn_roster_player_id"] != roster_player_id:
            raise HTTPException(status_code=409, detail="It is not this player's turn.")
        action = payload.get("action")
        if not isinstance(action, str) or not action:
            raise HTTPException(status_code=422, detail="action is required.")
        session["last_action"] = {
            "roster_player_id": roster_player_id,
            "action": action,
        }
        session["current_turn_roster_player_id"] = None
        return _session_status(session)

    @app.post("/join/{join_token}/chat", status_code=status.HTTP_202_ACCEPTED)
    def submit_chat_message(join_token: str, payload: dict[str, Any]) -> dict[str, Any]:
        session, roster_player_id = _session_for_join_token(
            join_token, sessions=sessions, join_tokens=join_tokens
        )
        if not session["chat_enabled"]:
            raise HTTPException(status_code=403, detail="Chat is disabled.")
        message = payload.get("message")
        if not isinstance(message, str) or not message.strip():
            raise HTTPException(status_code=422, detail="message is required.")
        session["chat_messages"].append(
            {"roster_player_id": roster_player_id, "message": message}
        )
        return {"accepted": True}

    @app.post("/join/{join_token}/ready")
    def mark_pregame_ready(join_token: str) -> dict[str, Any]:
        session, roster_player_id = _session_for_join_token(
            join_token, sessions=sessions, join_tokens=join_tokens
        )
        _require_pregame_table(session)
        if session["view"] != "pregame_ready":
            raise HTTPException(
                status_code=409,
                detail="Roster Player must return to the Pregame Ready Screen first.",
            )
        session["ready_status"][roster_player_id] = True
        if all(session["ready_status"].values()):
            session["active_game_started"] = True
            session["view"] = "game"
        return _session_status(session)

    @app.post("/join/{join_token}/return-to-ready")
    def return_to_pregame_ready(join_token: str) -> dict[str, Any]:
        session, roster_player_id = _session_for_join_token(
            join_token, sessions=sessions, join_tokens=join_tokens
        )
        _require_pregame_table(session)
        session["view"] = "pregame_ready"
        session["ready_status"][roster_player_id] = False
        return _human_game_view(session, roster_player_id)

    @app.post("/research/sessions/{game_id}/turn")
    def set_current_turn(
        game_id: str,
        payload: dict[str, Any],
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _require_admin_token(authorization, admin_token)
        session = _session_by_id(game_id, sessions)
        roster_player_id = payload.get("roster_player_id")
        _roster_player_by_id(session, str(roster_player_id))
        session["current_turn_roster_player_id"] = str(roster_player_id)
        if session["connected_humans"].get(str(roster_player_id)) is False:
            session["waiting_for_reconnect"] = str(roster_player_id)
        else:
            session["waiting_for_reconnect"] = None
        return _session_status(session)

    @app.get("/research/sessions/{game_id}/status")
    def session_status(
        game_id: str, authorization: str | None = Header(default=None)
    ) -> dict[str, Any]:
        _require_admin_token(authorization, admin_token)
        return _session_status(_session_by_id(game_id, sessions))

    @app.post("/research/sessions/{game_id}/view")
    def set_session_view(
        game_id: str,
        payload: dict[str, Any],
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _require_admin_token(authorization, admin_token)
        session = _session_by_id(game_id, sessions)
        view = payload.get("view")
        if view not in {"game", "completed_game_inspection"}:
            raise HTTPException(status_code=422, detail="Session view is not valid.")
        session["view"] = view
        return {"game_id": session["game_id"], "view": session["view"]}

    @app.post("/research/sessions/{game_id}/complete-game")
    def complete_pregame_game(
        game_id: str,
        payload: dict[str, Any],
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _require_admin_token(authorization, admin_token)
        session = _session_by_id(game_id, sessions)
        _require_pregame_table(session)
        if not session["active_game_started"]:
            raise HTTPException(
                status_code=409,
                detail="Pregame Table game has not started.",
            )
        score = payload.get("score")
        replay_path = payload.get("replay_path")
        if not isinstance(score, int):
            raise HTTPException(status_code=422, detail="score is required.")
        if not isinstance(replay_path, str) or not replay_path:
            raise HTTPException(status_code=422, detail="replay_path is required.")
        completed_game = {
            "game_index": session["current_game_index"],
            "game_seed": session["seed"] + session["current_game_index"],
            "score": score,
            "replay_path": replay_path,
        }
        session["completed_games"].append(completed_game)
        session["current_game_index"] += 1
        session["active_game_started"] = False
        session["view"] = "completed_game_inspection"
        for roster_player_id in session["human_roster_player_ids"]:
            session["ready_status"][roster_player_id] = False
        return _session_status(session)

    @app.post("/research/sessions/{game_id}/current-game-layout")
    def update_current_pregame_game_layout(
        game_id: str,
        payload: dict[str, Any],
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _require_admin_token(authorization, admin_token)
        session = _session_by_id(game_id, sessions)
        _require_pregame_table(session)
        try:
            _update_pregame_table_layout(session, payload)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _session_status(session)

    return app


def _require_admin_token(authorization: str | None, admin_token: str) -> None:
    expected = f"Bearer {admin_token}"
    if authorization != expected:
        raise HTTPException(status_code=401, detail="Admin token is required.")


def _create_single_game(
    payload: dict[str, Any], *, public_base_url: str
) -> CreatedSingleGame:
    if payload.get("mode") != "single_game":
        raise ValueError("Control API only creates single_game sessions in this slice.")

    roster_players = payload.get("roster_players")
    if not isinstance(roster_players, list) or len(roster_players) < 2:
        raise ValueError("Payload must include at least two Roster Players.")

    game = payload.get("game")
    if not isinstance(game, dict) or "game_seed" not in game:
        raise ValueError("Payload must include game.game_seed metadata.")
    _session_settings_from_payload(payload)

    layout = _layout_from_payload(payload.get("seeded_initial_layout"))
    validated_layout = validate_seeded_initial_layout(
        layout, num_players=len(roster_players)
    )
    game_id = f"single_game_{int(game['game_seed'])}"
    return CreatedSingleGame(
        game_id=game_id,
        mode="single_game",
        game_seed=int(game["game_seed"]),
        layout_source="payload",
        seat_order=validated_layout.seat_order,
        join_links=_human_join_links(roster_players, public_base_url=public_base_url),
    )


def _create_pregame_table(
    payload: dict[str, Any], *, public_base_url: str
) -> CreatedPregameTable:
    if payload.get("mode") != "pregame_table":
        raise ValueError("Control API only creates pregame_table sessions here.")

    roster_players = payload.get("roster_players")
    if not isinstance(roster_players, list) or len(roster_players) < 2:
        raise ValueError("Payload must include at least two Roster Players.")

    game = payload.get("game")
    if not isinstance(game, dict) or "seed" not in game:
        raise ValueError("Payload must include game.seed metadata.")
    _session_settings_from_payload(payload)
    if int(game.get("game_index", 0)) != 0:
        raise ValueError("Pregame Table current game_index must start at zero.")

    layout = _layout_from_payload(payload.get("seeded_initial_layout"))
    validate_seeded_initial_layout(layout, num_players=len(roster_players))
    ready_status = {
        player["roster_player_id"]: player.get("type") == "bot"
        for player in roster_players
    }
    seed = int(game["seed"])
    return CreatedPregameTable(
        table_id=f"pregame_table_{seed}",
        mode="pregame_table",
        seed=seed,
        current_game_index=0,
        join_links=_human_join_links(roster_players, public_base_url=public_base_url),
        ready_status=ready_status,
        uses_public_lobby=False,
    )


def _open_replay(replay: dict[str, Any], *, public_base_url: str) -> OpenedReplay:
    validate_saved_replay(replay)
    layout = _layout_from_payload(replay.get("seeded_initial_layout"))
    players_by_seat = replay.get("players_by_seat")
    if not isinstance(players_by_seat, list) or len(players_by_seat) < 2:
        raise ValueError("Saved Replay must include players_by_seat.")
    validated_layout = validate_seeded_initial_layout(
        layout, num_players=len(players_by_seat)
    )
    game_id = str(replay.get("game_id") or f"replay_{len(validated_layout.deck_order)}")
    return OpenedReplay(
        game_id=game_id,
        replay_url=f"{public_base_url}/replay/{game_id}",
        layout_source="saved_replay",
        seat_order=validated_layout.seat_order,
    )


def _replay_inspection_html(game_id: str, replay: dict[str, Any]) -> str:
    title = html.escape(game_id)
    score = html.escape(str(replay.get("final_score", "unknown")))
    terminal_reason = html.escape(str(replay.get("terminal_reason", "unknown")))
    layout = html.escape(
        json.dumps(replay.get("seeded_initial_layout", {}), indent=2, sort_keys=True)
    )
    players = html.escape(
        json.dumps(replay.get("players_by_seat", []), indent=2, sort_keys=True)
    )
    actions = html.escape(
        json.dumps(replay.get("actions", []), indent=2, sort_keys=True)
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Replay {title}</title>
</head>
<body>
  <main>
    <h1>Replay {title}</h1>
    <section>
      <h2>Final state</h2>
      <p>Final score: {score}</p>
      <p>Terminal reason: {terminal_reason}</p>
    </section>
    <section>
      <h2>Players by seat</h2>
      <pre>{players}</pre>
    </section>
    <section>
      <h2>Actions, clues, and discards</h2>
      <pre>{actions}</pre>
    </section>
    <section>
      <h2>Seeded Initial Layout</h2>
      <pre>{layout}</pre>
    </section>
  </main>
</body>
</html>"""


def _session_from_created_game(
    created_game: CreatedSingleGame, payload: dict[str, Any]
) -> dict[str, Any]:
    roster_players = payload["roster_players"]
    session_settings = _session_settings_from_payload(payload)
    human_ids = [
        player["roster_player_id"]
        for player in roster_players
        if player.get("type") == "human"
    ]
    return {
        "game_id": created_game.game_id,
        "mode": created_game.mode,
        "view": "game",
        "roster_players": roster_players,
        "seat_order": created_game.seat_order,
        "roster_player_to_seat_id": payload["seeded_initial_layout"][
            "roster_player_to_seat_id"
        ],
        "connected_humans": {roster_player_id: False for roster_player_id in human_ids},
        "waiting_for_reconnect": None,
        "current_turn_roster_player_id": None,
        "auto_action_taken": False,
        "timeout_action_taken": False,
        "last_action": None,
        "chat_enabled": session_settings["chat_enabled"],
        "chat_messages": [],
        "identity_display": session_settings["identity_display"],
    }


def _session_from_created_pregame_table(
    created_table: CreatedPregameTable, payload: dict[str, Any]
) -> dict[str, Any]:
    roster_players = payload["roster_players"]
    session_settings = _session_settings_from_payload(payload)
    human_ids = [
        player["roster_player_id"]
        for player in roster_players
        if player.get("type") == "human"
    ]
    return {
        "game_id": created_table.table_id,
        "mode": created_table.mode,
        "seed": created_table.seed,
        "current_game_index": created_table.current_game_index,
        "view": "pregame_ready",
        "roster_players": roster_players,
        "seat_order": payload["seeded_initial_layout"]["seat_order"],
        "roster_player_to_seat_id": payload["seeded_initial_layout"][
            "roster_player_to_seat_id"
        ],
        "connected_humans": {roster_player_id: False for roster_player_id in human_ids},
        "human_roster_player_ids": human_ids,
        "ready_status": dict(created_table.ready_status),
        "active_game_started": False,
        "completed_games": [],
        "waiting_for_reconnect": None,
        "current_turn_roster_player_id": None,
        "auto_action_taken": False,
        "timeout_action_taken": False,
        "last_action": None,
        "chat_enabled": session_settings["chat_enabled"],
        "chat_messages": [],
        "identity_display": session_settings["identity_display"],
    }


def _human_game_view(session: dict[str, Any], roster_player_id: str) -> dict[str, Any]:
    player = _roster_player_by_id(session, roster_player_id)
    view = {
        "game_id": session["game_id"],
        "mode": session["mode"],
        "view": session["view"],
        "roster_player_id": roster_player_id,
        "roster_index": player["roster_index"],
        "current_seat_id": session["roster_player_to_seat_id"][
            str(player["roster_index"])
        ],
        "seat_order": session["seat_order"],
        "roster_player_to_seat_id": session["roster_player_to_seat_id"],
        "uses_public_lobby": False,
        "connected": session["connected_humans"].get(roster_player_id, False),
        "waiting_for_reconnect": session["waiting_for_reconnect"],
        "chat_enabled": session["chat_enabled"],
        "chat_visible": session["chat_enabled"],
        "identity_display": session["identity_display"],
        "players_by_seat": _players_by_seat(session),
    }
    if session["mode"] == "pregame_table":
        view.update(
            {
                "current_game_index": session["current_game_index"],
                "ready": session["ready_status"][roster_player_id],
            }
        )
    return view


def _session_settings_from_payload(payload: dict[str, Any]) -> dict[str, Any]:
    game = payload.get("game")
    if not isinstance(game, dict):
        raise ValueError("Payload must include game settings.")

    chat_enabled = game.get("chat_enabled", False)
    if not isinstance(chat_enabled, bool):
        raise ValueError("game.chat_enabled must be a boolean.")

    identity_display = game.get("identity_display", "anonymous")
    if identity_display not in IDENTITY_DISPLAY_MODES:
        raise ValueError(
            "game.identity_display must be anonymous or show_display_names."
        )

    return {
        "chat_enabled": chat_enabled,
        "identity_display": identity_display,
    }


def _roster_player_by_id(
    session: dict[str, Any], roster_player_id: str
) -> dict[str, Any]:
    for player in session["roster_players"]:
        if player["roster_player_id"] == roster_player_id:
            return player
    raise HTTPException(status_code=404, detail="Roster Player is not in this session.")


def _players_by_seat(session: dict[str, Any]) -> list[dict[str, Any]]:
    if session["identity_display"] == "anonymous":
        return [
            {"seat_id": f"seat_{seat_index}", "label": f"Player {seat_index + 1}"}
            for seat_index, _roster_index in enumerate(session["seat_order"])
        ]
    return [
        _debug_player_by_seat(session, seat_index, roster_index)
        for seat_index, roster_index in enumerate(session["seat_order"])
    ]


def _debug_player_by_seat(
    session: dict[str, Any], seat_index: int, roster_index: int
) -> dict[str, Any]:
    player = _roster_player_by_index(session, roster_index)
    return {
        "seat_id": f"seat_{seat_index}",
        "label": _debug_identity_label(player),
        "roster_player_id": player["roster_player_id"],
        "type": player["type"],
    }


def _debug_identity_label(player: dict[str, Any]) -> str:
    display_name = player.get("display_name")
    if isinstance(display_name, str) and display_name:
        return display_name
    model_path = player.get("model_path")
    if isinstance(model_path, str) and model_path:
        return model_path
    return str(player["roster_player_id"])


def _roster_player_by_index(
    session: dict[str, Any], roster_index: int
) -> dict[str, Any]:
    for player in session["roster_players"]:
        if player["roster_index"] == roster_index:
            return player
    raise HTTPException(status_code=404, detail="Roster Player is not in this session.")


def _session_for_join_token(
    join_token: str,
    *,
    sessions: dict[str, dict[str, Any]],
    join_tokens: dict[str, tuple[str, str]],
) -> tuple[dict[str, Any], str]:
    credential = join_tokens.get(join_token)
    if credential is None:
        raise HTTPException(status_code=404, detail="Join link is not valid.")
    game_id, roster_player_id = credential
    return _session_by_id(game_id, sessions), roster_player_id


def _invalidate_session_join_tokens(
    game_id: str, *, join_tokens: dict[str, tuple[str, str]]
) -> None:
    stale_tokens = [
        join_token
        for join_token, (token_game_id, _roster_player_id) in join_tokens.items()
        if token_game_id == game_id
    ]
    for join_token in stale_tokens:
        del join_tokens[join_token]


def _session_by_id(
    game_id: str, sessions: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    try:
        return sessions[game_id]
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Session is not valid.") from exc


def _session_status(session: dict[str, Any]) -> dict[str, Any]:
    status_payload = {
        "game_id": session["game_id"],
        "paused": session["waiting_for_reconnect"] is not None,
        "waiting_for_reconnect": session["waiting_for_reconnect"],
        "current_turn_roster_player_id": session["current_turn_roster_player_id"],
        "auto_action_taken": session["auto_action_taken"],
        "timeout_action_taken": session["timeout_action_taken"],
        "last_action": session["last_action"],
    }
    if session["mode"] == "pregame_table":
        status_payload.update(
            {
                "current_game_index": session["current_game_index"],
                "ready_status": session["ready_status"],
                "active_game_started": session["active_game_started"],
                "completed_games": session["completed_games"],
            }
        )
    return status_payload


def _update_pregame_table_layout(
    session: dict[str, Any], payload: dict[str, Any]
) -> None:
    game_index = _required_int(payload, "game_index")
    game_seed = _required_int(payload, "game_seed")
    if game_index != session["current_game_index"]:
        raise HTTPException(
            status_code=409,
            detail="Pregame Table layout game_index must match current game index.",
        )
    if game_seed != session["seed"] + session["current_game_index"]:
        raise HTTPException(
            status_code=409,
            detail="Pregame Table layout game_seed must match seed + game_index.",
        )
    layout = _layout_from_payload(payload.get("seeded_initial_layout"))
    validated_layout = validate_seeded_initial_layout(
        layout, num_players=len(session["roster_players"])
    )
    session["seat_order"] = validated_layout.seat_order
    session["roster_player_to_seat_id"] = {
        str(roster_index): seat_id
        for roster_index, seat_id in validated_layout.roster_player_to_seat_id.items()
    }


def _required_int(payload: dict[str, Any], key: str) -> int:
    value = payload.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise HTTPException(status_code=422, detail=f"{key} is required.")
    return value


def _require_pregame_table(session: dict[str, Any]) -> None:
    if session["mode"] != "pregame_table":
        raise HTTPException(status_code=409, detail="Session is not a Pregame Table.")


def _layout_from_payload(raw_layout: Any) -> SeededInitialLayout:
    if not isinstance(raw_layout, dict):
        raise ValueError("Payload must include seeded_initial_layout.")

    raw_deck = raw_layout.get("deck_order")
    if not isinstance(raw_deck, list):
        raise ValueError("seeded_initial_layout.deck_order must be a list.")
    deck_order = [_card_identity(card) for card in raw_deck]

    raw_assignment = raw_layout.get("roster_player_to_seat_id")
    if not isinstance(raw_assignment, dict):
        raise ValueError(
            "seeded_initial_layout.roster_player_to_seat_id must be a mapping."
        )
    assignment = {
        int(roster_index): str(seat_id)
        for roster_index, seat_id in raw_assignment.items()
    }
    return SeededInitialLayout(
        deck_order=deck_order,
        seat_order=list(raw_layout.get("seat_order", [])),
        roster_player_to_seat_id=assignment,
    )


def _card_identity(card: Any) -> tuple[int, int]:
    try:
        if isinstance(card, dict):
            color = card["color"]
            rank = card["rank"]
        else:
            color = card[0]
            rank = card[1]
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("Deck Order card must include color and rank.") from exc
    return int(color), int(rank)


def _human_join_links(
    roster_players: list[dict[str, Any]], *, public_base_url: str
) -> dict[str, str]:
    links = {}
    for player in roster_players:
        if player.get("type") != "human":
            continue
        roster_player_id = str(player["roster_player_id"])
        join_token = secrets.token_urlsafe(32)
        links[roster_player_id] = f"{public_base_url}/join/{join_token}"
    return links


def main() -> None:
    """Run the research control API service."""

    parser = argparse.ArgumentParser(prog="hanabi-live-control-api")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    admin_token = os.environ.get("HANABI_LIVE_ADMIN_TOKEN")
    if not admin_token:
        raise SystemExit("HANABI_LIVE_ADMIN_TOKEN is required.")

    import uvicorn

    uvicorn.run(
        create_control_app(admin_token=admin_token),
        host=args.host,
        port=args.port,
    )


if __name__ == "__main__":
    main()

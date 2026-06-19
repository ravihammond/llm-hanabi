from __future__ import annotations

import argparse
import html
import json
import os
import secrets
from dataclasses import dataclass
from typing import Any
from urllib import error, request

from fastapi import FastAPI, Header, HTTPException, status
from fastapi.responses import HTMLResponse, JSONResponse

from hanabi_live.layout import (
    SeededInitialLayout,
    seeded_initial_layout_from_mapping,
    validate_seeded_initial_layout,
)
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
            raise ControlApiError(
                f"Control API rejected replay open: {detail}"
            ) from exc
        except error.URLError as exc:
            raise ControlApiError(f"Control API is unavailable: {exc.reason}") from exc
        return OpenedReplay(**response_body)


def create_control_app(
    *, admin_token: str, public_base_url: str = "http://127.0.0.1:8765"
) -> FastAPI:
    """Create the localhost-only research control API app."""

    app = FastAPI()
    sessions: dict[str, dict[str, Any]] = {}

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/research/single-game", status_code=status.HTTP_201_CREATED)
    def create_single_game(
        payload: dict[str, Any], authorization: str | None = Header(default=None)
    ) -> JSONResponse:
        _require_admin_token(authorization, admin_token)
        try:
            created = _create_single_game(payload, public_base_url=public_base_url)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        sessions[created.game_id] = payload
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
        sessions[opened.game_id] = replay
        return JSONResponse(
            status_code=status.HTTP_201_CREATED,
            content=opened.__dict__,
        )

    @app.get("/replay/{game_id}", response_class=HTMLResponse)
    def inspect_replay(game_id: str) -> HTMLResponse:
        replay = sessions.get(game_id)
        if replay is None:
            raise HTTPException(status_code=404, detail="Replay not found.")
        return HTMLResponse(_replay_inspection_html(game_id, replay))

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


def _layout_from_payload(raw_layout: Any) -> SeededInitialLayout:
    try:
        return seeded_initial_layout_from_mapping(raw_layout)
    except (TypeError, ValueError) as exc:
        raise ValueError(str(exc)) from exc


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

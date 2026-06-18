from __future__ import annotations

import argparse
import json
import os
import secrets
from dataclasses import dataclass
from typing import Any
from urllib import error, request

from fastapi import FastAPI, Header, HTTPException, status
from fastapi.responses import JSONResponse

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

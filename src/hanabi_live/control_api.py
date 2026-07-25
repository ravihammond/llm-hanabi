from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from urllib import error, request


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
    table_id: int | None = None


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
class CreatedBotJoinSession:
    """A non-admin join credential for one bot Roster Player."""

    game_id: str
    roster_player_id: str
    join_credential: str
    server_url: str
    our_player_index: int


@dataclass(frozen=True)
class OpenedReplay:
    """A local Saved Replay inspection session."""

    game_id: str
    replay_url: str
    layout_source: str
    seat_order: list[int]


class ResearchControlClient:
    """HTTP client for the Hanabi.live localhost research control API."""

    def __init__(self, *, base_url: str, admin_token: str) -> None:
        self._base_url = base_url.rstrip("/")
        self._admin_token = admin_token

    @property
    def admin_token(self) -> str:
        """Return the admin token used for control API requests."""

        return self._admin_token

    def create_single_game(self, payload: dict[str, Any]) -> CreatedSingleGame:
        """Create a layout-injected Single Game through the control API."""

        return CreatedSingleGame(
            **self._post_json("/research/single-game", payload, "single_game creation")
        )

    def create_pregame_table(self, payload: dict[str, Any]) -> CreatedPregameTable:
        """Create a private Pregame Table through the control API."""

        return CreatedPregameTable(
            **self._post_json(
                "/research/pregame-table", payload, "pregame_table creation"
            )
        )

    def create_bot_join_session(
        self, game_id: str, *, roster_player_id: str
    ) -> CreatedBotJoinSession:
        """Mint a non-admin join credential for one bot Roster Player."""

        return CreatedBotJoinSession(
            **self._post_json(
                f"/research/sessions/{game_id}/bot-join-session",
                {"roster_player_id": roster_player_id},
                "bot join-session creation",
            )
        )

    def open_replay(self, replay: dict[str, Any]) -> OpenedReplay:
        """Import a Saved Replay for local inspection."""

        return OpenedReplay(
            **self._post_json("/research/replay/open", replay, "replay open")
        )

    def update_pregame_table_layout(
        self, table_id: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        """Publish the current Pregame Table game's resolved layout."""

        return self._post_json(
            f"/research/sessions/{table_id}/current-game-layout",
            payload,
            "pregame_table layout update",
        )

    def restart_single_game(
        self, game_id: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        """Apply one pending persistent Single Game restart request."""

        return self._post_json(
            f"/research/sessions/{game_id}/restart",
            payload,
            "single_game restart",
        )

    def publish_hsm_snapshot(
        self,
        game_id: str,
        *,
        request_id: int,
        snapshot: dict[str, Any],
    ) -> dict[str, Any]:
        """Publish one completed authorized snapshot to waiting game clients."""

        return self._post_json(
            f"/research/sessions/{game_id}/hsm-snapshot",
            {"request_id": request_id, "snapshot": snapshot},
            "HSM snapshot publication",
        )

    def publish_hsm_snapshot_failure(
        self,
        game_id: str,
        *,
        request_id: int,
        error: str,
        failure: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Publish an explicit terminal failure to one waiting game client."""

        payload: dict[str, Any] = {"request_id": request_id, "error": error}
        if failure is not None:
            payload["failure"] = failure
        return self._post_json(
            f"/research/sessions/{game_id}/hsm-snapshot-failure",
            payload,
            "HSM snapshot failure publication",
        )

    def get_session_status(self, game_id: str) -> dict[str, Any]:
        """Fetch live research session status from the control API."""

        return self._request_json(
            "GET",
            f"/research/sessions/{game_id}/status",
            None,
            "session status",
        )

    def submit_bot_action(
        self, game_id: str, *, roster_player_id: str, action: str
    ) -> dict[str, Any]:
        """Submit one validated bot action to a live research session."""

        return self._request_json(
            "POST",
            f"/research/sessions/{game_id}/bot-action",
            {
                "roster_player_id": roster_player_id,
                "action": action,
            },
            "bot action",
        )

    def _post_json(
        self, path: str, payload: dict[str, Any], operation: str
    ) -> dict[str, Any]:
        return self._request_json("POST", path, payload, operation)

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None,
        operation: str,
    ) -> dict[str, Any]:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        http_request = request.Request(
            f"{self._base_url}{path}",
            data=body,
            headers={
                "Authorization": f"Bearer {self._admin_token}",
                "Content-Type": "application/json",
            },
            method=method,
        )
        try:
            with request.urlopen(http_request, timeout=10) as response:
                return json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8")
            raise ControlApiError(
                f"Control API rejected {operation}: {detail}"
            ) from exc
        except error.URLError as exc:
            raise ControlApiError(f"Control API is unavailable: {exc.reason}") from exc

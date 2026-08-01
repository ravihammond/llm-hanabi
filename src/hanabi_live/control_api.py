from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from urllib import error, request
from urllib.parse import urlparse


class ControlApiError(RuntimeError):
    """Raised when the research control API rejects a request."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class UnifiedProtocolError(ControlApiError):
    """Raised when the running server cannot honor unified manual mode."""


UNIFIED_MANUAL_CAPABILITY = "unified_manual_v1"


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
    hsm_archive_generation_id: int = 0
    unified_join_link: str | None = None
    capabilities: tuple[str, ...] = ()


def validate_unified_create_response(created: CreatedSingleGame) -> None:
    """Fail closed unless a create response implements unified manual v1."""

    if UNIFIED_MANUAL_CAPABILITY not in created.capabilities:
        raise UnifiedProtocolError(
            "Control API does not advertise unified_manual_v1; "
            "the running Hanabi.live image or protocol is stale."
        )
    unified_join_link = created.unified_join_link
    parsed_join_link = (
        urlparse(unified_join_link.strip())
        if isinstance(unified_join_link, str)
        else None
    )
    if not (
        isinstance(unified_join_link, str)
        and unified_join_link == unified_join_link.strip()
        and parsed_join_link is not None
        and parsed_join_link.scheme in {"http", "https"}
        and parsed_join_link.netloc
    ):
        raise UnifiedProtocolError(
            "Unified creation requires one nonempty unified bearer link with an "
            "HTTP(S) URL; "
            "the running Hanabi.live image or protocol is stale."
        )
    if created.join_links != {}:
        raise UnifiedProtocolError(
            "Unified creation requires no ordinary player join links; "
            "the running Hanabi.live image or protocol is stale."
        )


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

        response = self._post_json(
            "/research/single-game", payload, "single_game creation"
        )
        raw_capabilities = response.get("capabilities", [])
        if not isinstance(raw_capabilities, list) or any(
            not isinstance(capability, str) or not capability
            for capability in raw_capabilities
        ):
            error_type = (
                UnifiedProtocolError
                if payload.get("unified") is True
                else ControlApiError
            )
            raise error_type(
                "Control API capabilities must be a list of strings, all nonempty."
            )
        capabilities = tuple(raw_capabilities)
        response["capabilities"] = capabilities
        created = CreatedSingleGame(**response)
        if payload.get("unified") is True:
            validate_unified_create_response(created)
        return created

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
        protocol_version: int,
        server_request_id: int,
        client_request_id: int,
        archive_generation_id: int,
        target_boundary: int,
        evidence_boundary: int,
        perspective_player: int,
        actor_player: int,
        semantic_profile_id: int,
        authority_legal_projection_digest: str,
        snapshot: dict[str, Any],
    ) -> dict[str, Any]:
        """Publish one completed authorized snapshot to waiting game clients."""

        return self._post_json(
            f"/research/sessions/{game_id}/hsm-snapshot",
            {
                "protocol_version": protocol_version,
                "server_request_id": server_request_id,
                "client_request_id": client_request_id,
                "archive_generation_id": archive_generation_id,
                "target_boundary": target_boundary,
                "evidence_boundary": evidence_boundary,
                "perspective_player": perspective_player,
                "actor_player": actor_player,
                "semantic_profile_id": semantic_profile_id,
                "authority_legal_projection_digest": (
                    authority_legal_projection_digest
                ),
                "snapshot": snapshot,
            },
            "HSM snapshot publication",
        )

    def publish_hsm_snapshot_failure(
        self,
        game_id: str,
        *,
        protocol_version: int,
        server_request_id: int,
        client_request_id: int,
        archive_generation_id: int,
        target_boundary: int,
        evidence_boundary: int,
        perspective_player: int,
        actor_player: int,
        semantic_profile_id: int,
        authority_legal_projection_digest: str,
        error: str,
        failure: dict[str, Any],
    ) -> dict[str, Any]:
        """Publish an explicit terminal failure to one waiting game client."""

        payload: dict[str, Any] = {
            "protocol_version": protocol_version,
            "server_request_id": server_request_id,
            "client_request_id": client_request_id,
            "archive_generation_id": archive_generation_id,
            "target_boundary": target_boundary,
            "evidence_boundary": evidence_boundary,
            "perspective_player": perspective_player,
            "actor_player": actor_player,
            "semantic_profile_id": semantic_profile_id,
            "authority_legal_projection_digest": (authority_legal_projection_digest),
            "error": error,
            "failure": failure,
        }
        return self._post_json(
            f"/research/sessions/{game_id}/hsm-snapshot-failure",
            payload,
            "HSM snapshot failure publication",
        )

    def publish_hsm_snapshot_unavailable(
        self,
        game_id: str,
        *,
        protocol_version: int,
        server_request_id: int,
        client_request_id: int,
        archive_generation_id: int,
        target_boundary: int,
        evidence_boundary: int,
        perspective_player: int,
        actor_player: int,
        semantic_profile_id: int,
        authority_legal_projection_digest: str,
        reason_code: str,
        error: str,
    ) -> dict[str, Any]:
        """Publish a privacy-safe terminal diagnostic-unavailable response."""

        return self._post_json(
            f"/research/sessions/{game_id}/hsm-snapshot-unavailable",
            {
                "protocol_version": protocol_version,
                "server_request_id": server_request_id,
                "client_request_id": client_request_id,
                "archive_generation_id": archive_generation_id,
                "target_boundary": target_boundary,
                "evidence_boundary": evidence_boundary,
                "perspective_player": perspective_player,
                "actor_player": actor_player,
                "semantic_profile_id": semantic_profile_id,
                "authority_legal_projection_digest": (
                    authority_legal_projection_digest
                ),
                "reason_code": reason_code,
                "error": error,
            },
            "HSM snapshot unavailable publication",
        )

    def publish_hsm_physical_truth(
        self,
        game_id: str,
        *,
        protocol_version: int,
        server_request_id: int,
        client_request_id: int,
        archive_generation_id: int,
        target_boundary: int,
        perspective_player: int,
        overlay: dict[str, Any],
    ) -> dict[str, Any]:
        """Publish a separately authorized Physical Truth Overlay."""

        return self._post_json(
            f"/research/sessions/{game_id}/hsm-physical-truth",
            {
                "protocol_version": protocol_version,
                "server_request_id": server_request_id,
                "client_request_id": client_request_id,
                "archive_generation_id": archive_generation_id,
                "target_boundary": target_boundary,
                "perspective_player": perspective_player,
                "overlay": overlay,
            },
            "Physical Truth publication",
        )

    def publish_hsm_physical_truth_failure(
        self,
        game_id: str,
        *,
        protocol_version: int,
        server_request_id: int,
        client_request_id: int,
        archive_generation_id: int,
        target_boundary: int,
        perspective_player: int,
        error: str,
    ) -> dict[str, Any]:
        """Publish a privacy-safe Physical Truth request rejection."""

        return self._post_json(
            f"/research/sessions/{game_id}/hsm-physical-truth-failure",
            {
                "protocol_version": protocol_version,
                "server_request_id": server_request_id,
                "client_request_id": client_request_id,
                "archive_generation_id": archive_generation_id,
                "target_boundary": target_boundary,
                "perspective_player": perspective_player,
                "error": error,
            },
            "Physical Truth failure publication",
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
                decoded = json.loads(response.read().decode("utf-8"))
                if not isinstance(decoded, dict):
                    raise ControlApiError(
                        f"Control API returned an invalid response for {operation}."
                    )
                return decoded
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8")
            raise ControlApiError(
                f"Control API rejected {operation}: {detail}",
                status_code=exc.code,
                retryable=exc.code == 503,
            ) from exc
        except error.URLError as exc:
            raise ControlApiError(
                f"Control API is unavailable: {exc.reason}",
                retryable=True,
            ) from exc

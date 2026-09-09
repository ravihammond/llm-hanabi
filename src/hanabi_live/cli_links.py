"""Select and present participant links for local and remote viewers."""

from __future__ import annotations

import sys
import webbrowser
from dataclasses import dataclass

from hanabi_live.cli_output import _print_section, _style, _supports_ansi_control
from hanabi_live.cloudflare import CloudflareQuickTunnel
from hanabi_live.control_api import (
    CreatedPregameTable,
    CreatedSingleGame,
    UnifiedProtocolError,
    validate_unified_create_response,
)


@dataclass
class RemoteJoinAccess:
    """Remote join access resources for one play session."""

    tunnel: CloudflareQuickTunnel

    @property
    def public_base_url(self) -> str | None:
        """Return the verified public join base URL."""

        return self.tunnel.public_base_url

    def shutdown(self) -> None:
        """Stop remote join resources."""

        self.tunnel.shutdown()


def _print_remote_setup_summary(
    created_game: CreatedSingleGame | CreatedPregameTable,
    payload: dict,
    remote_access: RemoteJoinAccess,
    *,
    file=None,
) -> None:
    """Present reachable local and remote participant links."""
    if file is None:
        file = sys.stdout
    _print_section("Ready", file=file)
    print(
        f"  Status: {_style_cli_accent('ready', '32', file=file)}",
        file=file,
        flush=True,
    )
    local_links = _join_link_rows(
        created_game,
        payload,
        tunnel=None,
        locations={"local"},
    )
    remote_links = _join_link_rows(
        created_game,
        payload,
        tunnel=remote_access,
        locations={"remote"},
    )
    _print_join_link_section("Local human link", local_links, file=file)
    _print_join_link_section("Remote human link", remote_links, file=file)
    _print_remote_next_steps(file=file)


def _print_join_links(
    created_game: CreatedSingleGame | CreatedPregameTable,
    payload: dict,
    *,
    tunnel: RemoteJoinAccess | None,
    locations: set[str] | None = None,
    file=None,
) -> None:
    """Print the eligible links for the requested participant locations."""
    if file is None:
        file = sys.stdout
    for player_label, join_link in _join_link_rows(
        created_game,
        payload,
        tunnel=tunnel,
        locations=locations,
    ):
        print(
            f"  join {player_label}: {_format_cli_link(join_link, file=file)}",
            file=file,
            flush=True,
        )


def _print_join_link_section(
    title: str,
    rows: list[tuple[str, str]],
    *,
    file=None,
) -> None:
    """Print one labeled group of participant links."""
    if file is None:
        file = sys.stdout
    if not rows:
        return
    section_title = title + ("s" if len(rows) > 1 else "")
    print("", file=file)
    print(f"  {_style(section_title, '1', file=file)}", file=file, flush=True)
    for player_label, join_link in rows:
        print(
            f"    {player_label:<16} {_format_cli_link(join_link, file=file)}",
            file=file,
            flush=True,
        )


def _print_remote_next_steps(*, file=None) -> None:
    """Explain how to keep the live session running and shut it down."""
    if file is None:
        file = sys.stdout
    print("", file=file)
    print("Keep this terminal open while the session is active.", file=file, flush=True)
    print(
        "Press Ctrl-C when finished to shut down the game.",
        file=file,
        flush=True,
    )


def _format_cli_link(url: str, *, file=None) -> str:
    """Format a clickable terminal hyperlink when the output supports it."""
    if file is None:
        file = sys.stdout
    display_url = _style_cli_accent(url, "34;4", file=file)
    if not _supports_ansi_control(file):
        return display_url
    return f"\033]8;;{url}\033\\{display_url}\033]8;;\033\\"


def _style_cli_accent(text: str, code: str, *, file=None) -> str:
    """Apply an accent only when the output supports terminal controls."""
    if file is None:
        file = sys.stdout
    if not _supports_ansi_control(file):
        return text
    return f"\033[{code}m{text}\033[0m"


def _join_link_rows(
    created_game: CreatedSingleGame | CreatedPregameTable,
    payload: dict,
    *,
    tunnel: RemoteJoinAccess | None,
    locations: set[str] | None = None,
) -> list[tuple[str, str]]:
    """Return reachable participant links and the eligible local viewer fallback.

    Remote links are rewritten through the verified public tunnel. Join links
    for bot players and other server-only identities are omitted.

    Raises:
        RuntimeError: If a remote human needs a link before the public tunnel
            is available.
    """

    unified_join_link = _validated_unified_join_link(created_game, payload)
    if unified_join_link is not None:
        return [("Unified manual game", unified_join_link)]
    human_players = {
        player["roster_player_id"]: player
        for player in payload["roster_players"]
        if player.get("type") == "human"
    }
    rows = []
    for roster_player_id, join_link in sorted(created_game.join_links.items()):
        player = human_players.get(roster_player_id)
        if player is None:
            continue
        location = player.get("location")
        if locations is not None and location not in locations:
            continue
        player_label = _join_link_player_label(player)
        if location == "remote":
            if tunnel is None or tunnel.public_base_url is None:
                raise RuntimeError(
                    "remote human join links require a verified Cloudflare "
                    "Remote Human Public Tunnel."
                )
            remote_link = _rewrite_join_link(join_link, tunnel.public_base_url)
            rows.append((player_label, remote_link))
        else:
            rows.append((player_label, join_link))
    viewer_link = getattr(created_game, "viewer_join_link", None)
    has_local_human = any(
        player.get("location") == "local" for player in human_players.values()
    )
    if (
        viewer_link
        and not has_local_human
        and (locations is None or "local" in locations)
    ):
        rows.append(("Local viewer", viewer_link))
    return rows


def _join_link_player_label(player: dict) -> str:
    """Return the configured participant display name."""
    display_name = player.get("display_name")
    if isinstance(display_name, str) and display_name:
        return display_name
    return str(player["roster_player_id"])


def _open_local_human_links(
    created_game: CreatedSingleGame | CreatedPregameTable, payload: dict
) -> None:
    """Open the eligible local participant destinations."""
    for _, join_link in _join_link_rows(
        created_game, payload, tunnel=None, locations={"local"}
    ):
        webbrowser.open(join_link)


def _validated_unified_join_link(
    created_game: CreatedSingleGame | CreatedPregameTable,
    payload: dict,
) -> str | None:
    """Return the sole unified link, failing closed for incompatible responses."""

    if payload.get("unified") is not True:
        return None
    if not isinstance(created_game, CreatedSingleGame):
        raise UnifiedProtocolError(
            "Unified mode requires a Single Game response; "
            "the running Hanabi.live image or protocol is stale."
        )
    validate_unified_create_response(created_game)
    assert created_game.unified_join_link is not None
    return created_game.unified_join_link


def _rewrite_join_link(join_link: str, public_base_url: str) -> str:
    """Publish a remote participant token through its verified tunnel."""
    local_parts = join_link.split("/join/", 1)
    if len(local_parts) != 2:
        raise RuntimeError("Roster-Player Join Link must contain /join/.")
    return f"{public_base_url.rstrip('/')}/join/{local_parts[1]}"

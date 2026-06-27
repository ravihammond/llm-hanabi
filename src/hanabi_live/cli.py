from __future__ import annotations

import argparse
import copy
import json
import os
import secrets
import signal
import sys
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from hanabi_live.adapters.jaxmarl_layout import resolve_seeded_initial_layout
from hanabi_live.config import (
    ConfigError,
    apply_dot_path_override,
    attach_layout,
    load_config,
    parse_player_override,
    parse_override_value,
    resolve_play_config,
)
from hanabi_live.control_api import (
    CreatedBotJoinSession,
    ControlApiError,
    CreatedPregameTable,
    CreatedSingleGame,
    OpenedReplay,
    ResearchControlClient,
)
from hanabi_live.doctor import check_hanabi_live_stack, run_doctor
from hanabi_live.localhost_run import LocalhostRunTunnel, resolve_local_ui_port
from hanabi_live.pregame_table import run_pregame_table_acceptance_slice
from hanabi_live.replay import ReplayOpenError, load_saved_replay
from hanabi_live.single_game import (
    DEFAULT_BOT_ACTION_DELAY_SECONDS,
    run_single_game_live_slice,
)
from hanabi_live.stack import DockerComposeStack, NativeHanabiLiveStack
from hanabi_live.willflame import (
    DockerComposeWillflameRuntime,
    NativeWillflameRuntime,
    WillflameRuntimeSpec,
)


@dataclass
class RemoteJoinAccess:
    """Remote join access resources for one play session."""

    tunnel: LocalhostRunTunnel

    @property
    def public_base_url(self) -> str | None:
        """Return the verified public join base URL."""

        return self.tunnel.public_base_url

    def shutdown(self) -> None:
        """Stop remote join resources."""

        self.tunnel.shutdown()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the hanabi-live command."""

    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "play":
            return _run_play(args)
        if args.command == "doctor":
            return _run_doctor()
        if args.command == "replay" and args.replay_command == "open":
            return _run_replay_open(args)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ReplayOpenError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ControlApiError as exc:
        print(
            f"error: failed to import/open Saved Replay via local control API: {exc}",
            file=sys.stderr,
        )
        return 1
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    parser.print_help()
    return 2


def _run_play(args: argparse.Namespace) -> int:
    config = load_config(Path(args.config))
    named_overrides = {
        "mode": args.mode,
        "anonymous": args.anonymous,
        "game.seed": args.seed,
        "game.game_index": args.game_index,
        "game.identity_display": args.identity_display,
        "game.chat_enabled": args.chat_enabled,
    }
    dot_path_overrides = [
        _parse_set_override(raw_override) for raw_override in args.set_overrides
    ]
    player_overrides = _parse_player_overrides(args)
    seed_was_generated = not _has_explicit_seed_after_overrides(
        config,
        named_overrides=named_overrides,
        dot_path_overrides=dot_path_overrides,
    )
    resolved = resolve_play_config(
        config,
        named_overrides=named_overrides,
        dot_path_overrides=dot_path_overrides,
        player_overrides=player_overrides,
    )
    game = resolved["game"]
    if seed_was_generated:
        print(f"generated seed: {game['seed']}")
    print(f"resolved Game Seed: {game['game_seed']}")
    if args.bot_action_delay < 0:
        raise ConfigError("--bot-action-delay must be non-negative.")

    layout = resolve_seeded_initial_layout(
        game["game_seed"],
        num_players=len(resolved["roster_players"]),
    )
    payload = attach_layout(resolved, layout)
    if args.write_artifact:
        artifact_path = Path(args.write_artifact)
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        artifact_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    if not args.no_start_stack and payload["mode"] == "single_game":
        has_remote_human = _has_remote_human(payload)
        if has_remote_human:
            created_game, control_client, tunnel, stack, owns_stack = (
                _start_stack_create_game_and_maybe_tunnel(args, payload)
            )
        else:
            created_game, control_client, stack, owns_stack = (
                _start_stack_and_create_single_game(args, payload)
            )
            tunnel = None
        if not has_remote_human:
            print(f"created single_game: {created_game.game_id}", flush=True)
        interrupted = False
        try:
            if not has_remote_human:
                _print_join_links(created_game, payload, tunnel=None, locations={"local"})
                if not args.no_browser:
                    _open_local_human_links(created_game, payload)
            if not _has_bot_player(payload):
                _wait_for_manual_single_game()
                return 0
            willflame_specs = _mint_willflame_specs(
                control_client,
                session_id=created_game.game_id,
                payload=payload,
            )
            live_slice_kwargs = {
                "created_game": created_game,
                "payload": payload,
                "replay_dir": Path(args.replay_dir),
                "control_client": control_client,
                "timeout_seconds": args.game_timeout,
                "bot_action_delay_seconds": args.bot_action_delay,
            }
            if willflame_specs:
                live_slice_kwargs["willflame_runtime"] = _build_willflame_runtime(
                    args,
                    replay_dir=Path(args.replay_dir),
                )
                live_slice_kwargs["willflame_specs"] = willflame_specs
            replay_path = run_single_game_live_slice(**live_slice_kwargs)
            print(f"replay written: {replay_path}")
        except KeyboardInterrupt:
            interrupted = True
            raise
        finally:
            if tunnel is not None:
                tunnel.shutdown()
            if interrupted and owns_stack:
                _stop_stack_after_interrupt(stack)
    elif not args.no_start_stack:
        if args.pregame_games <= 0:
            raise ConfigError("--pregame-games must be a positive integer.")
        has_remote_human = _has_remote_human(payload)
        if has_remote_human:
            created_table, control_client, tunnel, stack, owns_stack = (
                _start_stack_create_table_and_maybe_tunnel(args, payload)
            )
        else:
            created_table, control_client, stack, owns_stack = (
                _start_stack_and_create_pregame_table(args, payload)
            )
            tunnel = None
        if not has_remote_human:
            print(f"created pregame_table: {created_table.table_id}", flush=True)
            print(f"current game index: {created_table.current_game_index}", flush=True)
        interrupted = False
        try:
            if not has_remote_human:
                _print_join_links(created_table, payload, tunnel=None, locations={"local"})
                if not args.no_browser:
                    _open_local_human_links(created_table, payload)
            willflame_specs = _mint_willflame_specs(
                control_client,
                session_id=created_table.table_id,
                payload=payload,
            )
            pregame_kwargs = {
                "created_table": created_table,
                "payload": payload,
                "replay_dir": Path(args.replay_dir),
                "games_to_complete": args.pregame_games,
                "layout_resolver": resolve_seeded_initial_layout,
                "layout_publisher": lambda layout_payload: control_client.update_pregame_table_layout(
                    created_table.table_id,
                    layout_payload,
                ),
            }
            if willflame_specs:
                pregame_kwargs["willflame_runtime"] = _build_willflame_runtime(
                    args,
                    replay_dir=Path(args.replay_dir),
                )
                pregame_kwargs["willflame_specs"] = willflame_specs
            manifest_path = run_pregame_table_acceptance_slice(**pregame_kwargs)
            print(f"manifest written: {manifest_path}")
        except KeyboardInterrupt:
            interrupted = True
            raise
        finally:
            if tunnel is not None:
                tunnel.shutdown()
            if interrupted and owns_stack:
                _stop_stack_after_interrupt(stack)
    return 0


def _run_doctor() -> int:
    result = run_doctor(stack_checker=check_hanabi_live_stack)
    for line in result.lines:
        print(line)
    return 0 if result.ok else 1


def _run_replay_open(args: argparse.Namespace) -> int:
    replay = load_saved_replay(Path(args.path))
    opened = _start_stack_and_open_replay(args, replay)
    print(f"replay url: {opened.replay_url}")
    if not args.no_browser:
        webbrowser.open(opened.replay_url)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hanabi-live")
    subparsers = parser.add_subparsers(dest="command")

    play = subparsers.add_parser("play")
    play.add_argument("--config", required=True)
    play.add_argument("--mode", choices=["single_game", "pregame_table"])
    play.add_argument("--seed", type=int)
    play.add_argument("--game-index", type=int)
    play.add_argument(
        "--identity-display",
        choices=["anonymous", "show_display_names"],
    )
    play.add_argument(
        "--anonymous",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    play.add_argument(
        "--chat-enabled", dest="chat_enabled", action="store_true", default=None
    )
    play.add_argument("--no-chat-enabled", dest="chat_enabled", action="store_false")
    play.add_argument("--set", dest="set_overrides", action="append", default=[])
    for player_number in range(1, 7):
        play.add_argument(f"--player{player_number}")
    play.add_argument("--write-artifact")
    play.add_argument("--replay-dir", default="artifacts/hanabi-live/replays")
    play.add_argument("--pregame-games", type=int, default=2)
    play.add_argument("--runner", choices=["native", "compose"], default="native")
    play.add_argument("--compose-file", default="docker-compose.hanabi-live.yml")
    play.add_argument("--control-port", type=int, default=8081)
    play.add_argument("--no-start-stack", action="store_true")
    play.add_argument("--no-browser", action="store_true")
    play.add_argument("--game-timeout", type=float)
    play.add_argument(
        "--bot-action-delay",
        type=float,
        default=DEFAULT_BOT_ACTION_DELAY_SECONDS,
    )

    replay = subparsers.add_parser("replay")
    replay_subparsers = replay.add_subparsers(dest="replay_command")
    replay_open = replay_subparsers.add_parser("open")
    replay_open.add_argument("path")
    replay_open.add_argument("--compose-file", default="docker-compose.hanabi-live.yml")
    replay_open.add_argument("--control-port", type=int, default=8081)
    replay_open.add_argument("--no-browser", action="store_true")

    subparsers.add_parser("doctor")
    return parser


def _start_stack_and_create_single_game(
    args: argparse.Namespace, payload: dict
) -> tuple[
    CreatedSingleGame,
    ResearchControlClient,
    DockerComposeStack | NativeHanabiLiveStack,
    bool,
]:
    stack, admin_token, owns_stack = _prepare_control_api_stack(
        args,
        replace_existing=True,
    )
    client = ResearchControlClient(
        base_url=stack.control_base_url,
        admin_token=admin_token,
    )
    return client.create_single_game(payload), client, stack, owns_stack


def _start_stack_and_create_pregame_table(
    args: argparse.Namespace, payload: dict
) -> tuple[
    CreatedPregameTable,
    ResearchControlClient,
    DockerComposeStack | NativeHanabiLiveStack,
    bool,
]:
    stack, admin_token, owns_stack = _prepare_control_api_stack(
        args,
        replace_existing=True,
    )
    client = ResearchControlClient(
        base_url=stack.control_base_url,
        admin_token=admin_token,
    )
    return client.create_pregame_table(payload), client, stack, owns_stack


def _start_stack_and_open_replay(
    args: argparse.Namespace, replay: dict
) -> OpenedReplay:
    stack, admin_token, _owns_stack = _prepare_control_api_stack(args)
    client = ResearchControlClient(
        base_url=stack.control_base_url,
        admin_token=admin_token,
    )
    return client.open_replay(replay)


def _prepare_control_api_stack(
    args: argparse.Namespace,
    *,
    replace_existing: bool = False,
) -> tuple[DockerComposeStack | NativeHanabiLiveStack, str, bool]:
    stack = _build_stack(args)
    existing_token = os.environ.get("HANABI_LIVE_ADMIN_TOKEN")
    if _stack_is_running(stack):
        if existing_token:
            return stack, existing_token, False
        if not replace_existing:
            raise RuntimeError(
                "Local Hanabi.live control API is already running; set "
                "HANABI_LIVE_ADMIN_TOKEN to that stack's admin token before reusing it."
            )
        _replace_existing_control_api_stack(stack)

    admin_token = secrets.token_urlsafe(32)
    prior_token = os.environ.get("HANABI_LIVE_ADMIN_TOKEN")
    prior_localhost_port = os.environ.get("HANABI_LIVE_LOCALHOST_PORT")
    prior_fork_localhost_port = os.environ.get("LOCALHOST_PORT")
    os.environ["HANABI_LIVE_ADMIN_TOKEN"] = admin_token
    os.environ["HANABI_LIVE_LOCALHOST_PORT"] = str(args.control_port)
    os.environ["LOCALHOST_PORT"] = str(args.control_port)
    try:
        try:
            stack.start()
        except KeyboardInterrupt:
            _stop_stack_after_interrupt(stack)
            raise
    finally:
        _restore_env_var("HANABI_LIVE_ADMIN_TOKEN", prior_token)
        _restore_env_var("HANABI_LIVE_LOCALHOST_PORT", prior_localhost_port)
        _restore_env_var("LOCALHOST_PORT", prior_fork_localhost_port)
    return stack, admin_token, True


def _replace_existing_control_api_stack(
    stack: DockerComposeStack | NativeHanabiLiveStack,
) -> None:
    print(
        "stopping existing local Hanabi.live stack before starting a fresh session...",
        file=sys.stderr,
    )
    stack.stop()
    if _stack_is_running(stack):
        raise RuntimeError(
            "Local Hanabi.live control API is still running after stop; "
            "stop it manually or set HANABI_LIVE_ADMIN_TOKEN to reuse it."
        )


def _build_stack(args: argparse.Namespace) -> DockerComposeStack | NativeHanabiLiveStack:
    if getattr(args, "runner", "compose") == "native":
        return NativeHanabiLiveStack(control_port=args.control_port)
    return DockerComposeStack(
        compose_file=Path(args.compose_file),
        control_port=args.control_port,
    )


def _stack_is_running(stack: DockerComposeStack | NativeHanabiLiveStack) -> bool:
    return bool(getattr(stack, "is_control_api_running", lambda: False)())


def _start_stack_create_game_and_maybe_tunnel(
    args: argparse.Namespace, payload: dict
) -> tuple[
    CreatedSingleGame,
    ResearchControlClient,
    RemoteJoinAccess | None,
    DockerComposeStack | NativeHanabiLiveStack,
    bool,
]:
    if not _has_remote_human(payload):
        created_game, control_client, stack, owns_stack = (
            _start_stack_and_create_single_game(args, payload)
        )
        return created_game, control_client, None, stack, owns_stack
    return _start_remote_human_setup(
        args,
        payload,
        session_kind="single_game",
        session_starter=_start_stack_and_create_single_game,
    )


def _start_stack_create_table_and_maybe_tunnel(
    args: argparse.Namespace, payload: dict
) -> tuple[
    CreatedPregameTable,
    ResearchControlClient,
    RemoteJoinAccess | None,
    DockerComposeStack | NativeHanabiLiveStack,
    bool,
]:
    if not _has_remote_human(payload):
        created_table, control_client, stack, owns_stack = (
            _start_stack_and_create_pregame_table(args, payload)
        )
        return created_table, control_client, None, stack, owns_stack
    return _start_remote_human_setup(
        args,
        payload,
        session_kind="pregame_table",
        session_starter=_start_stack_and_create_pregame_table,
    )


def _start_remote_human_setup(
    args: argparse.Namespace,
    payload: dict,
    *,
    session_kind: str,
    session_starter,
):
    state_dir = _remote_tunnel_state_dir(args)
    print(
        "cleaning stale localhost.run Remote Human Public Tunnel state...",
        flush=True,
    )
    cleaned = _cleanup_stale_remote_tunnels(state_dir)
    if cleaned:
        print(f"cleaned {cleaned} stale localhost.run tunnel process.", flush=True)

    tunnel = _build_remote_join_tunnel(args)
    print(
        f"starting {session_kind} setup: local stack, session creation, and "
        "localhost.run tunnel...",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=2) as executor:
        session_future = executor.submit(session_starter, args, payload)
        tunnel_future = executor.submit(_start_remote_join_access, tunnel)
        try:
            created_session, control_client, stack, owns_stack = session_future.result()
            remote_access = tunnel_future.result()
        except BaseException:
            _shutdown_remote_tunnel_future(tunnel_future, tunnel)
            raise

    print(f"created {session_kind}: {_created_session_id(created_session)}", flush=True)
    if session_kind == "pregame_table":
        print(
            f"current game index: {created_session.current_game_index}",
            flush=True,
        )
    _print_remote_setup_summary(created_session, payload, remote_access)
    if not args.no_browser:
        _open_local_human_links(created_session, payload)
    return created_session, control_client, remote_access, stack, owns_stack


def _shutdown_remote_tunnel_future(
    tunnel_future,
    tunnel: LocalhostRunTunnel,
) -> None:
    if tunnel_future.cancel():
        return
    tunnel.shutdown()
    try:
        remote_access = tunnel_future.result()
    except BaseException:
        return
    remote_access.shutdown()


def _cleanup_stale_remote_tunnels(state_dir: Path) -> int:
    cleanup = getattr(LocalhostRunTunnel, "cleanup_stale_owned_tunnels", None)
    if cleanup is None:
        return 0
    return cleanup(state_dir=state_dir)


def _build_remote_join_tunnel(args: argparse.Namespace) -> LocalhostRunTunnel:
    return LocalhostRunTunnel(
        local_ui_port=resolve_local_ui_port(),
        state_dir=_remote_tunnel_state_dir(args),
    )


def _remote_tunnel_state_dir(args: argparse.Namespace) -> Path:
    return Path(args.replay_dir).parent / "tunnels"


def _created_session_id(created_session: CreatedSingleGame | CreatedPregameTable) -> str:
    if isinstance(created_session, CreatedSingleGame):
        return created_session.game_id
    return created_session.table_id


def _stop_stack_after_interrupt(
    stack: DockerComposeStack | NativeHanabiLiveStack,
) -> None:
    print("interrupted; stopping local Hanabi.live stack...", file=sys.stderr)
    prior_sigint_handler = signal.getsignal(signal.SIGINT)
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        stack.stop()
    except Exception as exc:
        print(f"warning: failed to stop local Hanabi.live stack: {exc}", file=sys.stderr)
    finally:
        signal.signal(signal.SIGINT, prior_sigint_handler)


def _start_remote_join_access(
    tunnel: LocalhostRunTunnel | None = None,
) -> RemoteJoinAccess:
    if tunnel is None:
        tunnel = LocalhostRunTunnel(local_ui_port=resolve_local_ui_port())
    remote_access = RemoteJoinAccess(tunnel=tunnel)
    try:
        print(
            "starting localhost.run Remote Human Public Tunnel for remote human...",
            flush=True,
        )
        tunnel.start()
        if remote_access.public_base_url is not None:
            print(
                "localhost.run Remote Human Public Tunnel URL discovered: "
                f"{remote_access.public_base_url}",
                flush=True,
            )
            print(
                "verifying localhost.run Remote Human Public Tunnel reachability...",
                flush=True,
            )
        tunnel.verify()
    except BaseException:
        remote_access.shutdown()
        raise
    return remote_access


def _has_remote_human(payload: dict) -> bool:
    return any(
        player.get("type") == "human" and player.get("location") == "remote"
        for player in payload["roster_players"]
    )


def _has_bot_player(payload: dict) -> bool:
    return any(player.get("type") == "bot" for player in payload["roster_players"])


def _willflame_players(payload: dict) -> list[dict]:
    return [
        player
        for player in payload["roster_players"]
        if player.get("runtime", {}).get("kind") == "willflame"
    ]


def _mint_willflame_specs(
    control_client: ResearchControlClient,
    *,
    session_id: str,
    payload: dict,
) -> list[WillflameRuntimeSpec]:
    specs = []
    for player in _willflame_players(payload):
        join_session = control_client.create_bot_join_session(
            session_id,
            roster_player_id=player["roster_player_id"],
        )
        specs.append(
            WillflameRuntimeSpec(
                roster_player_id=player["roster_player_id"],
                runtime=copy.deepcopy(player["runtime"]),
                join_session=join_session,
            )
        )
    return specs


def _build_willflame_runtime(
    args: argparse.Namespace, *, replay_dir: Path
) -> NativeWillflameRuntime | DockerComposeWillflameRuntime:
    if getattr(args, "runner", "native") == "native":
        return NativeWillflameRuntime()
    return DockerComposeWillflameRuntime(
        compose_file=Path(args.compose_file),
        override_dir=replay_dir,
    )


def _wait_for_manual_single_game() -> None:
    print("human-only game is open; press Ctrl-C to stop the local stack.")
    while True:
        time.sleep(3600)


def _print_remote_setup_summary(
    created_game: CreatedSingleGame | CreatedPregameTable,
    payload: dict,
    remote_access: RemoteJoinAccess,
) -> None:
    print("Setup complete: remote human session ready", flush=True)
    print(f"Status: ready ({payload['mode']} {_created_session_id(created_game)})")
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
    if local_links:
        print("Local human links:", flush=True)
        for roster_player_id, join_link in local_links:
            print(f"join {roster_player_id}: {join_link}", flush=True)
    if remote_links:
        print("Remote human links:", flush=True)
        for roster_player_id, join_link in remote_links:
            print(f"join {roster_player_id}: {join_link}", flush=True)
            print(f"Remote Human URL: {join_link}", flush=True)


def _print_join_links(
    created_game: CreatedSingleGame | CreatedPregameTable,
    payload: dict,
    *,
    tunnel: RemoteJoinAccess | None,
    locations: set[str] | None = None,
) -> None:
    for roster_player_id, join_link in _join_link_rows(
        created_game,
        payload,
        tunnel=tunnel,
        locations=locations,
    ):
        print(f"join {roster_player_id}: {join_link}", flush=True)
        if tunnel is not None:
            print(f"Remote Human URL: {join_link}", flush=True)


def _join_link_rows(
    created_game: CreatedSingleGame | CreatedPregameTable,
    payload: dict,
    *,
    tunnel: RemoteJoinAccess | None,
    locations: set[str] | None = None,
) -> list[tuple[str, str]]:
    human_locations = {
        player["roster_player_id"]: player.get("location")
        for player in payload["roster_players"]
        if player.get("type") == "human"
    }
    rows = []
    for roster_player_id, join_link in sorted(created_game.join_links.items()):
        location = human_locations.get(roster_player_id)
        if location is None:
            continue
        if locations is not None and location not in locations:
            continue
        if location == "remote":
            if tunnel is None or tunnel.public_base_url is None:
                raise RuntimeError(
                    "remote human join links require a verified localhost.run "
                    "Remote Human Public Tunnel."
                )
            remote_link = _rewrite_join_link(join_link, tunnel.public_base_url)
            rows.append((roster_player_id, remote_link))
        else:
            rows.append((roster_player_id, join_link))
    return rows


def _open_local_human_links(
    created_game: CreatedSingleGame | CreatedPregameTable, payload: dict
) -> None:
    local_human_ids = {
        player["roster_player_id"]
        for player in payload["roster_players"]
        if player.get("type") == "human" and player.get("location") == "local"
    }
    for roster_player_id, join_link in sorted(created_game.join_links.items()):
        if roster_player_id in local_human_ids:
            webbrowser.open(join_link)


def _rewrite_join_link(join_link: str, public_base_url: str) -> str:
    local_parts = join_link.split("/join/", 1)
    if len(local_parts) != 2:
        raise RuntimeError("Roster-Player Join Link must contain /join/.")
    return f"{public_base_url.rstrip('/')}/join/{local_parts[1]}"


def _restore_env_var(name: str, prior_value: str | None) -> None:
    if prior_value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = prior_value


def _parse_set_override(raw_override: str) -> tuple[str, object]:
    if "=" not in raw_override:
        raise ConfigError("--set overrides must use dot.path=value syntax.")
    path, raw_value = raw_override.split("=", 1)
    return path, parse_override_value(raw_value)


def _parse_player_overrides(args: argparse.Namespace) -> dict[int, object]:
    overrides = {}
    for player_number in range(1, 7):
        raw_value = getattr(args, f"player{player_number}", None)
        if raw_value is not None:
            overrides[player_number - 1] = parse_player_override(raw_value)
    return overrides


def _has_explicit_seed_after_overrides(
    config: dict,
    *,
    named_overrides: dict[str, object],
    dot_path_overrides: list[tuple[str, object]],
) -> bool:
    config_after_overrides = copy.deepcopy(config)
    for path, value in named_overrides.items():
        if value is not None:
            apply_dot_path_override(config_after_overrides, path, value)
    for path, value in dot_path_overrides:
        apply_dot_path_override(config_after_overrides, path, value)

    raw_game = config_after_overrides.get("game")
    return isinstance(raw_game, dict) and raw_game.get("seed") is not None


if __name__ == "__main__":
    raise SystemExit(main())

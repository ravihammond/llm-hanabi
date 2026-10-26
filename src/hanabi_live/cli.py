"""Provide the command-line interface for reproducible Hanabi.live sessions."""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import os
import secrets
import sys
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from hanabi_live import timing
from hanabi_live.cli_arguments import (
    _attach_preset_actions,
    _build_parser,
    _normalize_argv,
    _resolve_play_options,
)
from hanabi_live.cli_cleanup import (
    _cleanup_play_session,
    _cleanup_play_session_with_shutdown_reporter,
    _stop_stack_after_setup_failure,
)
from hanabi_live.cli_links import (
    RemoteJoinAccess,
    _open_local_human_links,
    _print_join_links,
    _print_remote_next_steps,
    _print_remote_setup_summary,
)
from hanabi_live.cli_output import (
    _print_done,
    _print_key_value,
    _print_play_overview,
    _print_section,
    _setup_reporter_for_payload,
    _setup_update,
)
from hanabi_live.cli_roster import (
    _has_remote_human,
    _willflame_players,
)
from hanabi_live.cloudflare import CloudflareQuickTunnel, CloudflareTunnelError
from hanabi_live.config import (
    ConfigError,
    attach_layout,
)
from hanabi_live.control_api import (
    CreatedPregameTable,
    CreatedSingleGame,
    OpenedReplay,
    ResearchControlClient,
    UnifiedProtocolError,
    validate_unified_create_response,
)
from hanabi_live.pregame_table import run_pregame_table_acceptance_slice
from hanabi_live.replay import ReplayOpenError, load_saved_replay
from hanabi_live.single_game import (
    DEFAULT_BOT_ACTION_DELAY_SECONDS,
    run_persistent_single_game,
)
from hanabi_live.stack import DockerComposeStack
from hanabi_live.willflame import (
    DockerComposeWillflameRuntime,
    WillflameRuntimeSpec,
)

_REMOTE_JOIN_TUNNEL_ATTEMPTS = 3


def resolve_seeded_initial_layout(seed: int, *, num_players: int):
    """Resolve a Seeded Initial Layout, importing JAX/JAXMARL only when needed."""

    from hanabi_live.adapters.jaxmarl_layout import (
        resolve_seeded_initial_layout as resolve_layout,
    )

    return resolve_layout(seed, num_players=num_players)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the hanabi-live command."""

    parser = _build_parser()
    args = parser.parse_args(_normalize_argv(argv))
    try:
        if args.command == "build":
            return _run_build(args)
        if args.command == "play":
            return _run_play(args)
        if args.command == "profile":
            return _run_profile(args)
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
    except UnifiedProtocolError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    parser.print_help()
    return 2


@dataclass
class _PlaySession:
    """Resources shared by Single Game and Pregame Table orchestration."""

    created: CreatedSingleGame | CreatedPregameTable
    control_client: ResearchControlClient
    tunnel: RemoteJoinAccess | None
    stack: DockerComposeStack
    owns_stack: bool
    willflame_runtime: DockerComposeWillflameRuntime | None = None
    willflame_specs: list[WillflameRuntimeSpec] | None = None


def _run_play(args: argparse.Namespace) -> int:
    """Resolve a game, start its resources, and run its configured lifecycle."""
    resolved, seed_was_generated = _resolve_play_options(args)
    startup_stack = None if args.no_start_stack else _build_stack(args)
    _print_play_overview(resolved, seed_was_generated=seed_was_generated)
    payload = _play_layout_payload(resolved)
    _attach_preset_actions(args, payload)
    _write_play_artifact(args, payload)
    if startup_stack is not None:
        with _play_session(args, payload, startup_stack) as session:
            _show_session_ready(args, payload, session)
            _run_created_session(args, payload, session)
    return 0


def _play_layout_payload(resolved: dict) -> dict:
    """Keep an explicit layout or resolve it once from the configured Game Seed."""
    if "seeded_initial_layout" in resolved:
        return copy.deepcopy(resolved)
    layout = resolve_seeded_initial_layout(
        resolved["game"]["game_seed"],
        num_players=len(resolved["roster_players"]),
    )
    return attach_layout(resolved, layout)


def _write_play_artifact(args: argparse.Namespace, payload: dict) -> None:
    """Write the requested resolved startup artifact."""
    if not args.write_artifact:
        return
    artifact_path = Path(args.write_artifact)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _print_done("Wrote resolved play artifact", str(artifact_path))


def _start_play_session(args, payload, startup_stack) -> _PlaySession:
    """Start the authority, optional tunnel, and configured external bot services."""
    _print_section("Startup")
    starter = (
        _start_stack_create_game_and_maybe_tunnel
        if payload["mode"] == "single_game"
        else _start_stack_create_table_and_maybe_tunnel
    )
    with _setup_reporter_for_payload(payload):
        session = _PlaySession(*starter(args, payload, stack=startup_stack))
        session.willflame_runtime, session.willflame_specs = (
            _start_willflame_runtime_with_session_cleanup(
                args,
                control_client=session.control_client,
                session_id=_created_session_id(session.created),
                payload=payload,
                replay_dir=Path(args.replay_dir),
                tunnel=session.tunnel,
                stack=session.stack,
                owns_stack=session.owns_stack,
            )
        )
    return session


@contextlib.contextmanager
def _play_session(args, payload, startup_stack):
    """Release the resources of either live lifecycle when its runner exits."""
    session = _start_play_session(args, payload, startup_stack)
    interrupted = False
    try:
        yield session
    except KeyboardInterrupt:
        interrupted = True
        raise
    finally:
        cleanup = _cleanup_play_session
        options = {"interrupted": interrupted}
        if getattr(args, "profile", False):
            args._profile_cleanup_started = True
            cleanup = _cleanup_play_session_with_shutdown_reporter
            options = {}
        cleanup(
            tunnel=session.tunnel,
            willflame_runtime=session.willflame_runtime,
            stack=session.stack,
            owns_stack=session.owns_stack,
            **options,
        )


def _show_session_ready(args, payload, session: _PlaySession) -> None:
    """Present and open the same eligible local participant links."""
    if session.tunnel is not None:
        _print_remote_setup_summary(session.created, payload, session.tunnel)
    else:
        _print_section("Ready")
        if isinstance(session.created, CreatedPregameTable):
            _print_key_value(
                "current game index", str(session.created.current_game_index)
            )
        _print_join_links(session.created, payload, tunnel=None, locations={"local"})
        _print_remote_next_steps()
    if not args.no_browser:
        _open_local_human_links(session.created, payload)


def _run_created_session(args, payload, session: _PlaySession) -> None:
    """Run the selected lifecycle using the resources created for this session."""
    options = {"payload": payload, "replay_dir": Path(args.replay_dir)}
    if session.willflame_specs:
        options.update(
            willflame_runtime=session.willflame_runtime,
            willflame_specs=session.willflame_specs,
            willflame_runtime_started=True,
        )
    if isinstance(session.created, CreatedSingleGame):
        options.update(
            created_game=session.created,
            control_client=session.control_client,
            timeout_seconds=args.game_timeout,
            bot_action_delay_seconds=args.bot_action_delay,
        )
        if getattr(args, "profile", False):
            options["stop_after_ready"] = True
        run_persistent_single_game(**options)
        return
    options.update(
        created_table=session.created,
        games_to_complete=args.pregame_games,
        layout_resolver=resolve_seeded_initial_layout,
        layout_publisher=lambda layout_payload: (
            session.control_client.update_pregame_table_layout(
                session.created.table_id,
                layout_payload,
            )
        ),
    )
    manifest_path = run_pregame_table_acceptance_slice(**options)
    _print_done("manifest written", str(manifest_path))


def _run_profile(args: argparse.Namespace) -> int:
    """Measure one real Single Game startup and its normal teardown path."""

    stack = _build_stack(args)
    timing.enable(initial_state="stack-owned-lifecycle")
    exit_code = 0
    suppressed_output = io.StringIO()
    play_args = _profile_play_args(args)
    try:
        with (
            contextlib.redirect_stdout(suppressed_output),
            contextlib.redirect_stderr(suppressed_output),
        ):
            try:
                _run_play(play_args)
            except BaseException as exc:
                timing.fail("profile.lifecycle", exc)
                exit_code = _profile_failure_exit_code(exc)
                if play_args._stack_started and not play_args._profile_cleanup_started:
                    try:
                        with timing.span("shutdown.stack"):
                            stack.stop()
                    except BaseException:
                        pass
        timing.mark("process.exit")
        if timing.has_failed() and exit_code == 0:
            exit_code = 1
        report = timing.render()
    finally:
        timing.disable()
    print(report)
    return exit_code


def _profile_play_args(args: argparse.Namespace) -> argparse.Namespace:
    """Build ordinary play options for lifecycle profiling."""
    values = {
        "command": "play",
        "config": args.config,
        "mode": None,
        "anonymous": None,
        "seed": None,
        "game_index": None,
        "identity_display": None,
        "chat_enabled": None,
        "set_overrides": [],
        "write_artifact": None,
        "replay_dir": args.replay_dir,
        "pregame_games": 2,
        "compose_file": args.compose_file,
        "control_port": args.control_port,
        "no_start_stack": False,
        "no_browser": True,
        "game_timeout": None,
        "bot_action_delay": DEFAULT_BOT_ACTION_DELAY_SECONDS,
        "profile": True,
        "_stack_started": False,
        "_profile_cleanup_started": False,
    }
    values.update({f"player{player_number}": None for player_number in range(1, 7)})
    return argparse.Namespace(**values)


def _profile_failure_exit_code(error: BaseException) -> int:
    """Map a lifecycle failure to its normal command exit status."""
    if isinstance(error, KeyboardInterrupt):
        return 130
    if isinstance(error, ConfigError):
        return 2
    return 1


def _run_doctor() -> int:
    """Print the local stack diagnostics and return their exit status."""
    from hanabi_live.doctor import check_hanabi_live_stack, run_doctor

    result = run_doctor(stack_checker=check_hanabi_live_stack)
    for line in result.lines:
        print(line)
    return 0 if result.ok else 1


def _run_replay_open(args: argparse.Namespace) -> int:
    """Import a Saved Replay and open its local inspection URL."""
    replay = load_saved_replay(Path(args.path))
    opened = _start_stack_and_open_replay(args, replay)
    print(f"replay url: {opened.replay_url}")
    if not args.no_browser:
        webbrowser.open(opened.replay_url)
    return 0


def _run_build(args: argparse.Namespace) -> int:
    """Build the configured Hanabi.live stack."""
    stack = DockerComposeStack(compose_file=Path(args.compose_file))
    stack.build()
    return 0


def _start_stack_and_create_single_game(
    args: argparse.Namespace,
    payload: dict,
    *,
    stack: DockerComposeStack | None = None,
) -> tuple[
    CreatedSingleGame,
    ResearchControlClient,
    DockerComposeStack,
    bool,
]:
    """Start the authority and create one layout-injected Single Game."""
    stack, admin_token, owns_stack = _prepare_control_api_stack(
        args,
        replace_existing=True,
        stack=stack,
    )
    client = ResearchControlClient(
        base_url=stack.control_base_url,
        admin_token=admin_token,
    )
    _setup_update("session", "running", "creating")
    try:
        with timing.span("session.create"):
            created_game = client.create_single_game(payload)
        if payload.get("unified") is True:
            validate_unified_create_response(created_game)
    except BaseException:
        if owns_stack:
            _mark_profile_cleanup_started(args)
            _stop_stack_after_setup_failure(stack)
        raise
    _setup_update("session", "done", created_game.game_id)
    return created_game, client, stack, owns_stack


def _start_stack_and_create_pregame_table(
    args: argparse.Namespace,
    payload: dict,
    *,
    stack: DockerComposeStack | None = None,
) -> tuple[
    CreatedPregameTable,
    ResearchControlClient,
    DockerComposeStack,
    bool,
]:
    """Start the authority and allocate a Pregame Table."""
    stack, admin_token, owns_stack = _prepare_control_api_stack(
        args,
        replace_existing=True,
        stack=stack,
    )
    client = ResearchControlClient(
        base_url=stack.control_base_url,
        admin_token=admin_token,
    )
    _setup_update("session", "running", "creating")
    try:
        with timing.span("session.create"):
            created_table = client.create_pregame_table(payload)
    except BaseException:
        if owns_stack:
            _mark_profile_cleanup_started(args)
            _stop_stack_after_setup_failure(stack)
        raise
    _setup_update("session", "done", created_table.table_id)
    return created_table, client, stack, owns_stack


def _start_stack_and_open_replay(
    args: argparse.Namespace, replay: dict
) -> OpenedReplay:
    """Prepare the authority and import a Saved Replay."""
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
    stack: DockerComposeStack | None = None,
) -> tuple[DockerComposeStack, str, bool]:
    """Reuse or start the stack with its scoped control credentials."""
    if stack is None:
        stack = _build_stack(args)
    existing_token = os.environ.get("HANABI_LIVE_ADMIN_TOKEN")
    if not replace_existing and _stack_is_running(stack):
        if existing_token:
            _setup_update("stack", "done", f"reusing {stack.control_base_url}")
            return stack, existing_token, False
        else:
            raise RuntimeError(
                "Local Hanabi.live control API is already running; set "
                "HANABI_LIVE_ADMIN_TOKEN to that stack's admin token before reusing it."
            )

    admin_token = secrets.token_urlsafe(32)
    prior_token = os.environ.get("HANABI_LIVE_ADMIN_TOKEN")
    prior_localhost_port = os.environ.get("HANABI_LIVE_LOCALHOST_PORT")
    prior_fork_localhost_port = os.environ.get("LOCALHOST_PORT")
    os.environ["HANABI_LIVE_ADMIN_TOKEN"] = admin_token
    os.environ["HANABI_LIVE_LOCALHOST_PORT"] = str(args.control_port)
    os.environ["LOCALHOST_PORT"] = str(args.control_port)
    try:
        try:
            _setup_update("stack", "running", "starting local server")
            stack.start()
            if hasattr(args, "_stack_started"):
                args._stack_started = True
            _setup_update("stack", "done", stack.control_base_url)
        except BaseException:
            _setup_update("stack", "failed", "startup failed")
            raise
    finally:
        _restore_env_var("HANABI_LIVE_ADMIN_TOKEN", prior_token)
        _restore_env_var("HANABI_LIVE_LOCALHOST_PORT", prior_localhost_port)
        _restore_env_var("LOCALHOST_PORT", prior_fork_localhost_port)
    return stack, admin_token, True


def _build_stack(args: argparse.Namespace) -> DockerComposeStack:
    """Construct the stack described by the command options."""
    return DockerComposeStack(
        compose_file=Path(args.compose_file),
        control_port=args.control_port,
    )


def _stack_is_running(stack: DockerComposeStack) -> bool:
    """Check whether the stack already exposes its control API."""
    return bool(getattr(stack, "is_control_api_running", lambda: False)())


def _start_stack_create_game_and_maybe_tunnel(
    args: argparse.Namespace,
    payload: dict,
    *,
    stack: DockerComposeStack | None = None,
) -> tuple[
    CreatedSingleGame,
    ResearchControlClient,
    RemoteJoinAccess | None,
    DockerComposeStack,
    bool,
]:
    """Create a Single Game with remote access when required."""
    if not _has_remote_human(payload):
        created_game, control_client, stack, owns_stack = (
            _start_stack_and_create_single_game(args, payload, stack=stack)
        )
        return created_game, control_client, None, stack, owns_stack
    return _start_remote_human_setup(
        args,
        payload,
        session_starter=_start_stack_and_create_single_game,
        stack=stack,
    )


def _start_stack_create_table_and_maybe_tunnel(
    args: argparse.Namespace,
    payload: dict,
    *,
    stack: DockerComposeStack | None = None,
) -> tuple[
    CreatedPregameTable,
    ResearchControlClient,
    RemoteJoinAccess | None,
    DockerComposeStack,
    bool,
]:
    """Create a Pregame Table with remote access when required."""
    if not _has_remote_human(payload):
        created_table, control_client, stack, owns_stack = (
            _start_stack_and_create_pregame_table(args, payload, stack=stack)
        )
        return created_table, control_client, None, stack, owns_stack
    return _start_remote_human_setup(
        args,
        payload,
        session_starter=_start_stack_and_create_pregame_table,
        stack=stack,
    )


def _start_remote_human_setup(
    args: argparse.Namespace,
    payload: dict,
    *,
    session_starter,
    stack: DockerComposeStack | None = None,
):
    """Create the session before verifying its remote participant route."""
    tunnel = _build_remote_join_tunnel(args)
    created_session, control_client, stack, owns_stack = session_starter(
        args,
        payload,
        stack=stack,
    )
    try:
        remote_access = _start_remote_join_access(tunnel)
    except BaseException:
        if owns_stack:
            _mark_profile_cleanup_started(args)
            _stop_stack_after_setup_failure(stack)
        raise

    return created_session, control_client, remote_access, stack, owns_stack


def _build_remote_join_tunnel(
    args: argparse.Namespace | None = None,
) -> CloudflareQuickTunnel:
    """Construct the tunnel for the selected compose configuration."""
    compose_file = Path(getattr(args, "compose_file", "docker-compose.hanabi-live.yml"))
    return CloudflareQuickTunnel(compose_file=compose_file)


def _created_session_id(
    created_session: CreatedSingleGame | CreatedPregameTable,
) -> str:
    """Return the control API identity of either live session kind."""
    if isinstance(created_session, CreatedSingleGame):
        return created_session.game_id
    return created_session.table_id


def _mark_profile_cleanup_started(args: argparse.Namespace) -> None:
    """Record that an in-profile failure path already owns stack cleanup."""

    if getattr(args, "profile", False):
        args._profile_cleanup_started = True


def _start_remote_join_access(
    tunnel: CloudflareQuickTunnel | None = None,
) -> RemoteJoinAccess:
    """Start and verify the configured remote participant tunnel."""
    last_error: CloudflareTunnelError | None = None
    for attempt_index in range(_REMOTE_JOIN_TUNNEL_ATTEMPTS):
        remote_access = _start_remote_join_tunnel(tunnel)
        try:
            _verify_remote_join_access(
                remote_access,
                final_attempt=attempt_index == _REMOTE_JOIN_TUNNEL_ATTEMPTS - 1,
            )
            return remote_access
        except CloudflareTunnelError as exc:
            last_error = exc
            if attempt_index == _REMOTE_JOIN_TUNNEL_ATTEMPTS - 1:
                raise
            continue
    assert last_error is not None
    raise last_error


def _start_remote_join_tunnel(
    tunnel: CloudflareQuickTunnel | None = None,
) -> RemoteJoinAccess:
    """Start a tunnel and report its discovered public address."""
    if tunnel is None:
        tunnel = _build_remote_join_tunnel()
    remote_access = RemoteJoinAccess(tunnel=tunnel)
    try:
        _setup_update("tunnel", "running", "waiting for Cloudflare")
        tunnel.start()
        if remote_access.public_base_url is not None:
            _setup_update(
                "tunnel",
                "done",
                "URL discovered",
            )
    except BaseException:
        _setup_update("tunnel", "failed", "not available")
        remote_access.shutdown()
        raise
    return remote_access


def _verify_remote_join_access(
    remote_access: RemoteJoinAccess,
    *,
    final_attempt: bool = True,
) -> None:
    """Verify the public participant route and release failed resources."""
    try:
        _setup_update("verify_tunnel", "running", "checking HTTP/WebSocket")
        remote_access.tunnel.verify()
        _setup_update("verify_tunnel", "done", "reachable")
    except CloudflareTunnelError:
        if final_attempt:
            _setup_update("verify_tunnel", "failed", "not reachable")
        else:
            _setup_update("verify_tunnel", "running", "retrying fresh URL")
        remote_access.shutdown()
        raise
    except BaseException:
        _setup_update("verify_tunnel", "failed", "not reachable")
        remote_access.shutdown()
        raise


def _mint_willflame_specs(
    control_client: ResearchControlClient,
    *,
    session_id: str,
    payload: dict,
) -> list[WillflameRuntimeSpec]:
    """Allocate session credentials for each configured Willflame player."""
    with timing.span("willflame.create_join_sessions"):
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


def _start_willflame_runtime_for_session(
    args: argparse.Namespace,
    *,
    control_client: ResearchControlClient,
    session_id: str,
    payload: dict,
    replay_dir: Path,
) -> tuple[DockerComposeWillflameRuntime | None, list[WillflameRuntimeSpec]]:
    """Launch the configured Willflame services with their join credentials."""
    if not _willflame_players(payload):
        return None, []
    runtime = None
    try:
        _setup_update("willflame", "running", "minting join sessions")
        specs = _mint_willflame_specs(
            control_client,
            session_id=session_id,
            payload=payload,
        )
        if not specs:
            _setup_update("willflame", "done", "no services")
            return None, []
        runtime = _build_willflame_runtime(
            args,
            replay_dir=replay_dir,
            admin_token=_control_client_admin_token(control_client),
        )
        _setup_update("willflame", "running", "starting services")
        runtime.start(specs)
        runtime.assert_healthy()
        _setup_update(
            "willflame",
            "done",
            _willflame_services_detail(len(specs)),
        )
        return runtime, specs
    except BaseException:
        _setup_update("willflame", "failed", "startup failed")
        if runtime is not None:
            runtime.shutdown()
        raise


def _start_willflame_runtime_with_session_cleanup(
    args: argparse.Namespace,
    *,
    control_client: ResearchControlClient,
    session_id: str,
    payload: dict,
    replay_dir: Path,
    tunnel: RemoteJoinAccess | None,
    stack: DockerComposeStack,
    owns_stack: bool,
) -> tuple[DockerComposeWillflameRuntime | None, list[WillflameRuntimeSpec]]:
    """Start Willflame or release every already-started session resource."""

    try:
        return _start_willflame_runtime_for_session(
            args,
            control_client=control_client,
            session_id=session_id,
            payload=payload,
            replay_dir=replay_dir,
        )
    except BaseException:
        _mark_profile_cleanup_started(args)
        _cleanup_play_session(
            tunnel=tunnel,
            stack=stack,
            interrupted=False,
            owns_stack=owns_stack,
        )
        raise


def _control_client_admin_token(control_client: ResearchControlClient) -> str | None:
    """Read the control credential needed by compose-managed services."""
    token = getattr(control_client, "admin_token", None)
    if token is None:
        return None
    return str(token)


def _willflame_services_detail(count: int) -> str:
    """Format the number of configured Willflame services."""
    if count == 1:
        return "1 service"
    return f"{count} services"


def _build_willflame_runtime(
    args: argparse.Namespace, *, replay_dir: Path, admin_token: str | None = None
) -> DockerComposeWillflameRuntime:
    """Configure the external Willflame service owner."""
    runtime = DockerComposeWillflameRuntime(
        compose_file=Path(args.compose_file),
        override_dir=replay_dir,
    )
    compose_environment = _willflame_compose_environment(args, admin_token=admin_token)
    if compose_environment and hasattr(runtime, "compose_environment"):
        runtime.compose_environment = compose_environment
    return runtime


def _willflame_compose_environment(
    args: argparse.Namespace, *, admin_token: str | None
) -> dict[str, str]:
    """Return the command-specific environment for bot services."""
    if admin_token is None:
        return {}
    control_port = str(args.control_port)
    return {
        "HANABI_LIVE_ADMIN_TOKEN": admin_token,
        "HANABI_LIVE_LOCALHOST_PORT": control_port,
        "LOCALHOST_PORT": control_port,
    }


def _restore_env_var(name: str, prior_value: str | None) -> None:
    """Restore an environment variable after scoped process setup."""
    if prior_value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = prior_value

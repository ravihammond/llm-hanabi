from __future__ import annotations

import os
import re
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Protocol

import yaml

from hanabi_live import timing
from hanabi_live.bot_protocol import BotFailureError
from hanabi_live.compose_progress import (
    ComposeProgressEvent,
    ComposeProgressSpanRecorder,
    ComposeRunner,
    is_compose_service_container,
    run_compose_streaming,
)
from hanabi_live.control_api import CreatedBotJoinSession

WILLFLAME_CONVENTION_TO_NATIVE = {
    "h-group": "HGroup",
    "ref-sieve": "RefSieve",
    "playful-sieve": "PlayfulSieve",
}
DEFAULT_COMPOSE_WILLFLAME_SERVER_URL = "http://hanabi-live-server"


class WillflameRuntime(Protocol):
    """Runtime interface for live Willflame client processes."""

    def start(self, specs: list["WillflameRuntimeSpec"]) -> None:
        """Start every configured Willflame Roster Player.

        Args:
            specs: Ordered roster-player specifications to launch.
        """  # Implementations supply this runtime operation.

    def assert_healthy(self) -> None:
        """Raise if any Willflame process has failed."""  # Implementations supply this runtime operation.

    def shutdown(self) -> None:
        """Stop all Willflame processes owned by this runtime."""  # Implementations supply this runtime operation.


@dataclass(frozen=True)
class WillflameRuntimeSpec:
    """Launch inputs for one live Willflame Roster Player."""

    roster_player_id: str
    runtime: Mapping[str, Any]
    join_session: CreatedBotJoinSession


CommandRunner = Callable[[list[str]], subprocess.CompletedProcess]


def _run_quiet(command: list[str]) -> subprocess.CompletedProcess:
    """Run a command while capturing both output streams.

    Args:
        command: Executable and ordered command arguments.

    Returns:
        Completed process containing the captured text output.
    """

    # Capture diagnostics for callers to classify without printing subprocess output.
    return subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


@dataclass
class DockerComposeWillflameRuntime:
    """Run live Willflame clients through generated Docker Compose services."""

    compose_file: Path
    env_file: Path = Path("configs/hanabi_live/hanabi-live.local.env")
    override_dir: Path = Path("runs/hanabi-live")
    command_runner: CommandRunner = _run_quiet
    compose_runner: ComposeRunner = run_compose_streaming
    compose_server_url: str = DEFAULT_COMPOSE_WILLFLAME_SERVER_URL
    compose_environment: Mapping[str, str] = field(default_factory=dict)
    _override_file: Path | None = field(default=None, init=False)
    _services: list[str] = field(default_factory=list, init=False)
    _service_to_roster_player_id: dict[str, str] = field(
        default_factory=dict,
        init=False,
    )

    def start(self, specs: list[WillflameRuntimeSpec]) -> None:
        """Write the session override and start only Willflame services.

        Args:
            specs: Ordered roster-player specifications for this session.
        """

        # Prepare the exact session services before constructing their Compose command.
        if not specs:
            return
        self._write_session_override(specs)

        command = [
            "docker",
            "compose",
            "--progress",
            "json",
            "--env-file",
            str(self.env_file),
            "-f",
            str(self.compose_file),
            "-f",
            str(self._override_file),
            "up",
            "-d",
            *self._services,
        ]
        # Keep environment overrides scoped to Compose, with failure reporting
        # and the completion marker inside their original timing boundaries.
        progress_recorder = ComposeProgressSpanRecorder(
            parent_name="willflame.compose_up",
            span_name_for_working=lambda event: _willflame_compose_span_name(
                event,
                service_to_roster_player_id=self._service_to_roster_player_id,
            ),
        )
        with timing.span("willflame.compose_up"):
            with _temporary_environment(self.compose_environment):
                completed = self.compose_runner(
                    command,
                    on_event=progress_recorder.observe,
                )
            if completed.returncode != 0:
                combined_excerpt = _completed_process_output(completed)
                stderr_excerpt = _completed_text(completed.stderr)
                raise BotFailureError(
                    f"Willflame Compose startup failed: {combined_excerpt}",
                    report={
                        "failure_type": "willflame_compose_startup_failure",
                        "services": self._services,
                        "command": command,
                        "stdout_excerpt": _completed_text(completed.stdout),
                        "stderr_excerpt": stderr_excerpt or combined_excerpt,
                    },
                )
        timing.mark("willflame.compose_started")

    def _write_session_override(self, specs: list[WillflameRuntimeSpec]) -> None:
        """Record session service identities and write their Compose override.

        Args:
            specs: Nonempty ordered roster-player specifications for this session.
        """
        # Retain roster order in service names and the generated client commands.
        self.override_dir.mkdir(parents=True, exist_ok=True)
        self._service_to_roster_player_id = {
            _service_name(spec.roster_player_id): spec.roster_player_id
            for spec in specs
        }
        self._services = list(self._service_to_roster_player_id)
        self._override_file = self.override_dir / (
            f"willflame-{_safe_name(specs[0].join_session.game_id)}.compose.yml"
        )

        # Write the same YAML before starting any service or opening a timing span.
        self._override_file.write_text(
            yaml.safe_dump(
                {
                    "services": {
                        service: {
                            "extends": {
                                "file": str(self.compose_file.resolve()),
                                "service": "willflame-runtime",
                            },
                            "profiles": [],
                            "command": _willflame_client_args(
                                spec,
                                server_url=self.compose_server_url,
                            ),
                        }
                        for service, spec in zip(self._services, specs, strict=True)
                    }
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )

    def assert_healthy(self) -> None:
        """Raise if any generated Compose Willflame service has exited."""

        # Skip absent sessions before checking the generated services.

        if self._override_file is None or not self._services:
            return
        with timing.span("willflame.check_healthy"):
            self._assert_healthy()

    def _assert_healthy(self) -> None:
        """Raise with process diagnostics if any session service has exited."""

        # Inspect only this session’s services and retain command failures separately from crashes.
        command = [
            *self._compose_base_command(),
            "ps",
            "--status",
            "exited",
            "-q",
            *self._services,
        ]
        completed = self._run_compose_command(command)
        if completed.returncode != 0:
            output = _completed_process_output(completed)
            raise BotFailureError(
                f"Willflame Compose health check failed: {output}",
                report={
                    "failure_type": "willflame_compose_health_check_failure",
                    "services": self._services,
                    "command": command,
                    "stdout_excerpt": _completed_text(completed.stdout),
                    "stderr_excerpt": _completed_text(completed.stderr),
                },
            )
        exited_containers = [
            line.strip()
            for line in _completed_text(completed.stdout).splitlines()
            if line.strip()
        ]
        if exited_containers:
            raise BotFailureError(
                "Willflame Compose service exited.",
                report={
                    "failure_type": "willflame_compose_process_crash",
                    "services": self._services,
                    "command": command,
                    "exited_containers": exited_containers,
                    "stderr_excerpt": _completed_text(completed.stderr),
                },
            )

    def shutdown(self) -> None:
        """Stop generated Willflame services without tearing down the base stack."""

        # Stop and remove only session-owned services, then report either command failure.

        if self._override_file is None or not self._services:
            return
        with timing.span("shutdown.willflame"):
            services = list(self._services)
            base_command = self._compose_progress_base_command()
            stop_command = [*base_command, "stop", *services]
            stop_completed = self._run_streamed_shutdown_command(
                aggregate_name="willflame.compose_stop",
                command=stop_command,
                working_text="Stopping",
                operation="stop",
            )
            remove_command = [*base_command, "rm", "-f", *services]
            remove_completed = self._run_streamed_shutdown_command(
                aggregate_name="willflame.compose_rm",
                command=remove_command,
                working_text="Removing",
                operation="remove",
            )
            if remove_completed.returncode == 0:
                self._services = []
                self._service_to_roster_player_id = {}

            failed_commands = [
                _failed_shutdown_command_report(
                    operation=operation,
                    command=command,
                    completed=completed,
                )
                for operation, command, completed in (
                    ("stop", stop_command, stop_completed),
                    ("rm", remove_command, remove_completed),
                )
                if completed.returncode != 0
            ]
            if failed_commands:
                failure_summary = "; ".join(
                    f"{failure['operation']}: {failure['stderr_excerpt']}"
                    for failure in failed_commands
                )
                raise BotFailureError(
                    f"Willflame Compose shutdown failed: {failure_summary}",
                    report={
                        "failure_type": "willflame_compose_shutdown_failure",
                        "services": services,
                        "failed_commands": failed_commands,
                    },
                )

    def _compose_base_command(self) -> list[str]:
        """Build the Compose command prefix for the active session.

        Returns:
            Compose arguments selecting the environment and both configuration files.
        """

        # Reuse the same project configuration for health checks and service operations.
        return [
            "docker",
            "compose",
            "--env-file",
            str(self.env_file),
            "-f",
            str(self.compose_file),
            "-f",
            str(self._override_file),
        ]

    def _compose_progress_base_command(self) -> list[str]:
        # Compose progress is a global option, before project/file options.
        """Build the Compose command prefix with structured progress enabled.

        Returns:
            Compose arguments selecting JSON progress and the active configuration.
        """

        # Compose progress is a global option, before project/file options.
        return [
            "docker",
            "compose",
            "--progress",
            "json",
            "--env-file",
            str(self.env_file),
            "-f",
            str(self.compose_file),
            "-f",
            str(self._override_file),
        ]

    def _run_streamed_shutdown_command(
        self,
        *,
        aggregate_name: str,
        command: list[str],
        working_text: str,
        operation: str,
    ) -> subprocess.CompletedProcess:
        """Run one shutdown command and record supported resource spans.

        Args:
            aggregate_name: Parent timing span for this shutdown command.
            command: Executable and ordered command arguments.
            working_text: Compose progress text indicating the operation has started.
            operation: Operation label used in each roster player’s timing span.

        Returns:
            Completed process returned by the streaming Compose runner.
        """

        # Associate matching container progress events with their roster-player timing spans.

        recorder = ComposeProgressSpanRecorder(
            parent_name=aggregate_name,
            span_name_for_working=lambda event: _willflame_shutdown_span_name(
                event,
                service_to_roster_player_id=self._service_to_roster_player_id,
                working_text=working_text,
                operation=operation,
            ),
            terminal_statuses={"Done", "Warning", "Error"},
        )
        with timing.span(aggregate_name):
            with _temporary_environment(self.compose_environment):
                return self.compose_runner(
                    command,
                    on_event=recorder.observe,
                )

    def _run_compose_command(self, command: list[str]) -> subprocess.CompletedProcess:
        """Run a Compose command with the session environment overrides.

        Args:
            command: Executable and ordered command arguments.

        Returns:
            Completed process returned by the configured command runner.
        """

        # Restore the surrounding process environment after the command completes.
        with _temporary_environment(self.compose_environment):
            return self.command_runner(command)


def _willflame_compose_span_name(
    event: ComposeProgressEvent,
    *,
    service_to_roster_player_id: Mapping[str, str],
) -> str | None:
    """Map supported Compose startup events to timing span names.

    Args:
        event: Structured progress event emitted by Compose.
        service_to_roster_player_id: Session service names mapped to roster-player identifiers.

    Returns:
        The matching startup span name, or None for an unrelated event.
    """

    # Recognize shared image and dependency waits before matching player containers.
    if event.resource_id.startswith("Image ") and event.text == "Pulling":
        return "willflame.compose.image_pull"
    if (
        is_compose_service_container(event.resource_id, "hanabi-live-db")
        and event.text == "Waiting"
    ):
        return "willflame.compose.db_wait_healthy"
    if (
        is_compose_service_container(event.resource_id, "hanabi-live-server")
        and event.text == "Waiting"
    ):
        return "willflame.compose.server_wait_healthy"

    operation = {
        "Creating": "create",
        "Starting": "start",
    }.get(event.text)
    if operation is None:
        return None
    for service_name, roster_player_id in service_to_roster_player_id.items():
        if is_compose_service_container(event.resource_id, service_name):
            return f"willflame.{roster_player_id}.{operation}"
    return None


def _willflame_shutdown_span_name(
    event: ComposeProgressEvent,
    *,
    service_to_roster_player_id: Mapping[str, str],
    working_text: str,
    operation: str,
) -> str | None:
    """Map a matching player-container shutdown event to its timing span.

    Args:
        event: Structured progress event emitted by Compose.
        service_to_roster_player_id: Session service names mapped to roster-player identifiers.
        working_text: Progress text for the shutdown operation being tracked.
        operation: Shutdown operation label included in the span name.

    Returns:
        The matching shutdown span name, or None for an unrelated event.
    """

    # Require the expected operation text before matching a session container.
    if event.text != working_text:
        return None
    for service_name, roster_player_id in service_to_roster_player_id.items():
        if is_compose_service_container(event.resource_id, service_name):
            return f"willflame.{roster_player_id}.{operation}"
    return None


def _willflame_client_args(
    spec: WillflameRuntimeSpec, *, server_url: str
) -> list[str]:
    """Build native Willflame client arguments for one roster player.

    Args:
        spec: Player runtime configuration and join-session credentials.
        server_url: Server endpoint reachable from the Compose service.

    Returns:
        Ordered client arguments including the convention-specific level when required.
    """

    # Translate the configured convention and add a level only for HGroup clients.
    convention = WILLFLAME_CONVENTION_TO_NATIVE[str(spec.runtime["convention"])]
    args = [
        f"server_url={server_url}",
        f"join_credential={spec.join_session.join_credential}",
        f"convention={convention}",
    ]
    if convention == "HGroup":
        args.append(f"level={int(spec.runtime['level'])}")
    return args


def _service_name(roster_player_id: str) -> str:
    """Build the Compose service name for a roster player.

    Args:
        roster_player_id: Session roster-player identifier.

    Returns:
        The prefixed, normalized service name.
    """

    # Keep generated services in the Willflame namespace.
    return f"willflame-{_safe_name(roster_player_id)}"


def _safe_name(value: str) -> str:
    """Normalize an identifier for generated file and service names.

    Args:
        value: Identifier to normalize.

    Returns:
        Lowercase alphanumeric words separated by single hyphens.
    """

    # Collapse unsupported characters and trim boundary separators.
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def _completed_text(value: object) -> str:
    """Normalize captured subprocess output to stripped text.

    Args:
        value: Captured text, bytes, or an absent output value.

    Returns:
        Decoded and stripped output, with an empty string for absent content.
    """

    # Decode byte output tolerantly so diagnostics remain reportable after failures.
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip()
    return str(value or "").strip()


def _completed_process_output(completed: subprocess.CompletedProcess) -> str:
    """Combine available subprocess output into a diagnostic excerpt.

    Args:
        completed: Completed process whose output will be reported.

    Returns:
        Joined nonempty output streams, or a fallback when neither contains text.
    """

    # Retain stdout before stderr while omitting empty stream fragments.
    return "\n".join(
        part
        for part in (
            _completed_text(completed.stdout),
            _completed_text(completed.stderr),
        )
        if part
    ) or "no command output"


def _failed_shutdown_command_report(
    *,
    operation: str,
    command: list[str],
    completed: subprocess.CompletedProcess,
) -> dict[str, object]:
    """Describe a failed shutdown command for the structured error report.

    Args:
        operation: Shutdown operation that failed.
        command: Executable and ordered command arguments.
        completed: Failed process result with captured output.

    Returns:
        Operation metadata, exit status, and output excerpts.
    """

    # Use combined output when stderr alone cannot explain the command failure.
    combined_excerpt = _completed_process_output(completed)
    stderr_excerpt = _completed_text(completed.stderr)
    return {
        "operation": operation,
        "command": command,
        "returncode": completed.returncode,
        "stdout_excerpt": _completed_text(completed.stdout),
        "stderr_excerpt": stderr_excerpt or combined_excerpt,
    }


@contextmanager
def _temporary_environment(environment: Mapping[str, str]) -> Iterator[None]:
    """Temporarily apply environment overrides and restore prior values.

    Args:
        environment: Environment variables to override inside the context.

    Yields:
        Control while the requested environment overrides are active.
    """

    # Remember absent values as well as existing values so cleanup restores both cases.
    if not environment:
        yield
        return
    prior = {key: os.environ.get(key) for key in environment}
    os.environ.update(environment)
    try:
        yield
    finally:
        for key, value in prior.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

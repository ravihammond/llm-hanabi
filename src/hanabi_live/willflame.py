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
        """Start every configured Willflame Roster Player."""

    def assert_healthy(self) -> None:
        """Raise if any Willflame process has failed."""

    def shutdown(self) -> None:
        """Stop all Willflame processes owned by this runtime."""


@dataclass(frozen=True)
class WillflameRuntimeSpec:
    """Launch inputs for one live Willflame Roster Player."""

    roster_player_id: str
    runtime: Mapping[str, Any]
    join_session: CreatedBotJoinSession


CommandRunner = Callable[[list[str]], subprocess.CompletedProcess]


def _run_quiet(command: list[str]) -> subprocess.CompletedProcess:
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
    override_dir: Path = Path("artifacts/hanabi-live")
    command_runner: CommandRunner = _run_quiet
    compose_runner: ComposeRunner = run_compose_streaming
    compose_server_url: str = DEFAULT_COMPOSE_WILLFLAME_SERVER_URL
    compose_environment: Mapping[str, str] = field(default_factory=dict)
    _override_file: Path | None = field(default=None, init=False)
    _services: list[str] = field(default_factory=list, init=False)

    def start(self, specs: list[WillflameRuntimeSpec]) -> None:
        """Write the session override and start only Willflame services."""

        if not specs:
            return
        self.override_dir.mkdir(parents=True, exist_ok=True)
        service_to_roster = {
            _service_name(spec.roster_player_id): spec.roster_player_id
            for spec in specs
        }
        self._services = list(service_to_roster)
        self._override_file = self.override_dir / (
            f"willflame-{_safe_name(specs[0].join_session.game_id)}.compose.yml"
        )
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
        progress_recorder = ComposeProgressSpanRecorder(
            parent_name="willflame.compose_up",
            span_name_for_working=lambda event: _willflame_compose_span_name(
                event,
                service_to_roster=service_to_roster,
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

    def assert_healthy(self) -> None:
        """Raise if any generated Compose Willflame service has exited."""

        if self._override_file is None or not self._services:
            return
        with timing.span("willflame.check_healthy"):
            self._assert_healthy()

    def _assert_healthy(self) -> None:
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

        if self._override_file is None or not self._services:
            return
        with timing.span("shutdown.willflame"):
            base_command = self._compose_base_command()
            self._run_compose_command([*base_command, "stop", *self._services])
            self._run_compose_command([*base_command, "rm", "-f", *self._services])
            self._services = []

    def _compose_base_command(self) -> list[str]:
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

    def _run_compose_command(self, command: list[str]) -> subprocess.CompletedProcess:
        with _temporary_environment(self.compose_environment):
            return self.command_runner(command)


def _willflame_compose_span_name(
    event: ComposeProgressEvent,
    *,
    service_to_roster: Mapping[str, str],
) -> str | None:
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
    for service_name, roster_player_id in service_to_roster.items():
        if is_compose_service_container(event.resource_id, service_name):
            return f"willflame.{roster_player_id}.{operation}"
    return None


def _willflame_client_args(
    spec: WillflameRuntimeSpec, *, server_url: str
) -> list[str]:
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
    return f"willflame-{_safe_name(roster_player_id)}"


def _safe_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def _completed_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip()
    return str(value or "").strip()


def _completed_process_output(completed: subprocess.CompletedProcess) -> str:
    return "\n".join(
        part
        for part in (
            _completed_text(completed.stdout),
            _completed_text(completed.stderr),
        )
        if part
    ) or "no command output"


@contextmanager
def _temporary_environment(environment: Mapping[str, str]) -> Iterator[None]:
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

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

import yaml

from hanabi_live.bot_protocol import BotFailureError
from hanabi_live.control_api import CreatedBotJoinSession

WILLFLAME_CONVENTION_TO_NATIVE = {
    "h-group": "HGroup",
    "ref-sieve": "RefSieve",
    "playful-sieve": "PlayfulSieve",
}
DEFAULT_WILLFLAME_CLIENT_ENTRY = Path("src/hanabi_live/willflame_client.ts")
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


@dataclass
class _ManagedProcess:
    roster_player_id: str
    command: list[str]
    cwd: Path
    process: Any


PopenFactory = Callable[..., Any]
CommandRunner = Callable[[list[str]], subprocess.CompletedProcess]


@dataclass
class NativeWillflameRuntime:
    """Run live Willflame clients as host-side Node subprocesses."""

    server_url: str | None = None
    client_entry: Path = DEFAULT_WILLFLAME_CLIENT_ENTRY
    cwd: Path = field(default_factory=Path.cwd)
    popen: PopenFactory = subprocess.Popen
    shutdown_timeout_seconds: float = 5.0
    _processes: list[_ManagedProcess] = field(default_factory=list, init=False)

    def start(self, specs: list[WillflameRuntimeSpec]) -> None:
        """Start one native client process for each Willflame Roster Player."""

        for spec in specs:
            command = [
                "node",
                "--experimental-strip-types",
                str(self.client_entry),
                *_willflame_client_args(
                    spec,
                    server_url=self.server_url or spec.join_session.server_url,
                ),
            ]
            try:
                process = self.popen(
                    command,
                    cwd=self.cwd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            except OSError as exc:
                raise BotFailureError(
                    f"Willflame {spec.roster_player_id} startup failed: {exc}",
                    report={
                        "failure_type": "willflame_startup_failure",
                        "roster_player_id": spec.roster_player_id,
                        "command": command,
                        "cwd": str(self.cwd),
                        "message": str(exc),
                    },
                ) from exc
            self._processes.append(
                _ManagedProcess(
                    roster_player_id=spec.roster_player_id,
                    command=command,
                    cwd=self.cwd,
                    process=process,
                )
            )
        self.assert_healthy()

    def assert_healthy(self) -> None:
        """Raise if any native Willflame process has exited."""

        for managed in self._processes:
            exit_code = managed.process.poll()
            if exit_code is None:
                continue
            raise BotFailureError(
                f"Willflame {managed.roster_player_id} exited with code {exit_code}.",
                report={
                    "failure_type": "willflame_process_crash",
                    "roster_player_id": managed.roster_player_id,
                    "command": managed.command,
                    "cwd": str(managed.cwd),
                    "exit_code": exit_code,
                    "stdout_excerpt": _stream_excerpt(managed.process.stdout),
                    "stderr_excerpt": _stream_excerpt(managed.process.stderr),
                },
            )

    def shutdown(self) -> None:
        """Terminate native Willflame subprocesses."""

        for managed in self._processes:
            process = managed.process
            if process.poll() is not None:
                continue
            process.terminate()
            try:
                process.wait(timeout=self.shutdown_timeout_seconds)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=self.shutdown_timeout_seconds)


@dataclass
class DockerComposeWillflameRuntime:
    """Run live Willflame clients through generated Docker Compose services."""

    compose_file: Path
    env_file: Path = Path("configs/hanabi_live/hanabi-live.local.env")
    override_dir: Path = Path("artifacts/hanabi-live")
    command_runner: CommandRunner = subprocess.run
    compose_server_url: str = DEFAULT_COMPOSE_WILLFLAME_SERVER_URL
    _override_file: Path | None = field(default=None, init=False)
    _services: list[str] = field(default_factory=list, init=False)

    def start(self, specs: list[WillflameRuntimeSpec]) -> None:
        """Write the session override and start only Willflame services."""

        if not specs:
            return
        self.override_dir.mkdir(parents=True, exist_ok=True)
        self._services = [_service_name(spec.roster_player_id) for spec in specs]
        self._override_file = self.override_dir / (
            f"willflame-{_safe_name(specs[0].join_session.game_id)}.compose.yml"
        )
        self._override_file.write_text(
            yaml.safe_dump(
                {
                    "services": {
                        service: {
                            "extends": {"service": "willflame-runtime"},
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
        completed = self.command_runner(command)
        if completed.returncode != 0:
            raise BotFailureError(
                "Willflame Compose startup failed.",
                report={
                    "failure_type": "willflame_compose_startup_failure",
                    "services": self._services,
                    "command": command,
                    "stderr_excerpt": _completed_text(completed.stderr),
                },
            )

    def assert_healthy(self) -> None:
        """Raise if any generated Compose Willflame service has exited."""

        if self._override_file is None or not self._services:
            return
        command = [
            *self._compose_base_command(),
            "ps",
            "--status",
            "exited",
            "-q",
            *self._services,
        ]
        completed = self.command_runner(command)
        if completed.returncode != 0:
            raise BotFailureError(
                "Willflame Compose health check failed.",
                report={
                    "failure_type": "willflame_compose_health_check_failure",
                    "services": self._services,
                    "command": command,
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
        base_command = self._compose_base_command()
        self.command_runner([*base_command, "stop", *self._services])
        self.command_runner([*base_command, "rm", "-f", *self._services])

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


def _stream_excerpt(stream: Any, *, limit: int = 4000) -> str:
    if stream is None:
        return ""
    try:
        return str(stream.read() or "")[:limit]
    except Exception:
        return ""


def _completed_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip()
    return str(value or "").strip()

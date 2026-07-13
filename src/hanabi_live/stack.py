from __future__ import annotations

import http.client
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib import error, request

from hanabi_live import timing
from hanabi_live.compose_progress import (
    ComposeProgressEvent,
    ComposeProgressSpanRecorder,
    ComposeRunner,
    is_compose_service_container,
    run_compose_streaming,
)


class DockerStackError(RuntimeError):
    """Raised when the Hanabi.live Docker stack cannot start."""


class DockerHealthError(DockerStackError):
    """Raised when the Hanabi.live Docker stack fails health checks."""


CommandRunner = Callable[[list[str]], subprocess.CompletedProcess]
HealthChecker = Callable[[str], bool]
PortChecker = Callable[[str, int], bool]
Sleeper = Callable[[float], None]
MonotonicClock = Callable[[], float]


def _run_quiet(command: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


_COMPOSE_STARTUP_SPANS = {
    ("network", "Creating"): "stack.compose.network_create",
    ("volume", "Creating"): "stack.compose.volume_create",
    ("db", "Creating"): "stack.compose.db_create",
    ("db", "Starting"): "stack.compose.db_start",
    ("db", "Waiting"): "stack.compose.db_wait_healthy",
    ("server", "Creating"): "stack.compose.server_create",
    ("server", "Starting"): "stack.compose.server_start",
}

_COMPOSE_SHUTDOWN_SPANS = {
    ("server", "Stopping"): "stack.compose.server_stop",
    ("server", "Removing"): "stack.compose.server_remove",
    ("db", "Stopping"): "stack.compose.db_stop",
    ("db", "Removing"): "stack.compose.db_remove",
    ("cloudflared", "Stopping"): "stack.compose.cloudflared_stop",
    ("cloudflared", "Removing"): "stack.compose.cloudflared_remove",
    ("network", "Removing"): "stack.compose.network_remove",
    ("volume", "Removing"): "stack.compose.volume_remove",
}


def _compose_resource_name(resource_id: str) -> str | None:
    if resource_id.startswith("Network ") and resource_id.endswith("_default"):
        return "network"
    if resource_id.startswith("Volume ") and resource_id.endswith(
        "_hanabi_live_pgdata"
    ):
        return "volume"
    for service_name, resource_name in (
        ("hanabi-live-server", "server"),
        ("hanabi-live-db", "db"),
        ("cloudflared", "cloudflared"),
    ):
        if is_compose_service_container(resource_id, service_name):
            return resource_name
    return None


def _compose_startup_span_name(event: ComposeProgressEvent) -> str | None:
    resource_name = _compose_resource_name(event.resource_id)
    if resource_name is None:
        return None
    return _COMPOSE_STARTUP_SPANS.get((resource_name, event.text))


def _compose_shutdown_span_name(event: ComposeProgressEvent) -> str | None:
    resource_name = _compose_resource_name(event.resource_id)
    if resource_name is None:
        return None
    return _COMPOSE_SHUTDOWN_SPANS.get((resource_name, event.text))


@dataclass(frozen=True)
class DockerComposeStack:
    """Start the local Hanabi.live fork through Docker Compose."""

    compose_file: Path
    env_file: Path = Path("configs/hanabi_live/hanabi-live.local.env")
    control_port: int = 8081
    control_host: str = "127.0.0.1"
    command_runner: CommandRunner = _run_quiet
    compose_runner: ComposeRunner = run_compose_streaming
    health_checker: HealthChecker | None = None
    port_checker: PortChecker | None = None
    startup_timeout_seconds: float = 60.0
    poll_interval_seconds: float = 1.0
    sleep: Sleeper = time.sleep
    monotonic: MonotonicClock = time.monotonic

    @property
    def control_base_url(self) -> str:
        """Return the localhost research control API base URL."""

        return f"http://{self.control_host}:{self.control_port}"

    def build(self) -> None:
        """Build the local Hanabi.live images through Docker Compose."""

        command = [
            "docker",
            "compose",
            "--env-file",
            str(self.env_file),
            "-f",
            str(self.compose_file),
            "build",
        ]
        completed = self.command_runner(command)
        if completed.returncode != 0:
            output = _completed_output(completed)
            raise DockerStackError(f"Docker Compose build failed: {output}")

    def start(self) -> None:
        """Start Docker Compose and verify the research control API health."""

        with timing.span("stack.preflight"):
            if not self.compose_file.exists():
                raise DockerStackError(
                    f"Docker Compose file not found: {self.compose_file}"
                )
            if not self.env_file.exists():
                raise DockerStackError(
                    f"Docker Compose env file not found: {self.env_file}"
                )
        with timing.span("stack.stop_existing"):
            self.stop()
        if not self._control_port_is_available():
            raise DockerStackError(
                f"Port {self.control_host}:{self.control_port} is unavailable."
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
            "up",
            "-d",
        ]
        progress_recorder = ComposeProgressSpanRecorder(
            parent_name="stack.compose_up",
            span_name_for_working=_compose_startup_span_name,
        )
        with timing.span("stack.compose_up"):
            completed = self.compose_runner(
                command,
                on_event=progress_recorder.observe,
            )
            if completed.returncode != 0:
                output = _completed_output(completed)
                raise DockerStackError(f"Docker Compose startup failed: {output}")

        with timing.span("stack.wait_control_api"):
            if not self._wait_for_control_api():
                health_url = f"{self.control_base_url}/health"
                raise DockerHealthError(f"Health check failed for {health_url}.")

    def has_existing_services(self) -> bool:
        """Return whether this Compose project has previous service containers."""

        command = [
            "docker",
            "compose",
            "--env-file",
            str(self.env_file),
            "-f",
            str(self.compose_file),
            "--profile",
            "remote",
            "ps",
            "-a",
            "-q",
        ]
        completed = self.command_runner(command)
        if completed.returncode != 0:
            output = _completed_output(completed)
            raise DockerStackError(
                f"Docker Compose service lookup failed: {output}"
            )
        return bool(_completed_text(completed.stdout).strip())

    def stop(
        self,
        *,
        include_remote_profile: bool = True,
        remove_orphans: bool = True,
    ) -> None:
        """Stop Docker Compose and remove session volumes."""

        command = [
            "docker",
            "compose",
            "--progress",
            "json",
            "--env-file",
            str(self.env_file),
            "-f",
            str(self.compose_file),
        ]
        if include_remote_profile:
            command.extend(["--profile", "remote"])
        command.append("down")
        if remove_orphans:
            command.append("--remove-orphans")
        command.append("-v")
        progress_recorder = ComposeProgressSpanRecorder(
            parent_name="stack.compose_down",
            span_name_for_working=_compose_shutdown_span_name,
            terminal_statuses={"Done", "Warning", "Error"},
        )
        with timing.span("stack.compose_down"):
            completed = self.compose_runner(
                command,
                on_event=progress_recorder.observe,
            )
            if completed.returncode != 0:
                output = _completed_output(completed)
                raise DockerStackError(f"Docker Compose shutdown failed: {output}")

    def is_control_api_running(self) -> bool:
        """Return whether the localhost control API is already healthy."""

        if self._control_port_is_available():
            return False
        health_checker = self.health_checker or _http_health_check
        return health_checker(f"{self.control_base_url}/health")

    def _control_port_is_available(self) -> bool:
        port_checker = self.port_checker or _port_is_available
        return port_checker(self.control_host, self.control_port)

    def _wait_for_control_api(self) -> bool:
        deadline = self.monotonic() + self.startup_timeout_seconds
        while True:
            if self.is_control_api_running():
                return True
            if self.monotonic() >= deadline:
                return False
            self.sleep(self.poll_interval_seconds)


def _http_health_check(url: str) -> bool:
    try:
        with request.urlopen(url, timeout=10) as response:
            return response.status == 200
    except (OSError, error.URLError, TimeoutError, http.client.HTTPException):
        return False


def _port_is_available(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        return sock.connect_ex((host, port)) != 0


def _completed_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value or "").strip()


def _completed_output(completed: subprocess.CompletedProcess) -> str:
    parts = [
        _completed_text(completed.stdout),
        _completed_text(completed.stderr),
    ]
    return "\n".join(part for part in parts if part) or "no command output"

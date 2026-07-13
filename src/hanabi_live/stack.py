from __future__ import annotations

import http.client
import json
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol
from urllib import error, request

from hanabi_live import timing


class DockerStackError(RuntimeError):
    """Raised when the Hanabi.live Docker stack cannot start."""


class DockerHealthError(DockerStackError):
    """Raised when the Hanabi.live Docker stack fails health checks."""


CommandRunner = Callable[[list[str]], subprocess.CompletedProcess]
HealthChecker = Callable[[str], bool]
PortChecker = Callable[[str, int], bool]
Sleeper = Callable[[float], None]
MonotonicClock = Callable[[], float]


@dataclass(frozen=True)
class ComposeProgressEvent:
    """One Docker Compose JSON progress event observed from the live stream."""

    resource_id: str
    status: str
    text: str
    observed_ns: int


class ComposeRunner(Protocol):
    """Run Docker Compose while emitting its progress events."""

    def __call__(
        self,
        command: list[str],
        *,
        on_event: Callable[[ComposeProgressEvent], None],
    ) -> subprocess.CompletedProcess: ...


def _run_quiet(command: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def run_compose_streaming(
    command: list[str],
    *,
    on_event: Callable[[ComposeProgressEvent], None],
) -> subprocess.CompletedProcess:
    """Run Compose while delivering JSON progress events as they arrive."""

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    if process.stdout is None:
        raise RuntimeError("Docker Compose progress stream is unavailable.")

    output_lines: list[str] = []
    for line in process.stdout:
        observed_ns = time.perf_counter_ns()
        output_lines.append(line)
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        resource_id = payload.get("id")
        status = payload.get("status")
        text = payload.get("text")
        if not all(isinstance(value, str) for value in (resource_id, status, text)):
            continue
        on_event(
            ComposeProgressEvent(
                resource_id=resource_id,
                status=status,
                text=text,
                observed_ns=observed_ns,
            )
        )

    return subprocess.CompletedProcess(
        command,
        process.wait(),
        stdout="".join(output_lines),
        stderr="",
    )


@dataclass(frozen=True)
class _ObservedComposeSpan:
    name: str
    start_ns: int


class _ComposeProgressRecorder:
    """Translate supported Compose resource operations into semantic spans."""

    def __init__(self) -> None:
        self._open_spans: dict[str, _ObservedComposeSpan] = {}

    def observe(self, event: ComposeProgressEvent) -> None:
        if event.status == "Working":
            span_name = _compose_span_name(event.resource_id, event.text)
            if span_name is not None:
                self._open_spans[event.resource_id] = _ObservedComposeSpan(
                    name=span_name,
                    start_ns=event.observed_ns,
                )
            return

        if event.status == "Error":
            observed = self._open_spans.pop(event.resource_id, None)
            if observed is not None:
                timing.record_span(
                    observed.name,
                    start_ns=observed.start_ns,
                    end_ns=event.observed_ns,
                )
            return

        if event.status != "Done":
            return
        working_text = {
            "Created": "Creating",
            "Started": "Starting",
            "Healthy": "Waiting",
        }.get(event.text)
        if working_text is None:
            return
        span_name = _compose_span_name(event.resource_id, working_text)
        observed = self._open_spans.get(event.resource_id)
        if observed is None or observed.name != span_name:
            return
        self._open_spans.pop(event.resource_id)
        timing.record_span(
            observed.name,
            start_ns=observed.start_ns,
            end_ns=event.observed_ns,
        )


def _compose_span_name(resource_id: str, working_text: str) -> str | None:
    if resource_id.startswith("Network ") and resource_id.endswith("_default"):
        if working_text == "Creating":
            return "stack.compose.network_create"
        return None
    if resource_id.startswith("Volume ") and resource_id.endswith(
        "_hanabi_live_pgdata"
    ):
        if working_text == "Creating":
            return "stack.compose.volume_create"
        return None
    if _is_service_container(resource_id, "hanabi-live-db"):
        return {
            "Creating": "stack.compose.db_create",
            "Starting": "stack.compose.db_start",
            "Waiting": "stack.compose.db_wait_healthy",
        }.get(working_text)
    if _is_service_container(resource_id, "hanabi-live-server"):
        return {
            "Creating": "stack.compose.server_create",
            "Starting": "stack.compose.server_start",
        }.get(working_text)
    return None


def _is_service_container(resource_id: str, service_name: str) -> bool:
    prefix = "Container "
    if not resource_id.startswith(prefix):
        return False
    container_name = resource_id.removeprefix(prefix)
    name_without_index, separator, index = container_name.rpartition("-")
    return (
        bool(separator)
        and index.isdigit()
        and name_without_index.endswith(f"-{service_name}")
    )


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
        progress_recorder = _ComposeProgressRecorder()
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
        completed = self.command_runner(command)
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

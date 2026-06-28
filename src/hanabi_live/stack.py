from __future__ import annotations

import socket
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib import error, request


class DockerStackError(RuntimeError):
    """Raised when the Hanabi.live Docker stack cannot start."""


class DockerHealthError(DockerStackError):
    """Raised when the Hanabi.live Docker stack fails health checks."""


CommandRunner = Callable[[list[str]], subprocess.CompletedProcess]
HealthChecker = Callable[[str], bool]
PortChecker = Callable[[str, int], bool]


def _run_quiet(command: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


@dataclass(frozen=True)
class DockerComposeStack:
    """Start the local Hanabi.live fork through Docker Compose."""

    compose_file: Path
    env_file: Path = Path("configs/hanabi_live/hanabi-live.local.env")
    control_port: int = 8081
    control_host: str = "127.0.0.1"
    command_runner: CommandRunner = _run_quiet
    health_checker: HealthChecker | None = None
    port_checker: PortChecker | None = None

    @property
    def control_base_url(self) -> str:
        """Return the localhost research control API base URL."""

        return f"http://{self.control_host}:{self.control_port}"

    def start(self) -> None:
        """Start Docker Compose and verify the research control API health."""

        if not self.compose_file.exists():
            raise DockerStackError(
                f"Docker Compose file not found: {self.compose_file}"
            )
        if not self.env_file.exists():
            raise DockerStackError(f"Docker Compose env file not found: {self.env_file}")
        _run_best_effort(self.command_runner, ["make", "hanabi-live-native-down"])
        self.stop()
        if not self._control_port_is_available():
            raise DockerStackError(
                f"Port {self.control_host}:{self.control_port} is unavailable."
            )

        command = [
            "docker",
            "compose",
            "--env-file",
            str(self.env_file),
            "-f",
            str(self.compose_file),
            "up",
            "-d",
        ]
        completed = self.command_runner(command)
        if completed.returncode != 0:
            output = _completed_output(completed)
            raise DockerStackError(f"Docker Compose startup failed: {output}")

        if not self.is_control_api_running():
            health_url = f"{self.control_base_url}/health"
            raise DockerHealthError(f"Health check failed for {health_url}.")

    def stop(self) -> None:
        """Stop Docker Compose and remove session volumes."""

        command = [
            "docker",
            "compose",
            "--env-file",
            str(self.env_file),
            "-f",
            str(self.compose_file),
            "down",
            "--remove-orphans",
            "-v",
        ]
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


@dataclass(frozen=True)
class NativeHanabiLiveStack:
    """Start the local Hanabi.live fork through the native no-Docker runner."""

    env_file: Path = Path("configs/hanabi_live/hanabi-live.local.env")
    control_port: int = 8081
    control_host: str = "127.0.0.1"
    command_runner: CommandRunner = _run_quiet
    health_checker: HealthChecker | None = None
    port_checker: PortChecker | None = None

    @property
    def control_base_url(self) -> str:
        """Return the localhost research control API base URL."""

        return f"http://{self.control_host}:{self.control_port}"

    def start(self) -> None:
        """Start the native runner and verify the research control API health."""

        if not self.env_file.exists():
            raise DockerStackError(f"Hanabi.live env file not found: {self.env_file}")
        self.stop()
        _run_best_effort(
            self.command_runner,
            [
                "docker",
                "compose",
                "--env-file",
                str(self.env_file),
                "-f",
                "docker-compose.hanabi-live.yml",
                "down",
                "--remove-orphans",
                "-v",
            ],
        )
        if not self._control_port_is_available():
            raise DockerStackError(
                f"Port {self.control_host}:{self.control_port} is unavailable."
            )

        completed = self.command_runner(["make", "hanabi-live-native-up"])
        if completed.returncode != 0:
            output = _completed_output(completed)
            raise DockerStackError(f"Native Hanabi.live startup failed: {output}")

        if not self.is_control_api_running():
            health_url = f"{self.control_base_url}/health"
            raise DockerHealthError(f"Health check failed for {health_url}.")

    def stop(self) -> None:
        """Stop the native Hanabi.live runner."""

        completed = self.command_runner(["make", "hanabi-live-native-down"])
        if completed.returncode != 0:
            output = _completed_output(completed)
            raise DockerStackError(f"Native Hanabi.live shutdown failed: {output}")

    def is_control_api_running(self) -> bool:
        """Return whether the localhost control API is already healthy."""

        if self._control_port_is_available():
            return False
        health_checker = self.health_checker or _http_health_check
        return health_checker(f"{self.control_base_url}/health")

    def _control_port_is_available(self) -> bool:
        port_checker = self.port_checker or _port_is_available
        return port_checker(self.control_host, self.control_port)


def _http_health_check(url: str) -> bool:
    try:
        with request.urlopen(url, timeout=10) as response:
            return response.status == 200
    except (error.URLError, TimeoutError):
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


def _run_best_effort(
    command_runner: CommandRunner, command: list[str]
) -> subprocess.CompletedProcess | None:
    try:
        return command_runner(command)
    except OSError:
        return None

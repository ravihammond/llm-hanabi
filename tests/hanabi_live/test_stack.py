from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

from hanabi_live.stack import DockerComposeStack, DockerHealthError, DockerStackError


def test_repo_compose_file_builds_vendored_hanabi_live_stack() -> None:
    compose_file = Path("docker-compose.hanabi-live.yml")
    text = compose_file.read_text(encoding="utf-8")

    assert "context: ./third_party/hanabi-live" in text
    assert "dockerfile: Dockerfile.postgres" in text
    assert "dockerfile: ../../docker/hanabi-live-server.Dockerfile" in text
    assert "HANABI_LIVE_COMMIT:" in text
    assert '"127.0.0.1:${HANABI_LIVE_PORT:-1212}:80"' in text
    assert '"127.0.0.1:${HANABI_LIVE_CONTROL_PORT:-8765}:8765"' in text


def test_repo_compose_file_does_not_require_host_env_for_vanilla_stack() -> None:
    compose_file = Path("docker-compose.hanabi-live.yml")
    text = compose_file.read_text(encoding="utf-8")

    assert "${HANABI_LIVE_ADMIN_TOKEN:?" not in text


def test_repo_compose_file_marks_hanabi_live_server_healthy() -> None:
    compose_file = Path("docker-compose.hanabi-live.yml")
    compose = yaml.safe_load(compose_file.read_text(encoding="utf-8"))

    server = compose["services"]["hanabi-live-server"]

    assert server["healthcheck"]["test"] == [
        "CMD-SHELL",
        "wget -q --spider http://127.0.0.1:80/",
    ]


def test_stack_reports_health_check_failures(tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yml"
    compose_file.write_text("services: {}\n")
    calls: list[list[str]] = []

    def runner(command: list[str]) -> subprocess.CompletedProcess:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    stack = DockerComposeStack(
        compose_file=compose_file,
        control_port=8765,
        command_runner=runner,
        health_checker=lambda url: False,
        port_checker=lambda host, port: True,
    )

    with pytest.raises(DockerHealthError, match="Health check failed"):
        stack.start()

    assert calls == [["docker", "compose", "-f", str(compose_file), "up", "-d"]]


def test_stack_reports_unavailable_control_port(tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yml"
    compose_file.write_text("services: {}\n")

    stack = DockerComposeStack(
        compose_file=compose_file,
        control_port=8765,
        command_runner=lambda command: subprocess.CompletedProcess(command, 0, "", ""),
        health_checker=lambda url: False,
        port_checker=lambda host, port: False,
    )

    with pytest.raises(DockerStackError, match="127.0.0.1:8765 is unavailable"):
        stack.start()


def test_stack_uses_already_running_control_api_when_healthy(tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yml"
    compose_file.write_text("services: {}\n")
    calls: list[list[str]] = []

    stack = DockerComposeStack(
        compose_file=compose_file,
        control_port=8765,
        command_runner=lambda command: calls.append(command)
        or subprocess.CompletedProcess(command, 0, "", ""),
        health_checker=lambda url: url == "http://127.0.0.1:8765/health",
        port_checker=lambda host, port: False,
    )

    stack.start()

    assert calls == []

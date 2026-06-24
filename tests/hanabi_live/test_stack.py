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


def test_compose_server_image_matches_native_runtime_assumptions() -> None:
    dockerfile = Path("docker/hanabi-live-server.Dockerfile").read_text(
        encoding="utf-8"
    )

    assert "ARG NODE_MAJOR=22" in dockerfile
    assert "FROM node:${NODE_MAJOR}-bookworm AS client" in dockerfile
    assert "npm install --ignore-scripts" in dockerfile
    assert "packages/client/build_client.sh" in dockerfile
    assert 'cat public/js/bundles/version.txt' in dockerfile
    assert 'public/js/bundles/main.${version}.min.js' in dockerfile
    assert "public/js/bundles/main.min.js" in dockerfile
    assert "FROM debian:bookworm-slim" in dockerfile
    assert "ca-certificates git wget" in dockerfile
    assert "FROM alpine" not in dockerfile
    assert "libc6-compat" not in dockerfile


def test_repo_compose_file_does_not_require_host_env_for_vanilla_stack() -> None:
    compose_file = Path("docker-compose.hanabi-live.yml")
    text = compose_file.read_text(encoding="utf-8")

    assert "${HANABI_LIVE_ADMIN_TOKEN:?" not in text


def test_makefile_exposes_native_hanabi_live_runner_targets() -> None:
    makefile = Path("Makefile").read_text(encoding="utf-8")

    assert ".PHONY:" in makefile
    assert "hanabi-live-native-up" in makefile
    assert "hanabi-live-native-api" in makefile
    assert "hanabi-live-native-down" in makefile
    assert (
        "scripts/hanabi_live_native.sh up configs/hanabi_live/hanabi-live.local.env"
        in makefile
    )
    assert (
        "scripts/hanabi_live_native.sh api configs/hanabi_live/hanabi-live.local.env"
        in makefile
    )
    assert "scripts/hanabi_live_native.sh down" in makefile


def test_makefile_exposes_compose_hanabi_live_runner_targets() -> None:
    makefile = Path("Makefile").read_text(encoding="utf-8")

    assert "hanabi-live-compose-up" in makefile
    assert "hanabi-live-compose-down" in makefile
    assert (
        "$(DOCKER) compose --env-file $(HANABI_LIVE_ENV) -f docker-compose.hanabi-live.yml"
        in makefile
    )
    assert "$(HANABI_LIVE_COMPOSE) up -d --build" in makefile
    assert "$(HANABI_LIVE_COMPOSE) down --remove-orphans -v" in makefile


def test_native_runner_delegates_build_and_migration_to_hanabi_live_fork() -> None:
    runner = Path("scripts/hanabi_live_native.sh").read_text(encoding="utf-8")

    assert "set -Eeuo pipefail" in runner
    assert 'SOCKET_DIR="${HANABI_LIVE_NATIVE_SOCKET_DIR:-/tmp/' in runner
    assert 'CACHE_DIR="${HANABI_LIVE_NATIVE_CACHE_DIR:-$ROOT_DIR/.local/hanabi-live-native-cache}"' in runner
    assert 'export GOMODCACHE="$CACHE_DIR/go-mod"' in runner
    assert 'export GOCACHE="$CACHE_DIR/go-build"' in runner
    assert 'export PORT="$HANABI_LIVE_PORT"' in runner
    assert 'export LOCALHOST_PORT="$HANABI_LIVE_LOCALHOST_PORT"' in runner
    assert "prepare_client_metadata" in runner
    assert "prepare_dev_client_bundle" in runner
    assert "main.min.js" in runner
    assert "cleanup_failed_startup" in runner
    assert "trap cleanup_failed_startup EXIT INT TERM" in runner
    assert "npm install --ignore-scripts" in runner
    assert "return 1" in runner
    assert "third_party/hanabi-live/packages/client/build_client.sh" in runner
    assert "third_party/hanabi-live/server/build_server.sh" in runner
    assert "third_party/hanabi-live/install/install_database_schema.sh" in runner
    assert "initdb" in runner
    assert "pg_ctl" in runner
    assert "createdb" in runner
    assert "HANABI_LIVE_SKIP_CLIENT_BUILD" in runner


def test_repo_compose_file_marks_hanabi_live_server_healthy() -> None:
    compose_file = Path("docker-compose.hanabi-live.yml")
    compose = yaml.safe_load(compose_file.read_text(encoding="utf-8"))

    server = compose["services"]["hanabi-live-server"]

    assert server["healthcheck"]["test"] == [
        "CMD-SHELL",
        "wget -q --spider http://127.0.0.1:80/public/js/bundles/main.min.js",
    ]


def test_repo_compose_control_api_uses_container_owned_uv_state() -> None:
    compose_file = Path("docker-compose.hanabi-live.yml")
    compose = yaml.safe_load(compose_file.read_text(encoding="utf-8"))

    control = compose["services"]["research-control"]

    assert control["depends_on"] == {
        "hanabi-live-server": {"condition": "service_healthy"}
    }
    assert (
        control["environment"]["HANABI_LIVE_ADMIN_TOKEN"]
        == "${HANABI_LIVE_ADMIN_TOKEN:-local-dev-admin-token}"
    )
    assert control["environment"]["UV_LINK_MODE"] == "copy"
    assert (
        control["environment"]["UV_PROJECT_ENVIRONMENT"]
        == "/opt/hanabi-live-control-venv"
    )
    assert control["command"][:3] == ["uv", "run", "--frozen"]
    assert ".:/workspace" in control["volumes"]
    assert (
        "hanabi_live_control_venv:/opt/hanabi-live-control-venv"
        in control["volumes"]
    )
    assert "hanabi_live_uv_cache:/root/.cache/uv" in control["volumes"]
    assert "hanabi_live_control_venv" in compose["volumes"]
    assert "hanabi_live_uv_cache" in compose["volumes"]


def test_stack_reports_health_check_failures(tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    calls: list[list[str]] = []

    def runner(command: list[str]) -> subprocess.CompletedProcess:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    stack = DockerComposeStack(
        compose_file=compose_file,
        env_file=env_file,
        control_port=8765,
        command_runner=runner,
        health_checker=lambda url: False,
        port_checker=lambda host, port: True,
    )

    with pytest.raises(DockerHealthError, match="Health check failed"):
        stack.start()

    assert calls == [
        [
            "docker",
            "compose",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "up",
            "-d",
        ]
    ]


def test_stack_reports_unavailable_control_port(tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")

    stack = DockerComposeStack(
        compose_file=compose_file,
        env_file=env_file,
        control_port=8765,
        command_runner=lambda command: subprocess.CompletedProcess(command, 0, "", ""),
        health_checker=lambda url: False,
        port_checker=lambda host, port: False,
    )

    with pytest.raises(DockerStackError, match="127.0.0.1:8765 is unavailable"):
        stack.start()


def test_stack_uses_already_running_control_api_when_healthy(tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    calls: list[list[str]] = []

    stack = DockerComposeStack(
        compose_file=compose_file,
        env_file=env_file,
        control_port=8765,
        command_runner=lambda command: calls.append(command)
        or subprocess.CompletedProcess(command, 0, "", ""),
        health_checker=lambda url: url == "http://127.0.0.1:8765/health",
        port_checker=lambda host, port: False,
    )

    stack.start()

    assert calls == []

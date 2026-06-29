from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from hanabi_live import stack as stack_module
from hanabi_live.stack import (
    DockerComposeStack,
    DockerHealthError,
    DockerStackError,
    NativeHanabiLiveStack,
)


def test_repo_compose_file_builds_vendored_hanabi_live_stack() -> None:
    compose_file = Path("docker-compose.hanabi-live.yml")
    text = compose_file.read_text(encoding="utf-8")

    assert "context: ./third_party/hanabi-live" in text
    assert "dockerfile: Dockerfile.postgres" in text
    assert "dockerfile: ../../docker/hanabi-live-server.Dockerfile" in text
    assert "HANABI_LIVE_COMMIT:" in text
    assert '"127.0.0.1:${HANABI_LIVE_PORT:-1212}:80"' in text
    assert '"127.0.0.1:${HANABI_LIVE_LOCALHOST_PORT:-8081}:8081"' in text
    assert "research-control:" not in text


def test_default_stack_command_runner_captures_successful_command_output(
    monkeypatch,
) -> None:
    calls: list[dict] = []

    def fake_run(command, **kwargs):
        calls.append({"command": command, **kwargs})
        return subprocess.CompletedProcess(command, 0, stdout="noisy build log\n")

    monkeypatch.setattr(stack_module.subprocess, "run", fake_run)

    completed = NativeHanabiLiveStack().command_runner(["make", "hanabi-live-native-up"])

    assert completed.returncode == 0
    assert calls == [
        {
            "command": ["make", "hanabi-live-native-up"],
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
        }
    ]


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
    assert "hanabi-live-go-test" in makefile
    assert (
        "cd third_party/hanabi-live/server/src && ../../../../scripts/hanabi_live_go.sh test . -run TestResearchControlAPI -count=1"
        in makefile
    )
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
    assert "npm install --ignore-scripts --omit=dev" in runner
    assert "return 1" in runner
    assert "third_party/hanabi-live/packages/client/build_client.sh" in runner
    assert "third_party/hanabi-live/server/build_server.sh" in runner
    assert "third_party/hanabi-live/install/install_database_schema.sh" in runner
    assert "initdb" in runner
    assert "pg_ctl" in runner
    assert "createdb" in runner
    assert "start_docker_postgres" in runner
    assert "build_server_with_docker" in runner
    assert "python3 -" in runner
    assert "os.setsid()" in runner
    assert 'GO_IMAGE="${HANABI_LIVE_GO_IMAGE:-golang:1.17-buster}"' in runner
    assert 'POSTGRES_IMAGE="${HANABI_LIVE_POSTGRES_IMAGE:-postgres:12}"' in runner
    assert 'docker exec -i "$DB_CONTAINER_NAME"' in runner
    assert 'go build -o "$FORK_DIR/hanabi-live" .' in runner
    assert "HANABI_LIVE_SKIP_CLIENT_BUILD" in runner


def test_native_runner_preserves_cli_control_api_overrides() -> None:
    runner = Path("scripts/hanabi_live_native.sh").read_text(encoding="utf-8")

    assert 'local inherited_admin_token="${HANABI_LIVE_ADMIN_TOKEN:-}"' in runner
    assert (
        'local inherited_localhost_port="${HANABI_LIVE_LOCALHOST_PORT:-}"'
        in runner
    )
    assert 'local inherited_fork_localhost_port="${LOCALHOST_PORT:-}"' in runner
    assert 'HANABI_LIVE_ADMIN_TOKEN="$inherited_admin_token"' in runner
    assert 'HANABI_LIVE_LOCALHOST_PORT="$inherited_localhost_port"' in runner
    assert 'HANABI_LIVE_LOCALHOST_PORT="$inherited_fork_localhost_port"' in runner


def test_client_build_dependencies_exclude_legacy_criticalcss_chain() -> None:
    package_json = json.loads(
        Path("third_party/hanabi-live/package.json").read_text(encoding="utf-8")
    )
    client_package_json = json.loads(
        Path("third_party/hanabi-live/packages/client/package.json").read_text(
            encoding="utf-8"
        )
    )
    build_script = Path(
        "third_party/hanabi-live/packages/client/build_client.sh"
    ).read_text(encoding="utf-8")
    css_builder = Path("third_party/hanabi-live/packages/client/build_css.cjs").read_text(
        encoding="utf-8"
    )

    legacy_css_packages = {
        "grunt",
        "grunt-contrib-concat",
        "grunt-contrib-cssmin",
        "grunt-criticalcss",
    }
    assert legacy_css_packages.isdisjoint(package_json["dependencies"])
    assert legacy_css_packages.isdisjoint(client_package_json["devDependencies"])
    assert package_json["dependencies"]["clean-css"] == "5.3.3"
    assert client_package_json["devDependencies"]["clean-css"] == "5.3.3"
    assert "node \"$DIR/build_css.cjs\"" in build_script
    assert "npx grunt" not in build_script
    assert "grunt-criticalcss" not in build_script
    assert "clean-css" in css_builder


def test_hanabi_live_defaults_to_keldon_mode_everywhere() -> None:
    shared_settings = Path(
        "third_party/hanabi-live/packages/data/src/interfaces/Settings.ts"
    ).read_text(encoding="utf-8")
    go_settings = Path(
        "third_party/hanabi-live/server/src/models_user_settings.go"
    ).read_text(encoding="utf-8")
    websocket_connect = Path(
        "third_party/hanabi-live/server/src/websocket_connect.go"
    ).read_text(encoding="utf-8")
    drizzle_schema = Path(
        "third_party/hanabi-live/packages/server/src/databaseSchema.ts"
    ).read_text(encoding="utf-8")
    sql_schema = Path("third_party/hanabi-live/install/database_schema.sql").read_text(
        encoding="utf-8"
    )

    assert "keldonMode: z.boolean().default(true)" in shared_settings
    assert "KeldonMode:                    true" in go_settings
    assert "Settings:        defaultSettings" in websocket_connect
    assert 'keldonMode: boolean("keldon_mode").notNull().default(true)' in (
        drizzle_schema
    )
    assert "keldon_mode                          BOOLEAN   NOT NULL  DEFAULT TRUE" in (
        sql_schema
    )


def test_research_magic_join_token_is_tab_scoped_through_websocket() -> None:
    websocket_init = Path(
        "third_party/hanabi-live/packages/client/src/websocketInit.ts"
    ).read_text(encoding="utf-8")
    login = Path("third_party/hanabi-live/packages/client/src/lobby/login.ts").read_text(
        encoding="utf-8"
    )
    url_parser = Path(
        "third_party/hanabi-live/packages/client/src/lobby/url.ts"
    ).read_text(encoding="utf-8")

    assert 'urlParams.get("researchMagicJoin")' in websocket_init
    assert 'researchMagicJoin=${encodeURIComponent(researchMagicJoin)}' in (
        websocket_init
    )
    assert 'urlParams.has("researchMagicJoin")' in login
    assert 'urlParams.has("researchMagicJoin")' in url_parser


def test_hanabi_live_fork_exposes_cloudflare_tunnel_websocket_health() -> None:
    research_http = Path(
        "third_party/hanabi-live/server/src/http_research.go"
    ).read_text(encoding="utf-8")

    assert (
        'router.GET("/research/tunnel-ws-health", researchTunnelWebSocketHealth)'
        in research_http
    )
    assert '[]byte("ok")' in research_http
    assert 'strings.HasSuffix(host, ".trycloudflare.com")' in research_http


def test_hanabi_live_fork_rejects_retired_tunnel_websocket_hosts() -> None:
    checked_paths = [
        Path("third_party/hanabi-live/packages/client/src/websocketHost.ts"),
    ]

    for path in checked_paths:
        text = path.read_text(encoding="utf-8")
        assert "localhost.run" not in text
        assert "lhr.life" not in text


def test_hanabi_live_go_wrapper_runs_go_inside_docker() -> None:
    wrapper = Path("scripts/hanabi_live_go.sh").read_text(encoding="utf-8")

    assert "set -Eeuo pipefail" in wrapper
    assert 'GO_IMAGE="${HANABI_LIVE_GO_IMAGE:-golang:1.17-buster}"' in wrapper
    assert 'CACHE_DIR="${HANABI_LIVE_GO_CACHE_DIR:-$ROOT_DIR/.local/hanabi-live-go-cache}"' in wrapper
    assert "docker run" in wrapper
    assert "--workdir \"$CONTAINER_WORKDIR\"" in wrapper
    assert 'go "$@"' in wrapper


def test_repo_compose_file_marks_hanabi_live_server_healthy() -> None:
    compose_file = Path("docker-compose.hanabi-live.yml")
    compose = yaml.safe_load(compose_file.read_text(encoding="utf-8"))

    server = compose["services"]["hanabi-live-server"]

    assert server["healthcheck"]["test"] == [
        "CMD-SHELL",
        "wget -q --spider http://127.0.0.1:80/public/js/bundles/main.min.js",
    ]


def test_repo_compose_control_api_lives_in_hanabi_live_server() -> None:
    compose_file = Path("docker-compose.hanabi-live.yml")
    compose = yaml.safe_load(compose_file.read_text(encoding="utf-8"))

    assert "research-control" not in compose["services"]
    server = compose["services"]["hanabi-live-server"]
    assert server["environment"]["HANABI_LIVE_ADMIN_TOKEN"] == (
        "${HANABI_LIVE_ADMIN_TOKEN:-local-dev-admin-token}"
    )
    assert "./configs/hanabi_live/hanabi-live.local.env:/root/hanabi-live/.env:ro" in (
        server["volumes"]
    )
    assert compose["volumes"] == {"hanabi_live_pgdata": None}


def test_repo_compose_file_defines_shared_willflame_runtime_template() -> None:
    compose_file = Path("docker-compose.hanabi-live.yml")
    compose = yaml.safe_load(compose_file.read_text(encoding="utf-8"))

    service_names = set(compose["services"])
    assert "willflame-runtime" in service_names
    assert not any(
        name.startswith("willflame-roster-player-") for name in service_names
    )

    service = compose["services"]["willflame-runtime"]
    assert service["profiles"] == ["willflame-runtime-template"]
    assert service["image"] == "node:22-bookworm"
    assert service["working_dir"] == "/workspace"
    assert ".:/workspace:ro" in service["volumes"]
    assert service["entrypoint"] == [
        "node",
        "--experimental-strip-types",
        "src/hanabi_live/willflame_client.ts",
    ]
    assert service["depends_on"]["hanabi-live-server"]["condition"] == (
        "service_healthy"
    )


def test_repo_compose_file_defines_cloudflare_remote_sidecar() -> None:
    compose_file = Path("docker-compose.hanabi-live.yml")
    compose = yaml.safe_load(compose_file.read_text(encoding="utf-8"))

    service = compose["services"]["cloudflared"]

    assert service["profiles"] == ["remote"]
    assert service["image"].startswith("cloudflare/cloudflared:")
    assert service["command"] == [
        "tunnel",
        "--no-autoupdate",
        "--url",
        "http://host.docker.internal:${HANABI_LIVE_PORT:-1212}",
    ]
    assert "ports" not in service
    assert "8081" not in yaml.safe_dump(service)
    assert "host.docker.internal:host-gateway" in service["extra_hosts"]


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
        control_port=8081,
        command_runner=runner,
        health_checker=lambda url: False,
        port_checker=lambda host, port: True,
    )

    with pytest.raises(DockerHealthError, match="Health check failed"):
        stack.start()

    assert calls == [
        ["make", "hanabi-live-native-down"],
        [
            "docker",
            "compose",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "down",
            "--remove-orphans",
            "-v",
        ],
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
        control_port=8081,
        command_runner=lambda command: subprocess.CompletedProcess(command, 0, "", ""),
        health_checker=lambda url: False,
        port_checker=lambda host, port: False,
    )

    with pytest.raises(DockerStackError, match="127.0.0.1:8081 is unavailable"):
        stack.start()


def test_stack_resets_before_starting_even_when_control_api_is_already_healthy(
    tmp_path: Path,
) -> None:
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    calls: list[list[str]] = []
    port_results = [True, False]

    stack = DockerComposeStack(
        compose_file=compose_file,
        env_file=env_file,
        control_port=8081,
        command_runner=lambda command: calls.append(command)
        or subprocess.CompletedProcess(command, 0, "", ""),
        health_checker=lambda url: url == "http://127.0.0.1:8081/health",
        port_checker=lambda host, port: port_results.pop(0),
    )

    stack.start()

    assert calls == [
        ["make", "hanabi-live-native-down"],
        [
            "docker",
            "compose",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "down",
            "--remove-orphans",
            "-v",
        ],
        [
            "docker",
            "compose",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "up",
            "-d",
        ],
    ]


def test_native_stack_invokes_native_runner_and_checks_health(tmp_path: Path) -> None:
    env_file = tmp_path / "hanabi-live.env"
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    calls: list[list[str]] = []
    port_results = [True, False]

    stack = NativeHanabiLiveStack(
        env_file=env_file,
        control_port=8081,
        command_runner=lambda command: calls.append(command)
        or subprocess.CompletedProcess(command, 0, "", ""),
        health_checker=lambda url: url == "http://127.0.0.1:8081/health",
        port_checker=lambda host, port: port_results.pop(0),
    )

    stack.start()

    assert calls == [
        ["make", "hanabi-live-native-down"],
        [
            "docker",
            "compose",
            "--env-file",
            str(env_file),
            "-f",
            "docker-compose.hanabi-live.yml",
            "down",
            "--remove-orphans",
            "-v",
        ],
        ["make", "hanabi-live-native-up"],
    ]


def test_compose_stack_stop_runs_down_with_volumes(tmp_path: Path) -> None:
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
        command_runner=runner,
    )

    stack.stop()

    assert calls == [
        [
            "docker",
            "compose",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "down",
            "--remove-orphans",
            "-v",
        ]
    ]


def test_native_stack_stop_runs_native_down_target() -> None:
    calls: list[list[str]] = []

    def runner(command: list[str]) -> subprocess.CompletedProcess:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    stack = NativeHanabiLiveStack(command_runner=runner)

    stack.stop()

    assert calls == [["make", "hanabi-live-native-down"]]

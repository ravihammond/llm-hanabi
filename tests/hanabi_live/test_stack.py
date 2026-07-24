from __future__ import annotations

import http.client
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from hanabi_live import stack as stack_module
from hanabi_live import timing
from hanabi_live.stack import (
    DockerComposeStack,
    DockerHealthError,
    DockerStackError,
)


def _as_compose_runner(
    command_runner: stack_module.CommandRunner,
) -> stack_module.ComposeRunner:
    def run(command: list[str], *, on_event) -> subprocess.CompletedProcess:
        return command_runner(command)

    return run


def test_repo_compose_file_builds_hanabi_live_targets_from_one_dockerfile() -> None:
    compose_file = Path("docker-compose.hanabi-live.yml")
    compose = yaml.safe_load(compose_file.read_text(encoding="utf-8"))

    db_build = compose["services"]["hanabi-live-db"]["build"]
    server_build = compose["services"]["hanabi-live-server"]["build"]

    assert db_build["context"] == "."
    assert db_build["dockerfile"] == "docker/hanabi-live.Dockerfile"
    assert db_build["target"] == "postgres"
    assert server_build["context"] == "."
    assert server_build["dockerfile"] == "docker/hanabi-live.Dockerfile"
    assert server_build["target"] == "server"
    assert "HANABI_LIVE_COMMIT" in server_build["args"]
    text = compose_file.read_text(encoding="utf-8")
    assert '"127.0.0.1:${HANABI_LIVE_PORT:-1212}:80"' in text
    assert '"127.0.0.1:${HANABI_LIVE_LOCALHOST_PORT:-8081}:8081"' in text
    assert "research-control:" not in text


def test_hanabi_live_docker_context_excludes_host_build_outputs() -> None:
    patterns = Path(".dockerignore").read_text(encoding="utf-8").splitlines()

    assert ".git" in patterns
    assert "**/node_modules/" in patterns
    assert "artifacts/" in patterns
    assert "third_party/hanabi-live/.git" in patterns
    assert "third_party/hanabi-live/logs/" in patterns
    assert "third_party/hanabi-live/public/js/bundles/*" in patterns
    assert "third_party/hanabi-live/public/css/main.*.min.css" in patterns


def test_compose_server_revision_matches_vendored_hanabi_live_commit() -> None:
    compose_file = Path("docker-compose.hanabi-live.yml")
    compose = yaml.safe_load(compose_file.read_text(encoding="utf-8"))
    submodule_head = subprocess.run(
        ["git", "-C", "third_party/hanabi-live", "rev-parse", "HEAD"],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout.strip()
    revision_arg = compose["services"]["hanabi-live-server"]["build"]["args"][
        "HANABI_LIVE_COMMIT"
    ]

    assert revision_arg == submodule_head


def test_default_stack_command_runner_captures_successful_command_output(
    monkeypatch,
) -> None:
    calls: list[dict] = []

    def fake_run(command, **kwargs):
        calls.append({"command": command, **kwargs})
        return subprocess.CompletedProcess(command, 0, stdout="noisy build log\n")

    monkeypatch.setattr(stack_module.subprocess, "run", fake_run)

    completed = DockerComposeStack(compose_file=Path("compose.yml")).command_runner(
        ["docker", "compose", "version"]
    )

    assert completed.returncode == 0
    assert calls == [
        {
            "command": ["docker", "compose", "version"],
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
        }
    ]


def test_compose_streaming_runner_observes_merged_json_progress_before_exit(
    tmp_path: Path,
) -> None:
    process_finished = tmp_path / "process-finished"
    script = (
        "import json, pathlib, sys, time; "
        "print(json.dumps({'id': 'Network project_default', "
        "'status': 'Working', 'text': 'Creating'}), file=sys.stderr, flush=True); "
        "time.sleep(0.02); "
        "print(json.dumps({'id': 'Network project_default', "
        "'status': 'Done', 'text': 'Created'}), flush=True); "
        "time.sleep(0.02); "
        "pathlib.Path(sys.argv[1]).touch()"
    )
    observed: list[tuple[str, str, str, int, bool]] = []

    def observe(event) -> None:
        observed.append(
            (
                event.resource_id,
                event.status,
                event.text,
                event.observed_ns,
                process_finished.exists(),
            )
        )

    completed = stack_module.run_compose_streaming(
        [sys.executable, "-c", script, str(process_finished)],
        on_event=observe,
    )

    assert completed.returncode == 0
    assert completed.stderr == ""
    assert [line[0:3] for line in observed] == [
        ("Network project_default", "Working", "Creating"),
        ("Network project_default", "Done", "Created"),
    ]
    assert observed[0][3] <= observed[1][3]
    assert [line[4] for line in observed] == [False, False]
    assert completed.stdout.splitlines() == [
        '{"id": "Network project_default", "status": "Working", "text": "Creating"}',
        '{"id": "Network project_default", "status": "Done", "text": "Created"}',
    ]


def test_stack_start_reports_compose_progress_as_nested_semantic_spans(
    tmp_path: Path,
) -> None:
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    quiet_calls: list[list[str]] = []
    compose_calls: list[list[str]] = []
    progress = [
        ("Network project_default", "Working", "Creating"),
        ("Network project_default", "Done", "Created"),
        ("Volume project_hanabi_live_pgdata", "Working", "Creating"),
        ("Volume project_hanabi_live_pgdata", "Done", "Created"),
        ("Container project-hanabi-live-db-1", "Working", "Creating"),
        ("Container project-hanabi-live-db-1", "Done", "Created"),
        ("Container project-hanabi-live-server-1", "Working", "Creating"),
        ("Container project-hanabi-live-server-1", "Done", "Created"),
        ("Image project-untracked", "Working", "Pulling"),
        ("Image project-untracked", "Done", "Pulled"),
        ("Container project-hanabi-live-db-1", "Working", "Starting"),
        ("Container project-hanabi-live-db-1", "Done", "Started"),
        ("Container project-hanabi-live-db-1", "Working", "Waiting"),
        ("Container project-hanabi-live-db-1", "Done", "Healthy"),
        ("Container project-hanabi-live-server-1", "Working", "Starting"),
        ("Container project-hanabi-live-server-1", "Done", "Started"),
    ]

    def run_quiet(command: list[str]) -> subprocess.CompletedProcess:
        quiet_calls.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    def run_compose(command, *, on_event) -> subprocess.CompletedProcess:
        compose_calls.append(command)
        for resource_id, status, text in progress:
            on_event(
                stack_module.ComposeProgressEvent(
                    resource_id=resource_id,
                    status=status,
                    text=text,
                    observed_ns=time.perf_counter_ns(),
                )
            )
        return subprocess.CompletedProcess(command, 0, "", "")

    port_results = [True, False]
    stack = DockerComposeStack(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=run_quiet,
        compose_runner=run_compose,
        health_checker=lambda url: True,
        port_checker=lambda host, port: port_results.pop(0),
    )

    timing.enable()
    try:
        stack.start()
        timing.mark("operational_ready")
        timing.mark("process.exit")
        report = timing.render()
    finally:
        timing.disable()

    assert quiet_calls == []
    assert compose_calls == [
        [
            "docker",
            "compose",
            "--progress",
            "json",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "--profile",
            "remote",
            "down",
            "--remove-orphans",
            "-v",
        ],
        [
            "docker",
            "compose",
            "--progress",
            "json",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "up",
            "-d",
        ],
    ]
    expected_details = [
        "stack.compose.network_create",
        "stack.compose.volume_create",
        "stack.compose.db_create",
        "stack.compose.server_create",
        "stack.compose.db_start",
        "stack.compose.db_wait_healthy",
        "stack.compose.server_start",
    ]
    compose_detail_rows = [
        line.split(maxsplit=1)[0]
        for line in report.splitlines()
        if line.startswith("stack.compose.")
    ]
    assert compose_detail_rows == expected_details
    assert report.index("stack.compose_up") < report.index(expected_details[0])
    assert report.index(expected_details[-1]) < report.index("stack.wait_control_api")
    assert "Slowest startup detail: stack.compose." in report


def test_stack_start_closes_compose_detail_when_progress_reports_error(
    tmp_path: Path,
) -> None:
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")

    def run_compose(command, *, on_event) -> subprocess.CompletedProcess:
        if "down" in command:
            return subprocess.CompletedProcess(command, 0, "", "")
        resource_id = "Container project-hanabi-live-db-1"
        on_event(
            stack_module.ComposeProgressEvent(
                resource_id=resource_id,
                status="Working",
                text="Waiting",
                observed_ns=time.perf_counter_ns(),
            )
        )
        on_event(
            stack_module.ComposeProgressEvent(
                resource_id=resource_id,
                status="Error",
                text="dependency failed to start: container is unhealthy",
                observed_ns=time.perf_counter_ns(),
            )
        )
        return subprocess.CompletedProcess(
            command,
            1,
            "dependency failed to start: container is unhealthy\n",
            "",
        )

    stack = DockerComposeStack(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=lambda command: subprocess.CompletedProcess(command, 0, "", ""),
        compose_runner=run_compose,
        port_checker=lambda host, port: True,
    )

    timing.enable()
    try:
        with pytest.raises(DockerStackError, match="container is unhealthy"):
            stack.start()
        report = timing.render()
    finally:
        timing.disable()

    assert "stack.compose.db_wait_healthy" in report


def test_stack_stop_streams_supported_resource_timing(
    tmp_path: Path, monkeypatch
) -> None:
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    compose_calls: list[list[str]] = []
    progress = [
        (
            "Container project-hanabi-live-server-1",
            "Working",
            "Stopping",
            1_004_000_000,
        ),
        (
            "Container project-hanabi-live-db-1",
            "Working",
            "Stopping",
            1_005_000_000,
        ),
        (
            "Container project-cloudflared-1",
            "Working",
            "Stopping",
            1_006_000_000,
        ),
        (
            "Container project-untracked-1",
            "Working",
            "Stopping",
            1_007_000_000,
        ),
        ("Container project-cloudflared-1", "Done", "Stopped", 1_008_000_000),
        ("Container project-hanabi-live-db-1", "Done", "Stopped", 1_009_000_000),
        (
            "Container project-hanabi-live-server-1",
            "Done",
            "Stopped",
            1_014_000_000,
        ),
        (
            "Container project-hanabi-live-server-1",
            "Working",
            "Removing",
            1_015_000_000,
        ),
        (
            "Container project-hanabi-live-db-1",
            "Working",
            "Removing",
            1_016_000_000,
        ),
        (
            "Container project-cloudflared-1",
            "Working",
            "Removing",
            1_017_000_000,
        ),
        ("Network project_default", "Working", "Removing", 1_018_000_000),
        (
            "Volume project_hanabi_live_pgdata",
            "Working",
            "Removing",
            1_019_000_000,
        ),
        (
            "Container project-hanabi-live-server-1",
            "Done",
            "Removed",
            1_020_000_000,
        ),
        (
            "Container project-hanabi-live-db-1",
            "Done",
            "Removed",
            1_021_000_000,
        ),
        (
            "Container project-cloudflared-1",
            "Done",
            "Removed",
            1_022_000_000,
        ),
        (
            "Volume project_hanabi_live_pgdata",
            "Done",
            "Removed",
            1_023_000_000,
        ),
        (
            "Network project_default",
            "Warning",
            "Resource is still in use",
            1_024_000_000,
        ),
    ]

    def run_compose(command, *, on_event) -> subprocess.CompletedProcess:
        compose_calls.append(command)
        for resource_id, status, text, observed_ns in progress:
            on_event(
                stack_module.ComposeProgressEvent(
                    resource_id=resource_id,
                    status=status,
                    text=text,
                    observed_ns=observed_ns,
                )
            )
        return subprocess.CompletedProcess(command, 0, "compose output\n", "")

    clock_values = iter(
        [
            1_000_000_000,
            1_001_000_000,
            1_002_000_000,
            1_003_000_000,
            1_025_000_000,
            1_026_000_000,
            1_027_000_000,
        ]
    )
    monkeypatch.setattr(timing.time, "perf_counter_ns", lambda: next(clock_values))
    stack = DockerComposeStack(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=lambda command: (_ for _ in ()).throw(
            AssertionError(f"unexpected quiet command: {command}")
        ),
        compose_runner=run_compose,
    )

    timing.enable()
    try:
        timing.mark("operational_ready")
        with timing.span("shutdown.stack"):
            stack.stop()
        timing.mark("process.exit")
        report = timing.render()
    finally:
        timing.disable()

    assert compose_calls == [
        [
            "docker",
            "compose",
            "--progress",
            "json",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "--profile",
            "remote",
            "down",
            "--remove-orphans",
            "-v",
        ]
    ]
    expected_details = [
        "stack.compose.server_stop",
        "stack.compose.db_stop",
        "stack.compose.cloudflared_stop",
        "stack.compose.server_remove",
        "stack.compose.db_remove",
        "stack.compose.cloudflared_remove",
        "stack.compose.network_remove",
        "stack.compose.volume_remove",
    ]
    detail_rows = [
        line.split(maxsplit=1)[0]
        for line in report.splitlines()
        if line.startswith("stack.compose.")
        and not line.startswith("stack.compose_down")
    ]
    assert detail_rows == expected_details
    server_stop = next(
        line
        for line in report.splitlines()
        if line.startswith("stack.compose.server_stop")
    )
    assert server_stop.split() == ["stack.compose.server_stop", "0.004s", "0.010s"]
    assert "project-untracked" not in report


def test_compose_server_image_matches_live_stack_assumptions() -> None:
    dockerfile = Path("docker/hanabi-live.Dockerfile").read_text(encoding="utf-8")

    assert "ARG NODE_MAJOR=22" in dockerfile
    assert "FROM node:${NODE_MAJOR}-bookworm AS client" in dockerfile
    assert "npm install --ignore-scripts" in dockerfile
    assert "packages/client/build_client.sh" in dockerfile
    assert "cat public/js/bundles/version.txt" in dockerfile
    assert "public/js/bundles/main.${version}.min.js" in dockerfile
    assert "public/js/bundles/main.min.js" in dockerfile
    assert (
        "COPY third_party/hanabi-live/packages/server/src/json/ "
        "packages/server/src/json/"
    ) in dockerfile
    assert "FROM debian:bookworm-slim AS server" in dockerfile
    assert "ca-certificates git wget" in dockerfile
    assert "FROM alpine" not in dockerfile
    assert "libc6-compat" not in dockerfile


def test_repo_server_container_uses_init_and_direct_execution() -> None:
    compose_file = Path("docker-compose.hanabi-live.yml")
    compose = yaml.safe_load(compose_file.read_text(encoding="utf-8"))
    dockerfile = Path("docker/hanabi-live.Dockerfile").read_text(encoding="utf-8")

    server = compose["services"]["hanabi-live-server"]

    assert server["init"] is True
    assert "command" not in server
    assert 'ENTRYPOINT ["/root/hanabi-live/hanabi-live"]' in dockerfile
    assert 'ENTRYPOINT ["/bin/sh"]' not in dockerfile
    assert 'CMD ["-c", "/root/hanabi-live/hanabi-live"]' not in dockerfile


def test_repo_compose_file_does_not_require_host_env_for_vanilla_stack() -> None:
    compose_file = Path("docker-compose.hanabi-live.yml")
    text = compose_file.read_text(encoding="utf-8")

    assert "${HANABI_LIVE_ADMIN_TOKEN:?" not in text


def test_makefile_exposes_only_compose_hanabi_live_runner_targets() -> None:
    makefile = Path("Makefile").read_text(encoding="utf-8")

    assert ".PHONY:" in makefile
    assert "hanabi-live-go-test" in makefile
    assert "hanabi-live-compose-up" in makefile
    assert "hanabi-live-compose-down" in makefile
    assert (
        "cd third_party/hanabi-live/server/src && ../../../../scripts/hanabi_live_go.sh test . -run TestResearchControlAPI -count=1"
        in makefile
    )
    assert (
        "$(DOCKER) compose --env-file $(HANABI_LIVE_ENV) -f docker-compose.hanabi-live.yml"
        in makefile
    )
    assert "$(HANABI_LIVE_COMPOSE) up -d --build" in makefile
    assert "$(HANABI_LIVE_COMPOSE) --profile remote down --remove-orphans -v" in makefile
    assert "hanabi-live-native-up" not in makefile
    assert "hanabi-live-native-api" not in makefile
    assert "hanabi-live-native-down" not in makefile
    assert "scripts/hanabi_live_native.sh" not in makefile


def test_native_hanabi_live_runner_surfaces_are_removed() -> None:
    assert not hasattr(stack_module, "NativeHanabiLiveStack")
    assert not Path("scripts/hanabi_live_native.sh").exists()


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


def test_repo_compose_database_health_requires_initialized_schema_over_tcp() -> None:
    compose_file = Path("docker-compose.hanabi-live.yml")
    compose = yaml.safe_load(compose_file.read_text(encoding="utf-8"))

    database = compose["services"]["hanabi-live-db"]

    assert database["healthcheck"]["test"] == [
        "CMD-SHELL",
        (
            'PGPASSWORD="$${DB_PASSWORD:-1234567890}" '
            'psql -h 127.0.0.1 -U "$${DB_USER:-hanabiuser}" '
            '-d "$${DB_NAME:-hanabi}" -tAc '
            "\"SELECT 1 FROM metadata WHERE name = 'test_key' "
            "AND value = 'test_value';\" | grep -qx 1"
        ),
    ]


def test_repo_compose_healthchecks_poll_quickly_only_during_startup() -> None:
    compose_file = Path("docker-compose.hanabi-live.yml")
    compose = yaml.safe_load(compose_file.read_text(encoding="utf-8"))

    for service_name in ("hanabi-live-db", "hanabi-live-server"):
        healthcheck = compose["services"][service_name]["healthcheck"]
        assert healthcheck["start_interval"] == "100ms"
        assert healthcheck["start_period"] == "60s"
        assert healthcheck["interval"] == "5s"


def test_repo_compose_server_waits_for_healthy_database() -> None:
    compose_file = Path("docker-compose.hanabi-live.yml")
    compose = yaml.safe_load(compose_file.read_text(encoding="utf-8"))

    server = compose["services"]["hanabi-live-server"]

    assert server["depends_on"] == {
        "hanabi-live-db": {"condition": "service_healthy"}
    }


def test_repo_compose_control_api_lives_in_hanabi_live_server() -> None:
    compose_file = Path("docker-compose.hanabi-live.yml")
    compose = yaml.safe_load(compose_file.read_text(encoding="utf-8"))

    assert "research-control" not in compose["services"]
    server = compose["services"]["hanabi-live-server"]
    assert server["environment"]["HANABI_LIVE_ADMIN_TOKEN"] == (
        "${HANABI_LIVE_ADMIN_TOKEN:-local-dev-admin-token}"
    )
    assert server["environment"]["LOCALHOST_HOST"] == "0.0.0.0"
    assert "./configs/hanabi_live/hanabi-live.local.env:/root/hanabi-live/.env:ro" in (
        server["volumes"]
    )
    assert compose["volumes"] == {"hanabi_live_pgdata": None}


def test_hanabi_live_fork_keeps_localhost_control_api_bind_configurable() -> None:
    source = Path("third_party/hanabi-live/server/src/http_localhost.go").read_text(
        encoding="utf-8"
    )

    assert 'host := os.Getenv("LOCALHOST_HOST")' in source
    assert 'host = "127.0.0.1"' in source
    assert 'Addr:         host + ":" + strconv.Itoa(port)' in source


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


def test_shared_willflame_runtime_uses_init_for_extended_player_services() -> None:
    compose_file = Path("docker-compose.hanabi-live.yml")
    compose = yaml.safe_load(compose_file.read_text(encoding="utf-8"))

    assert compose["services"]["willflame-runtime"]["init"] is True


def test_repo_database_uses_clean_fast_shutdown() -> None:
    compose_file = Path("docker-compose.hanabi-live.yml")
    compose = yaml.safe_load(compose_file.read_text(encoding="utf-8"))

    assert compose["services"]["hanabi-live-db"]["stop_signal"] == "SIGINT"


def test_repo_services_retain_compose_default_stop_grace_period() -> None:
    compose_file = Path("docker-compose.hanabi-live.yml")
    compose = yaml.safe_load(compose_file.read_text(encoding="utf-8"))

    for service in compose["services"].values():
        assert "stop_grace_period" not in service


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
        "http://hanabi-live-server:80",
    ]
    assert "ports" not in service
    assert "8081" not in yaml.safe_dump(service)
    assert "host.docker.internal" not in yaml.safe_dump(service)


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
        compose_runner=_as_compose_runner(runner),
        health_checker=lambda url: False,
        port_checker=lambda host, port: True,
        startup_timeout_seconds=0,
    )

    with pytest.raises(DockerHealthError, match="Health check failed"):
        stack.start()

    assert calls == [
        [
            "docker",
            "compose",
            "--progress",
            "json",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "--profile",
            "remote",
            "down",
            "--remove-orphans",
            "-v",
        ],
        [
            "docker",
            "compose",
            "--progress",
            "json",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "up",
            "-d",
        ],
    ]


def test_stack_stop_can_skip_remote_profile_and_orphan_removal(
    tmp_path: Path,
) -> None:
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
        compose_runner=_as_compose_runner(runner),
    )

    stack.stop(include_remote_profile=False, remove_orphans=False)

    assert calls == [
        [
            "docker",
            "compose",
            "--progress",
            "json",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "down",
            "-v",
        ]
    ]


def test_stack_waits_for_control_api_health_after_compose_up(tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    calls: list[list[str]] = []
    sleeps: list[float] = []
    clock = 0.0
    port_results = [True, False, False]
    health_results = [False, True]

    def sleep(seconds: float) -> None:
        nonlocal clock
        sleeps.append(seconds)
        clock += seconds

    def runner(command: list[str]) -> subprocess.CompletedProcess:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    stack = DockerComposeStack(
        compose_file=compose_file,
        env_file=env_file,
        control_port=8081,
        command_runner=runner,
        compose_runner=_as_compose_runner(runner),
        health_checker=lambda url: health_results.pop(0),
        port_checker=lambda host, port: port_results.pop(0),
        startup_timeout_seconds=2,
        poll_interval_seconds=0.5,
        sleep=sleep,
        monotonic=lambda: clock,
    )

    stack.start()

    assert sleeps == [0.5]
    assert health_results == []
    assert calls == [
        [
            "docker",
            "compose",
            "--progress",
            "json",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "--profile",
            "remote",
            "down",
            "--remove-orphans",
            "-v",
        ],
        [
            "docker",
            "compose",
            "--progress",
            "json",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "up",
            "-d",
        ],
    ]


def test_stack_detects_existing_compose_services_before_start(tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    calls: list[list[str]] = []

    stack = DockerComposeStack(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=lambda command: calls.append(command)
        or subprocess.CompletedProcess(command, 0, "container-123\n", ""),
    )

    assert stack.has_existing_services()
    assert calls == [
        [
            "docker",
            "compose",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "--profile",
            "remote",
            "ps",
            "-a",
            "-q",
        ]
    ]


def test_stack_start_reuses_compose_images_by_default(tmp_path: Path) -> None:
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
        compose_runner=_as_compose_runner(runner),
        health_checker=lambda url: True,
        port_checker=lambda host, port: [True, False][len(calls) - 1],
    )

    stack.start()

    assert calls == [
        [
            "docker",
            "compose",
            "--progress",
            "json",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "--profile",
            "remote",
            "down",
            "--remove-orphans",
            "-v",
        ],
        [
            "docker",
            "compose",
            "--progress",
            "json",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "up",
            "-d",
        ],
    ]


def test_stack_build_builds_compose_images_on_demand(tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    calls: list[list[str]] = []

    stack = DockerComposeStack(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=lambda command: calls.append(command)
        or subprocess.CompletedProcess(command, 0, "", ""),
    )

    stack.build()

    assert calls == [
        [
            "docker",
            "compose",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "build",
        ]
    ]


def test_stack_build_reports_compose_failures(tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")

    stack = DockerComposeStack(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=lambda command: subprocess.CompletedProcess(
            command,
            1,
            "",
            "network unavailable",
        ),
    )

    with pytest.raises(
        DockerStackError,
        match="Docker Compose build failed: network unavailable",
    ):
        stack.build()


def test_http_health_check_treats_remote_disconnect_as_not_ready(
    monkeypatch,
) -> None:
    def disconnected(*_args, **_kwargs):
        raise http.client.RemoteDisconnected("Remote end closed connection")

    monkeypatch.setattr(stack_module.request, "urlopen", disconnected)

    assert stack_module._http_health_check("http://127.0.0.1:8081/health") is False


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

    def runner(command: list[str]) -> subprocess.CompletedProcess:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    stack = DockerComposeStack(
        compose_file=compose_file,
        env_file=env_file,
        control_port=8081,
        command_runner=runner,
        compose_runner=_as_compose_runner(runner),
        health_checker=lambda url: url == "http://127.0.0.1:8081/health",
        port_checker=lambda host, port: port_results.pop(0),
    )

    stack.start()

    assert calls == [
        [
            "docker",
            "compose",
            "--progress",
            "json",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "--profile",
            "remote",
            "down",
            "--remove-orphans",
            "-v",
        ],
        [
            "docker",
            "compose",
            "--progress",
            "json",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "up",
            "-d",
        ],
    ]


def test_stack_start_reports_constituent_lifecycle_phases(tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    port_results = [True, False]

    def runner(command: list[str]) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(command, 0, "", "")

    stack = DockerComposeStack(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=runner,
        compose_runner=_as_compose_runner(runner),
        health_checker=lambda url: url == "http://127.0.0.1:8081/health",
        port_checker=lambda host, port: port_results.pop(0),
    )

    timing.enable()
    try:
        stack.start()
        timing.mark("operational_ready")
        timing.mark("process.exit")
        report = timing.render()
    finally:
        timing.disable()

    phase_offsets = [
        report.index("stack.preflight"),
        report.index("stack.stop_existing"),
        report.index("stack.compose_up"),
        report.index("stack.wait_control_api"),
    ]
    assert phase_offsets == sorted(phase_offsets)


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
        compose_runner=_as_compose_runner(runner),
    )

    stack.stop()

    assert calls == [
        [
            "docker",
            "compose",
            "--progress",
            "json",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "--profile",
            "remote",
            "down",
            "--remove-orphans",
            "-v",
        ]
    ]

"""Preserved stack scenarios."""

from __future__ import annotations
import http.client
import json
import os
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
    DockerStackOwnershipError,
    _project_resource_ids,
)


from tests.src.hanabi_live.stack_test_support import (
    _as_compose_runner,
    _compose_service_lookup_command,
    _stable_stack_source_fingerprint,
    _stack_start_reports_compose_progress_as_nested_semantic_spans_progress,
    _stack_start_reports_compose_progress_as_nested_semantic_spans_expected_outcome,
    _stack_start_reports_compose_progress_as_nested_semantic_spans_expected_details,
    _stack_start_reports_compose_progress_as_nested_semantic_spans_compose_detail_rows,
    _stack_stop_streams_supported_resource_timing_progress,
    _stack_stop_streams_supported_resource_timing_expected_outcome,
    _stack_stop_streams_supported_resource_timing_clock_values,
    _stack_stop_streams_supported_resource_timing_expected_details,
    _stack_stop_streams_supported_resource_timing_stack,
    _stack_stop_streams_supported_resource_timing_detail_rows,
    _stack_reports_health_check_failures_expected_outcome,
    _stack_waits_for_control_api_health_after_compose_up_expected_outcome,
    _stack_ownership_blocks_a_second_project_owner_until_stop_child,
    _stack_builds_and_verifies_the_current_vendored_source_fingerprint_expected_outcome,
    _stack_rejects_a_stale_built_source_label_and_releases_owner_expected_outcome,
    _stack_start_retries_once_after_owned_compose_name_collision_expected_retry_lifecycle,
    _stack_cleans_existing_services_even_when_control_api_is_already_healthy_expected_outcome,
    _make_stack_builds_and_verifies_the_current_vendored_source_fingerprint_run_quiet,
    _make_stack_rejects_a_stale_built_source_label_and_releases_owner_run_quiet,
)

def test_repo_compose_file_builds_hanabi_live_targets_from_one_dockerfile() -> None:
    """Verify repo compose file builds hanabi live targets from one dockerfile using the scenario doubles.
    """
    # Exercise the repo compose file builds hanabi live targets from one dockerfile scenario
    # and check its observable outcome.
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
    """Verify hanabi live docker context excludes host build outputs using the scenario doubles.
    """
    # Exercise the hanabi live docker context excludes host build outputs scenario and check
    # its observable outcome.
    patterns = Path(".dockerignore").read_text(encoding="utf-8").splitlines()

    assert ".git" in patterns
    assert "**/node_modules/" in patterns
    assert "artifacts/" in patterns
    assert "third_party/hanabi-live/.git" in patterns
    assert "third_party/hanabi-live/.husky/_/" in patterns
    assert "third_party/hanabi-live/hanabi-live" in patterns
    assert "third_party/hanabi-live/logs/" in patterns
    assert "third_party/hanabi-live/packages/data/src/version.js" in patterns
    assert "third_party/hanabi-live/public/js/bundles/*" in patterns
    assert "third_party/hanabi-live/public/css/main.*.min.css" in patterns


def test_compose_server_revision_matches_vendored_hanabi_live_commit() -> None:
    """Verify compose server revision matches vendored hanabi live commit using the scenario doubles.
    """
    # Exercise the compose server revision matches vendored hanabi live commit scenario and
    # check its observable outcome.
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
    """Verify default stack command runner captures successful command output using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the default stack command runner captures successful command output scenario
    # and check its observable outcome.
    calls: list[dict] = []

    def fake_run(command, **kwargs):
        """Exercise fake run at the test boundary.

        Args:
            command: Command supplied by the production runner.
            kwargs: Keyword values forwarded by the caller.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the fake run behavior used by this scenario.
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


def test_compose_server_image_matches_live_stack_assumptions() -> None:
    """Verify compose server image matches live stack assumptions using the scenario doubles.
    """
    # Exercise the compose server image matches live stack assumptions scenario and check
    # its observable outcome.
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
    """Verify repo server container uses init and direct execution using the scenario doubles.
    """
    # Exercise the repo server container uses init and direct execution scenario and check
    # its observable outcome.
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
    """Verify repo compose file does not require host env for vanilla stack using the scenario doubles.
    """
    # Exercise the repo compose file does not require host env for vanilla stack scenario
    # and check its observable outcome.
    compose_file = Path("docker-compose.hanabi-live.yml")
    text = compose_file.read_text(encoding="utf-8")

    assert "${HANABI_LIVE_ADMIN_TOKEN:?" not in text


def test_makefile_exposes_only_compose_hanabi_live_runner_targets() -> None:
    """Verify makefile exposes only compose hanabi live runner targets using the scenario doubles.
    """
    # Exercise the makefile exposes only compose hanabi live runner targets scenario and
    # check its observable outcome.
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
    assert (
        "$(HANABI_LIVE_COMPOSE) --profile remote down --remove-orphans -v" in makefile
    )
    assert "hanabi-live-native-up" not in makefile
    assert "hanabi-live-native-api" not in makefile
    assert "hanabi-live-native-down" not in makefile
    assert "scripts/hanabi_live_native.sh" not in makefile


def test_native_hanabi_live_runner_surfaces_are_removed() -> None:
    """Verify native hanabi live runner surfaces are removed using the scenario doubles.
    """
    # Exercise the native hanabi live runner surfaces are removed scenario and check its
    # observable outcome.
    assert not hasattr(stack_module, "NativeHanabiLiveStack")
    assert not Path("scripts/hanabi_live_native.sh").exists()


def test_client_build_dependencies_exclude_legacy_criticalcss_chain() -> None:
    """Verify client build dependencies exclude legacy criticalcss chain using the scenario doubles.
    """
    # Exercise the client build dependencies exclude legacy criticalcss chain scenario and
    # check its observable outcome.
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
    css_builder = Path(
        "third_party/hanabi-live/packages/client/build_css.cjs"
    ).read_text(encoding="utf-8")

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
    assert 'node "$DIR/build_css.cjs"' in build_script
    assert "npx grunt" not in build_script
    assert "grunt-criticalcss" not in build_script
    assert "clean-css" in css_builder


def test_hanabi_live_defaults_to_keldon_mode_everywhere() -> None:
    """Verify hanabi live defaults to keldon mode everywhere using the scenario doubles.
    """
    # Exercise the hanabi live defaults to keldon mode everywhere scenario and check its
    # observable outcome.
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
    """Verify research magic join token is tab scoped through websocket using the scenario doubles.
    """
    # Exercise the research magic join token is tab scoped through websocket scenario and
    # check its observable outcome.
    websocket_init = Path(
        "third_party/hanabi-live/packages/client/src/websocketInit.ts"
    ).read_text(encoding="utf-8")
    login = Path(
        "third_party/hanabi-live/packages/client/src/lobby/login.ts"
    ).read_text(encoding="utf-8")
    url_parser = Path(
        "third_party/hanabi-live/packages/client/src/lobby/url.ts"
    ).read_text(encoding="utf-8")

    assert 'urlParams.get("researchMagicJoin")' in websocket_init
    assert "researchMagicJoin=${encodeURIComponent(researchMagicJoin)}" in (
        websocket_init
    )
    assert 'urlParams.has("researchMagicJoin")' in login
    assert 'urlParams.has("researchMagicJoin")' in url_parser


def test_hanabi_live_fork_exposes_cloudflare_tunnel_websocket_health() -> None:
    """Verify hanabi live fork exposes cloudflare tunnel websocket health using the scenario doubles.
    """
    # Exercise the hanabi live fork exposes cloudflare tunnel websocket health scenario and
    # check its observable outcome.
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
    """Verify hanabi live fork rejects retired tunnel websocket hosts using the scenario doubles.
    """
    # Exercise the hanabi live fork rejects retired tunnel websocket hosts scenario and
    # check its observable outcome.
    checked_paths = [
        Path("third_party/hanabi-live/packages/client/src/websocketHost.ts"),
    ]

    for path in checked_paths:
        text = path.read_text(encoding="utf-8")
        assert "localhost.run" not in text
        assert "lhr.life" not in text


def test_hanabi_live_go_wrapper_runs_go_inside_docker() -> None:
    """Verify hanabi live go wrapper runs go inside docker using the scenario doubles.
    """
    # Exercise the hanabi live go wrapper runs go inside docker scenario and check its
    # observable outcome.
    wrapper = Path("scripts/hanabi_live_go.sh").read_text(encoding="utf-8")

    assert "set -Eeuo pipefail" in wrapper
    assert 'GO_IMAGE="${HANABI_LIVE_GO_IMAGE:-golang:1.17-buster}"' in wrapper
    assert (
        'CACHE_DIR="${HANABI_LIVE_GO_CACHE_DIR:-$ROOT_DIR/.local/hanabi-live-go-cache}"'
        in wrapper
    )
    assert "docker run" in wrapper
    assert '--workdir "$CONTAINER_WORKDIR"' in wrapper
    assert 'go "$@"' in wrapper


def test_repo_compose_file_marks_hanabi_live_server_healthy() -> None:
    """Verify repo compose file marks hanabi live server healthy using the scenario doubles.
    """
    # Exercise the repo compose file marks hanabi live server healthy scenario and check its
    # observable outcome.
    compose_file = Path("docker-compose.hanabi-live.yml")
    compose = yaml.safe_load(compose_file.read_text(encoding="utf-8"))

    server = compose["services"]["hanabi-live-server"]

    assert server["healthcheck"]["test"] == [
        "CMD-SHELL",
        "wget -q --spider http://127.0.0.1:80/public/js/bundles/main.min.js",
    ]


def test_repo_compose_database_health_requires_initialized_schema_over_tcp() -> None:
    """Verify repo compose database health requires initialized schema over tcp using the scenario doubles.
    """
    # Exercise the repo compose database health requires initialized schema over tcp
    # scenario and check its observable outcome.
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
    """Verify repo compose healthchecks poll quickly only during startup using the scenario doubles.
    """
    # Exercise the repo compose healthchecks poll quickly only during startup scenario and
    # check its observable outcome.
    compose_file = Path("docker-compose.hanabi-live.yml")
    compose = yaml.safe_load(compose_file.read_text(encoding="utf-8"))

    for service_name in ("hanabi-live-db", "hanabi-live-server"):
        healthcheck = compose["services"][service_name]["healthcheck"]
        assert healthcheck["start_interval"] == "100ms"
        assert healthcheck["start_period"] == "60s"
        assert healthcheck["interval"] == "5s"


def test_repo_compose_server_waits_for_healthy_database() -> None:
    """Verify repo compose server waits for healthy database using the scenario doubles.
    """
    # Exercise the repo compose server waits for healthy database scenario and check its
    # observable outcome.
    compose_file = Path("docker-compose.hanabi-live.yml")
    compose = yaml.safe_load(compose_file.read_text(encoding="utf-8"))

    server = compose["services"]["hanabi-live-server"]

    assert server["depends_on"] == {"hanabi-live-db": {"condition": "service_healthy"}}


def test_repo_compose_control_api_lives_in_hanabi_live_server() -> None:
    """Verify repo compose control api lives in hanabi live server using the scenario doubles.
    """
    # Exercise the repo compose control api lives in hanabi live server scenario and check
    # its observable outcome.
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
    """Verify hanabi live fork keeps localhost control api bind configurable using the scenario doubles.
    """
    # Exercise the hanabi live fork keeps localhost control api bind configurable scenario
    # and check its observable outcome.
    source = Path("third_party/hanabi-live/server/src/http_localhost.go").read_text(
        encoding="utf-8"
    )

    assert 'host := os.Getenv("LOCALHOST_HOST")' in source
    assert 'host = "127.0.0.1"' in source
    assert 'Addr:         host + ":" + strconv.Itoa(port)' in source


def test_repo_compose_file_defines_shared_willflame_runtime_template() -> None:
    """Verify repo compose file defines shared willflame runtime template using the scenario doubles.
    """
    # Exercise the repo compose file defines shared willflame runtime template scenario and
    # check its observable outcome.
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
    """Verify shared willflame runtime uses init for extended player services using the scenario doubles.
    """
    # Exercise the shared willflame runtime uses init for extended player services scenario
    # and check its observable outcome.
    compose_file = Path("docker-compose.hanabi-live.yml")
    compose = yaml.safe_load(compose_file.read_text(encoding="utf-8"))

    assert compose["services"]["willflame-runtime"]["init"] is True


def test_repo_database_uses_clean_fast_shutdown() -> None:
    """Verify repo database uses clean fast shutdown using the scenario doubles.
    """
    # Exercise the repo database uses clean fast shutdown scenario and check its observable
    # outcome.
    compose_file = Path("docker-compose.hanabi-live.yml")
    compose = yaml.safe_load(compose_file.read_text(encoding="utf-8"))

    assert compose["services"]["hanabi-live-db"]["stop_signal"] == "SIGINT"


def test_repo_services_retain_compose_default_stop_grace_period() -> None:
    """Verify repo services retain compose default stop grace period using the scenario doubles.
    """
    # Exercise the repo services retain compose default stop grace period scenario and check
    # its observable outcome.
    compose_file = Path("docker-compose.hanabi-live.yml")
    compose = yaml.safe_load(compose_file.read_text(encoding="utf-8"))

    for service in compose["services"].values():
        assert "stop_grace_period" not in service


def test_repo_compose_file_defines_cloudflare_remote_sidecar() -> None:
    """Verify repo compose file defines cloudflare remote sidecar using the scenario doubles.
    """
    # Exercise the repo compose file defines cloudflare remote sidecar scenario and check
    # its observable outcome.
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


def test_http_health_check_treats_remote_disconnect_as_not_ready(
    monkeypatch,
) -> None:
    """Verify http health check treats remote disconnect as not ready using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the http health check treats remote disconnect as not ready scenario and
    # check its observable outcome.
    def disconnected(*_args, **_kwargs):
        """Exercise disconnected at the test boundary.

        Args:
            _args: Scenario value for args.
            _kwargs: Scenario value for kwargs.
        """
        # Reproduce the boundary failure that the caller must handle.
        raise http.client.RemoteDisconnected("Remote end closed connection")

    monkeypatch.setattr(stack_module.request, "urlopen", disconnected)

    assert stack_module._http_health_check("http://127.0.0.1:8081/health") is False

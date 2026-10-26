"""Preserved stack ownership scenarios."""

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

def test_stack_ownership_blocks_a_second_project_owner_until_stop(
    tmp_path: Path,
) -> None:
    """Verify stack ownership blocks a second project owner until stop using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the stack ownership blocks a second project owner until stop scenario and
    # check its observable outcome.
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")

    def build_stack(calls: list[list[str]]) -> DockerComposeStack:
        """Exercise build stack at the test boundary.

        Args:
            calls: Scenario value for calls.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the build stack behavior used by this scenario.
        port_results = iter((True, False))

        def runner(command: list[str]) -> subprocess.CompletedProcess:
            """Exercise runner at the test boundary.

            Args:
                command: Command supplied by the production runner.

            Returns:
                The value expected by this scenario's caller.
            """
            # Preserve the runner behavior used by this scenario.
            calls.append(command)
            return subprocess.CompletedProcess(command, 0, "", "")

        return DockerComposeStack(
            compose_file=compose_file,
            env_file=env_file,
            command_runner=runner,
            compose_runner=_as_compose_runner(runner),
            health_checker=lambda _url: True,
            port_checker=lambda _host, _port: next(port_results),
        )

    first_calls: list[list[str]] = []
    second_calls: list[list[str]] = []
    first = build_stack(first_calls)
    second = build_stack(second_calls)

    first.start()
    child = _stack_ownership_blocks_a_second_project_owner_until_stop_child(compose_file, env_file)
    assert f"already owned by PID {os.getpid()}" in child.stdout
    assert "pytest" in child.stdout
    assert second_calls == []

    first.stop()
    second.start()
    second.stop()


def test_stack_ownership_uses_top_level_compose_project_name(tmp_path: Path) -> None:
    """Verify stack ownership uses top level compose project name using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the stack ownership uses top level compose project name scenario and check
    # its observable outcome.
    first_dir = tmp_path / "first-checkout"
    second_dir = tmp_path / "second-checkout"
    first_dir.mkdir()
    second_dir.mkdir()
    compose_text = "name: Unified_Manual\nservices: {}\n"

    def build_stack(directory: Path, calls: list[list[str]]) -> DockerComposeStack:
        """Exercise build stack at the test boundary.

        Args:
            directory: Scenario value for directory.
            calls: Scenario value for calls.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the build stack behavior used by this scenario.
        compose_file = directory / "compose.yml"
        env_file = directory / "hanabi-live.env"
        compose_file.write_text(compose_text)
        env_file.write_text("HANABI_LIVE_PORT=1212\n")
        port_results = iter((True, False))

        def runner(command: list[str]) -> subprocess.CompletedProcess:
            """Exercise runner at the test boundary.

            Args:
                command: Command supplied by the production runner.

            Returns:
                The value expected by this scenario's caller.
            """
            # Preserve the runner behavior used by this scenario.
            calls.append(command)
            return subprocess.CompletedProcess(command, 0, "", "")

        return DockerComposeStack(
            compose_file=compose_file,
            env_file=env_file,
            command_runner=runner,
            compose_runner=_as_compose_runner(runner),
            health_checker=lambda _url: True,
            port_checker=lambda _host, _port: next(port_results),
        )

    first_calls: list[list[str]] = []
    second_calls: list[list[str]] = []
    first = build_stack(first_dir, first_calls)
    second = build_stack(second_dir, second_calls)

    assert first.compose_project_name == "unified_manual"
    assert second.compose_project_name == "unified_manual"
    first.start()
    try:
        with pytest.raises(DockerStackError, match="already owned"):
            second.start()
        assert second_calls == []
    finally:
        first.stop()


def test_stack_ownership_uses_compose_project_name_from_env_file(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify stack ownership uses compose project name from env file using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the stack ownership uses compose project name from env file scenario and
    # check its observable outcome.
    monkeypatch.delenv("COMPOSE_PROJECT_NAME", raising=False)
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n")
    env_file.write_text('COMPOSE_PROJECT_NAME="Unified_Manual"\n')

    stack = DockerComposeStack(compose_file=compose_file, env_file=env_file)

    assert stack.compose_project_name == "unified_manual"


def test_compose_commands_force_the_lock_project_identity(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify compose commands force the lock project identity using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the compose commands force the lock project identity scenario and check its
    # observable outcome.
    monkeypatch.delenv("COMPOSE_PROJECT_NAME", raising=False)
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("name: ${PROJECT_SUFFIX:-Unified_Manual}\nservices: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    commands: list[list[str]] = []

    def run(command: list[str]) -> subprocess.CompletedProcess:
        """Exercise run at the test boundary.

        Args:
            command: Command supplied by the production runner.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run behavior used by this scenario.
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    stack = DockerComposeStack(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=run,
    )

    stack.build()

    assert commands[0][0:4] == [
        "docker",
        "compose",
        "--project-name",
        stack.compose_project_name,
    ]
    assert "COMPOSE_PROJECT_NAME" not in os.environ


def test_stack_health_failure_cleans_partial_project_and_releases_owner(
    tmp_path: Path,
) -> None:
    """Verify stack health failure cleans partial project and releases owner using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the stack health failure cleans partial project and releases owner scenario
    # and check its observable outcome.
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    lifecycle: list[str] = []
    service_results = iter(("", ""))
    port_results = iter((True, False))

    def run_quiet(command: list[str]) -> subprocess.CompletedProcess:
        """Exercise run quiet at the test boundary.

        Args:
            command: Command supplied by the production runner.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run quiet behavior used by this scenario.
        assert "ps" in command
        lifecycle.append("inspect")
        return subprocess.CompletedProcess(command, 0, next(service_results), "")

    def run_compose(command: list[str], *, on_event) -> subprocess.CompletedProcess:
        """Exercise run compose at the test boundary.

        Args:
            command: Command supplied by the production runner.
            on_event: Callback receiving the simulated progress event.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run compose behavior used by this scenario.
        lifecycle.append("down" if "down" in command else "up")
        return subprocess.CompletedProcess(command, 0, "", "")

    failed = DockerComposeStack(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=run_quiet,
        compose_runner=run_compose,
        health_checker=lambda _url: False,
        port_checker=lambda _host, _port: next(port_results),
        startup_timeout_seconds=0,
    )

    with pytest.raises(DockerHealthError, match="Health check failed"):
        failed.start()

    assert lifecycle == ["inspect", "up", "down", "inspect"]

    replacement_calls: list[list[str]] = []
    replacement_port_results = iter((True, False))
    replacement = DockerComposeStack(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=lambda command: replacement_calls.append(command)
        or subprocess.CompletedProcess(command, 0, "", ""),
        compose_runner=_as_compose_runner(
            lambda command: replacement_calls.append(command)
            or subprocess.CompletedProcess(command, 0, "", "")
        ),
        health_checker=lambda _url: True,
        port_checker=lambda _host, _port: next(replacement_port_results),
    )
    replacement.start()
    replacement.stop()


def test_stack_keyboard_interrupt_cleans_partial_project_and_releases_owner(
    tmp_path: Path,
) -> None:
    """Verify stack keyboard interrupt cleans partial project and releases owner using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the stack keyboard interrupt cleans partial project and releases owner
    # scenario and check its observable outcome.
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    lifecycle: list[str] = []
    service_results = iter(("", ""))

    def run_quiet(command: list[str]) -> subprocess.CompletedProcess:
        """Exercise run quiet at the test boundary.

        Args:
            command: Command supplied by the production runner.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run quiet behavior used by this scenario.
        lifecycle.append("inspect")
        return subprocess.CompletedProcess(command, 0, next(service_results), "")

    def run_compose(command: list[str], *, on_event) -> subprocess.CompletedProcess:
        """Exercise run compose at the test boundary.

        Args:
            command: Command supplied by the production runner.
            on_event: Callback receiving the simulated progress event.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run compose behavior used by this scenario.
        if "down" in command:
            lifecycle.append("down")
            return subprocess.CompletedProcess(command, 0, "", "")
        lifecycle.append("up")
        raise KeyboardInterrupt

    stack = DockerComposeStack(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=run_quiet,
        compose_runner=run_compose,
        port_checker=lambda _host, _port: True,
    )

    with pytest.raises(KeyboardInterrupt):
        stack.start()

    assert lifecycle == ["inspect", "up", "down", "inspect"]

    replacement_calls: list[list[str]] = []
    replacement = DockerComposeStack(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=lambda command: replacement_calls.append(command)
        or subprocess.CompletedProcess(command, 0, "", ""),
        compose_runner=lambda command, *, on_event: replacement_calls.append(command)
        or subprocess.CompletedProcess(command, 0, "", ""),
    )
    replacement.stop()


def test_stack_port_failure_releases_owner_without_redundant_cleanup(
    tmp_path: Path,
) -> None:
    """Verify stack port failure releases owner without redundant cleanup using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the stack port failure releases owner without redundant cleanup scenario and
    # check its observable outcome.
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    lifecycle: list[str] = []

    def run_quiet(command: list[str]) -> subprocess.CompletedProcess:
        """Exercise run quiet at the test boundary.

        Args:
            command: Command supplied by the production runner.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run quiet behavior used by this scenario.
        lifecycle.append("inspect")
        return subprocess.CompletedProcess(command, 0, "", "")

    stack = DockerComposeStack(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=run_quiet,
        compose_runner=lambda command, *, on_event: (_ for _ in ()).throw(
            AssertionError(f"unexpected Compose command: {command}")
        ),
        port_checker=lambda _host, _port: False,
    )

    with pytest.raises(DockerStackError, match="is unavailable"):
        stack.start()

    assert lifecycle == ["inspect"]

    replacement = DockerComposeStack(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=lambda command: subprocess.CompletedProcess(
            command,
            0,
            "",
            "",
        ),
        compose_runner=lambda command, *, on_event: subprocess.CompletedProcess(
            command,
            0,
            "",
            "",
        ),
    )
    replacement.stop()


def test_stack_rejects_a_stale_built_source_label_and_releases_owner(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify stack rejects a stale built source label and releases owner using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the stack rejects a stale built source label and releases owner scenario and
    # check its observable outcome.
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services:\n  hanabi-live-server: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    lifecycle: list[str] = []

    monkeypatch.setattr(
        stack_module,
        "source_fingerprint",
        lambda _repo: "current-source",
    )
    monkeypatch.delenv("HANABI_LIVE_SOURCE_FINGERPRINT", raising=False)

    run_quiet = _make_stack_rejects_a_stale_built_source_label_and_releases_owner_run_quiet(lifecycle)

    def run_compose(command: list[str], *, on_event) -> subprocess.CompletedProcess:
        """Exercise run compose at the test boundary.

        Args:
            command: Command supplied by the production runner.
            on_event: Callback receiving the simulated progress event.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run compose behavior used by this scenario.
        lifecycle.append("down" if "down" in command else "up")
        return subprocess.CompletedProcess(command, 0, "", "")

    stack = DockerComposeStack(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=run_quiet,
        compose_runner=run_compose,
        port_checker=lambda _host, _port: True,
        startup_timeout_seconds=0,
    )

    with pytest.raises(DockerStackError, match="built source fingerprint mismatch"):
        stack.start()

    _stack_rejects_a_stale_built_source_label_and_releases_owner_expected_outcome(lifecycle)
    assert "HANABI_LIVE_SOURCE_FINGERPRINT" not in os.environ

    replacement = DockerComposeStack(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=lambda command: subprocess.CompletedProcess(
            command,
            0,
            "",
            "",
        ),
        compose_runner=lambda command, *, on_event: subprocess.CompletedProcess(
            command,
            0,
            "",
            "",
        ),
    )
    replacement.stop()


def test_stack_cleans_orphaned_project_resources_without_service_containers(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify stack cleans orphaned project resources without service containers using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the stack cleans orphaned project resources without service containers
    # scenario and check its observable outcome.
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    lifecycle: list[str] = []
    orphan_results = iter(
        (frozenset({"network:project_default"}), frozenset(), frozenset())
    )
    port_results = iter((True, False))

    monkeypatch.setattr(
        stack_module,
        "_project_resource_ids",
        lambda _runner, _project: next(orphan_results),
    )

    def run_quiet(command: list[str]) -> subprocess.CompletedProcess:
        """Exercise run quiet at the test boundary.

        Args:
            command: Command supplied by the production runner.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run quiet behavior used by this scenario.
        assert "ps" in command
        lifecycle.append("inspect")
        return subprocess.CompletedProcess(command, 0, "", "")

    def run_compose(command: list[str], *, on_event) -> subprocess.CompletedProcess:
        """Exercise run compose at the test boundary.

        Args:
            command: Command supplied by the production runner.
            on_event: Callback receiving the simulated progress event.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run compose behavior used by this scenario.
        lifecycle.append("down" if "down" in command else "up")
        return subprocess.CompletedProcess(command, 0, "", "")

    stack = DockerComposeStack(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=run_quiet,
        compose_runner=run_compose,
        health_checker=lambda _url: True,
        port_checker=lambda _host, _port: next(port_results),
    )

    stack.start()
    stack.stop()

    assert lifecycle == ["inspect", "down", "inspect", "up", "down", "inspect"]


def test_project_resource_lookup_uses_compose_ownership_labels() -> None:
    """Verify project resource lookup uses compose ownership labels using the scenario doubles.
    """
    # Exercise the project resource lookup uses compose ownership labels scenario and check
    # its observable outcome.
    calls: list[list[str]] = []
    results = iter(("network-id\n", "volume-name\n"))

    def run(command: list[str]) -> subprocess.CompletedProcess:
        """Exercise run at the test boundary.

        Args:
            command: Command supplied by the production runner.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run behavior used by this scenario.
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, next(results), "")

    assert _project_resource_ids(run, "unified_manual") == frozenset(
        {"network:network-id", "volume:volume-name"}
    )
    assert calls == [
        [
            "docker",
            "network",
            "ls",
            "--filter",
            "label=com.docker.compose.project=unified_manual",
            "-q",
        ],
        [
            "docker",
            "volume",
            "ls",
            "--filter",
            "label=com.docker.compose.project=unified_manual",
            "-q",
        ],
    ]


@pytest.mark.parametrize("retry_succeeds", [True, False])
def test_stack_start_retries_once_after_owned_compose_name_collision(tmp_path: Path, retry_succeeds: bool) -> None:
    """Verify stack start retries once after owned compose name collision using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        retry_succeeds: Scenario value for retry succeeds.
    """
    # Exercise the stack start retries once after owned compose name collision scenario and
    # check its observable outcome.
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services:\n  research-db: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    lifecycle: list[str] = []
    service_results = iter(("", "", ""))
    collision_inspections = 0
    up_attempts = 0
    port_results = iter((True, False))
    stack: DockerComposeStack

    def run_quiet(command: list[str]) -> subprocess.CompletedProcess:
        """Exercise run quiet at the test boundary.

        Args:
            command: Command supplied by the production runner.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run quiet behavior used by this scenario.
        nonlocal collision_inspections
        if command[:2] == ["docker", "inspect"]:
            collision_inspections += 1
            lifecycle.append('collision_inspect' if collision_inspections == 1 else 'collision_verify')
            if collision_inspections == 1:
                labels = {'com.docker.compose.project': stack.compose_project_name, 'com.docker.compose.service': 'research-db'}
                return subprocess.CompletedProcess(command, 0, json.dumps(labels), '')
            return subprocess.CompletedProcess(command, 1, "", "No such object")
        assert "ps" in command
        lifecycle.append("namespace_inspect")
        return subprocess.CompletedProcess(command, 0, next(service_results), "")

    def run_compose(command: list[str], *, on_event) -> subprocess.CompletedProcess:
        """Exercise run compose at the test boundary.

        Args:
            command: Command supplied by the production runner.
            on_event: Callback receiving the simulated progress event.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run compose behavior used by this scenario.
        nonlocal up_attempts
        if "down" in command:
            lifecycle.append("down")
            return subprocess.CompletedProcess(command, 0, "", "")
        up_attempts += 1
        lifecycle.append(f"up_{up_attempts}")
        if up_attempts == 1:
            container_name = f"/{stack.compose_project_name}-research-db-1"
            return subprocess.CompletedProcess(command, 1, '', f'Error response from daemon: Conflict. The container name "{container_name}" is already in use by container "abc123".')
        if retry_succeeds:
            return subprocess.CompletedProcess(command, 0, "", "")
        return subprocess.CompletedProcess(command, 1, '', 'Error response from daemon: Conflict. The container name is still in use.')

    stack = DockerComposeStack(compose_file=compose_file, env_file=env_file, command_runner=run_quiet, compose_runner=run_compose, health_checker=lambda _url: True, port_checker=lambda _host, _port: next(port_results))

    expected_retry_lifecycle = _stack_start_retries_once_after_owned_compose_name_collision_expected_retry_lifecycle()
    if retry_succeeds:
        try:
            stack.start()
            assert lifecycle == expected_retry_lifecycle
        finally:
            stack.stop()
    else:
        with pytest.raises(DockerStackError, match="startup failed"):
            stack.start()
        assert lifecycle == [*expected_retry_lifecycle, 'down', 'namespace_inspect']
    assert up_attempts == 2


@pytest.mark.parametrize("foreign_kind", ["project", "service"])
def test_stack_foreign_collision_preserves_container_and_releases_owner(
    tmp_path: Path,
    foreign_kind: str,
) -> None:
    """Verify stack foreign collision preserves container and releases owner using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        foreign_kind: Scenario value for foreign kind.
    """
    # Exercise the stack foreign collision preserves container and releases owner scenario
    # and check its observable outcome.
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services:\n  hanabi-live-db: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    compose_lifecycle: list[str] = []
    compose_calls: list[list[str]] = []
    quiet_calls: list[list[str]] = []
    service_results = iter(("", ""))
    stack: DockerComposeStack

    def run_quiet(command: list[str]) -> subprocess.CompletedProcess:
        """Exercise run quiet at the test boundary.

        Args:
            command: Command supplied by the production runner.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run quiet behavior used by this scenario.
        quiet_calls.append(command)
        if command[:2] == ["docker", "inspect"]:
            labels = {'com.docker.compose.project': 'foreign-project' if foreign_kind == 'project' else stack.compose_project_name, 'com.docker.compose.service': 'hanabi-live-db' if foreign_kind == 'project' else 'foreign-service'}
            return subprocess.CompletedProcess(
                command,
                0,
                json.dumps(labels),
                "",
            )
        assert "ps" in command
        return subprocess.CompletedProcess(command, 0, next(service_results), "")

    def run_compose(command: list[str], *, on_event) -> subprocess.CompletedProcess:
        """Exercise run compose at the test boundary.

        Args:
            command: Command supplied by the production runner.
            on_event: Callback receiving the simulated progress event.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run compose behavior used by this scenario.
        compose_calls.append(command)
        if "down" in command:
            compose_lifecycle.append("down")
            return subprocess.CompletedProcess(command, 0, "", "")
        compose_lifecycle.append("up")
        service = "hanabi-live-db" if foreign_kind == "project" else "foreign-service"
        container_name = f"/{stack.compose_project_name}-{service}-1"
        return subprocess.CompletedProcess(command, 1, '', f'Error response from daemon: Conflict. The container name "{container_name}" is already in use by container "foreign".')

    stack = DockerComposeStack(compose_file=compose_file, env_file=env_file, command_runner=run_quiet, compose_runner=run_compose, port_checker=lambda _host, _port: True)

    with pytest.raises(
        DockerStackError,
        match="not owned by Compose project.*refusing automatic cleanup",
    ):
        stack.start()

    assert compose_lifecycle == ["up", "down"]
    assert "--remove-orphans" not in compose_calls[-1]
    assert not any(call[:2] == ["docker", "rm"] for call in quiet_calls)

    replacement_port_results = iter((True, False))
    replacement = DockerComposeStack(compose_file=compose_file, env_file=env_file, command_runner=lambda command: subprocess.CompletedProcess(command, 0, '', ''), compose_runner=lambda command, *, on_event: subprocess.CompletedProcess(command, 0, '', ''), health_checker=lambda _url: True, port_checker=lambda _host, _port: next(replacement_port_results))
    replacement.start()
    replacement.stop()


def test_stack_revalidates_collision_ownership_on_the_bounded_retry(
    tmp_path: Path,
) -> None:
    """Verify stack revalidates collision ownership on the bounded retry using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the stack revalidates collision ownership on the bounded retry scenario and
    # check its observable outcome.
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services:\n  research-db: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    label_inspections = 0
    up_attempts = 0
    compose_calls: list[list[str]] = []
    stack: DockerComposeStack

    def run_quiet(command: list[str]) -> subprocess.CompletedProcess:
        """Exercise run quiet at the test boundary.

        Args:
            command: Command supplied by the production runner.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run quiet behavior used by this scenario.
        nonlocal label_inspections
        if command[:3] == ["docker", "inspect", "--format"]:
            label_inspections += 1
            labels = {'com.docker.compose.project': stack.compose_project_name if label_inspections == 1 else 'foreign-project', 'com.docker.compose.service': 'research-db'}
            return subprocess.CompletedProcess(command, 0, json.dumps(labels), "")
        if command[:2] == ["docker", "inspect"]:
            return subprocess.CompletedProcess(command, 1, "", "No such object")
        assert "ps" in command
        return subprocess.CompletedProcess(command, 0, "", "")

    def run_compose(command: list[str], *, on_event) -> subprocess.CompletedProcess:
        """Exercise run compose at the test boundary.

        Args:
            command: Command supplied by the production runner.
            on_event: Callback receiving the simulated progress event.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run compose behavior used by this scenario.
        nonlocal up_attempts
        compose_calls.append(command)
        if "down" in command:
            return subprocess.CompletedProcess(command, 0, "", "")
        up_attempts += 1
        container_name = f"/{stack.compose_project_name}-research-db-1"
        return subprocess.CompletedProcess(
            command,
            1,
            "",
            "Error response from daemon: Conflict. The container name "
            f'"{container_name}" is already in use by container "collision-{up_attempts}".',
        )

    stack = DockerComposeStack(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=run_quiet,
        compose_runner=run_compose,
        port_checker=lambda _host, _port: True,
    )

    with pytest.raises(DockerStackOwnershipError, match="refusing automatic cleanup"):
        stack.start()

    assert up_attempts == 2
    assert label_inspections == 2
    cleanup_commands = [command for command in compose_calls if "down" in command]
    assert len(cleanup_commands) == 2
    assert "--remove-orphans" not in cleanup_commands[-1]

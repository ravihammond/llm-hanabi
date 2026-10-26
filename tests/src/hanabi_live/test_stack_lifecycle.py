"""Preserved stack lifecycle scenarios."""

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

def test_stack_reports_health_check_failures(tmp_path: Path) -> None:
    """Verify stack reports health check failures using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the stack reports health check failures scenario and check its observable
    # outcome.
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    calls: list[list[str]] = []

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

    _stack_reports_health_check_failures_expected_outcome(calls, compose_file, env_file, stack)


def test_stack_stop_can_skip_remote_profile_and_orphan_removal(
    tmp_path: Path,
) -> None:
    """Verify stack stop can skip remote profile and orphan removal using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the stack stop can skip remote profile and orphan removal scenario and check
    # its observable outcome.
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    calls: list[list[str]] = []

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
            "--project-name",
            stack.compose_project_name,
            "--progress",
            "json",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "down",
            "-v",
        ],
        _compose_service_lookup_command(env_file, compose_file),
    ]


def test_stack_waits_for_control_api_health_after_compose_up(tmp_path: Path) -> None:
    """Verify stack waits for control api health after compose up using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the stack waits for control api health after compose up scenario and check
    # its observable outcome.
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
        """Exercise sleep at the test boundary.

        Args:
            seconds: Scenario value for seconds.
        """
        # Preserve the sleep behavior used by this scenario.
        nonlocal clock
        sleeps.append(seconds)
        clock += seconds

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
    _stack_waits_for_control_api_health_after_compose_up_expected_outcome(calls, compose_file, env_file, stack)


def test_stack_detects_existing_compose_services_before_start(tmp_path: Path) -> None:
    """Verify stack detects existing compose services before start using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the stack detects existing compose services before start scenario and check
    # its observable outcome.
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
            "--project-name",
            stack.compose_project_name,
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


def test_stack_builds_and_verifies_the_current_vendored_source_fingerprint(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify stack builds and verifies the current vendored source fingerprint using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the stack builds and verifies the current vendored source fingerprint
    # scenario and check its observable outcome.
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services:\n  hanabi-live-server: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    fingerprint = "current-dirty-source-fingerprint"
    fingerprint_paths: list[Path] = []
    quiet_calls: list[list[str]] = []
    compose_calls: list[list[str]] = []
    port_results = iter((True, False))

    def fingerprint_source(repo: Path) -> str:
        """Exercise fingerprint source at the test boundary.

        Args:
            repo: Scenario value for repo.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the fingerprint source behavior used by this scenario.
        fingerprint_paths.append(repo)
        return fingerprint

    run_quiet = _make_stack_builds_and_verifies_the_current_vendored_source_fingerprint_run_quiet(fingerprint, quiet_calls)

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
        if "up" in command:
            assert os.environ["HANABI_LIVE_SOURCE_FINGERPRINT"] == fingerprint
        else:
            assert os.environ["HANABI_LIVE_SOURCE_FINGERPRINT"] == "preexisting"
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(stack_module, "source_fingerprint", fingerprint_source)
    monkeypatch.setenv("HANABI_LIVE_SOURCE_FINGERPRINT", "preexisting")
    stack = DockerComposeStack(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=run_quiet,
        compose_runner=run_compose,
        health_checker=lambda _url: True,
        port_checker=lambda _host, _port: next(port_results),
    )

    try:
        stack.start()
        assert os.environ["HANABI_LIVE_SOURCE_FINGERPRINT"] == "preexisting"
    finally:
        stack.stop()

    source_tree = tmp_path / "third_party" / "hanabi-live"
    assert fingerprint_paths == [source_tree, source_tree]
    assert compose_calls[0][-2:] == ["-d", "--build"]
    assert ["docker", "inspect"] == quiet_calls[-2][:2]
    _stack_builds_and_verifies_the_current_vendored_source_fingerprint_expected_outcome(quiet_calls)


def test_stack_rejects_a_source_change_during_build_and_cleans_up(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify stack rejects a source change during build and cleans up using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the stack rejects a source change during build and cleans up scenario and
    # check its observable outcome.
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services:\n  hanabi-live-server: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    fingerprints = iter(("before-build", "after-build"))
    lifecycle: list[str] = []

    monkeypatch.setattr(
        stack_module,
        "source_fingerprint",
        lambda _repo: next(fingerprints),
    )
    monkeypatch.delenv("HANABI_LIVE_SOURCE_FINGERPRINT", raising=False)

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
        if "up" in command:
            assert os.environ["HANABI_LIVE_SOURCE_FINGERPRINT"] == "before-build"
        else:
            assert "HANABI_LIVE_SOURCE_FINGERPRINT" not in os.environ
        return subprocess.CompletedProcess(command, 0, "", "")

    stack = DockerComposeStack(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=run_quiet,
        compose_runner=run_compose,
        port_checker=lambda _host, _port: True,
        startup_timeout_seconds=0,
    )

    with pytest.raises(DockerStackError, match="source changed during the image build"):
        stack.start()

    assert lifecycle == ["inspect", "up", "down", "inspect"]
    assert "HANABI_LIVE_SOURCE_FINGERPRINT" not in os.environ


def test_stack_start_inspects_cleans_once_and_verifies_before_compose_up(
    tmp_path: Path,
) -> None:
    """Verify stack start inspects cleans once and verifies before compose up using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the stack start inspects cleans once and verifies before compose up scenario
    # and check its observable outcome.
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    lifecycle: list[str] = []
    service_results = iter(("existing-container\n", "", ""))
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
        if "down" in command:
            lifecycle.append("down")
        else:
            assert "up" in command
            lifecycle.append("up")
        return subprocess.CompletedProcess(command, 0, "", "")

    stack = DockerComposeStack(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=run_quiet,
        compose_runner=run_compose,
        health_checker=lambda _url: True,
        port_checker=lambda _host, _port: next(port_results),
    )

    try:
        stack.start()
        assert lifecycle == ["inspect", "down", "inspect", "up"]
    finally:
        stack.stop()
    assert lifecycle == [
        "inspect",
        "down",
        "inspect",
        "up",
        "down",
        "inspect",
    ]


def test_stack_start_builds_current_compose_images(tmp_path: Path) -> None:
    """Verify stack start builds current compose images using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the stack start builds current compose images scenario and check its
    # observable outcome.
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    calls: list[list[str]] = []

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
        _compose_service_lookup_command(env_file, compose_file),
        [
            "docker",
            "compose",
            "--project-name",
            stack.compose_project_name,
            "--progress",
            "json",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "up",
            "-d",
            "--build",
        ],
    ]


def test_stack_build_builds_compose_images_on_demand(tmp_path: Path) -> None:
    """Verify stack build builds compose images on demand using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the stack build builds compose images on demand scenario and check its
    # observable outcome.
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
            "--project-name",
            stack.compose_project_name,
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "build",
        ]
    ]


def test_stack_build_reports_compose_failures(tmp_path: Path) -> None:
    """Verify stack build reports compose failures using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the stack build reports compose failures scenario and check its observable
    # outcome.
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


def test_stack_reports_unavailable_control_port(tmp_path: Path) -> None:
    """Verify stack reports unavailable control port using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the stack reports unavailable control port scenario and check its observable
    # outcome.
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


def test_stack_cleans_existing_services_even_when_control_api_is_already_healthy(
    tmp_path: Path,
) -> None:
    """Verify stack cleans existing services even when control api is already healthy using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the stack cleans existing services even when control api is already healthy
    # scenario and check its observable outcome.
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    calls: list[list[str]] = []
    port_results = [True, False]
    service_results = iter(("existing-container\n", ""))

    def runner(command: list[str]) -> subprocess.CompletedProcess:
        """Exercise runner at the test boundary.

        Args:
            command: Command supplied by the production runner.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the runner behavior used by this scenario.
        calls.append(command)
        if "ps" in command:
            return subprocess.CompletedProcess(command, 0, next(service_results), "")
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

    _stack_cleans_existing_services_even_when_control_api_is_already_healthy_expected_outcome(calls, compose_file, env_file, stack)


def test_compose_stack_stop_runs_down_with_volumes(tmp_path: Path) -> None:
    """Verify compose stack stop runs down with volumes using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the compose stack stop runs down with volumes scenario and check its
    # observable outcome.
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    calls: list[list[str]] = []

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
            "--project-name",
            stack.compose_project_name,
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
        _compose_service_lookup_command(env_file, compose_file),
    ]

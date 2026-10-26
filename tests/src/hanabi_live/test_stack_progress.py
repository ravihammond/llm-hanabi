"""Preserved stack progress scenarios."""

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

def test_compose_streaming_runner_observes_merged_json_progress_before_exit(
    tmp_path: Path,
) -> None:
    """Verify compose streaming runner observes merged json progress before exit using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the compose streaming runner observes merged json progress before exit
    # scenario and check its observable outcome.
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
        """Exercise observe at the test boundary.

        Args:
            event: Public event supplied to the scenario double.
        """
        # Preserve the observe behavior used by this scenario.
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
    """Verify stack start reports compose progress as nested semantic spans using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the stack start reports compose progress as nested semantic spans scenario
    # and check its observable outcome.
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    quiet_calls: list[list[str]] = []
    compose_calls: list[list[str]] = []
    progress = _stack_start_reports_compose_progress_as_nested_semantic_spans_progress()

    def run_quiet(command: list[str]) -> subprocess.CompletedProcess:
        """Exercise run quiet at the test boundary.

        Args:
            command: Command supplied by the production runner.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run quiet behavior used by this scenario.
        quiet_calls.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    def run_compose(command, *, on_event) -> subprocess.CompletedProcess:
        """Exercise run compose at the test boundary.

        Args:
            command: Command supplied by the production runner.
            on_event: Callback receiving the simulated progress event.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run compose behavior used by this scenario.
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

    assert quiet_calls == [_compose_service_lookup_command(env_file, compose_file)]
    _stack_start_reports_compose_progress_as_nested_semantic_spans_expected_outcome(compose_calls, compose_file, env_file, stack)
    expected_details = _stack_start_reports_compose_progress_as_nested_semantic_spans_expected_details()
    compose_detail_rows = _stack_start_reports_compose_progress_as_nested_semantic_spans_compose_detail_rows(report)
    assert compose_detail_rows == expected_details
    assert report.index("stack.compose_up") < report.index(expected_details[0])
    assert report.index(expected_details[-1]) < report.index("stack.wait_control_api")
    assert "Slowest startup detail: stack.compose." in report


def test_stack_start_closes_compose_detail_when_progress_reports_error(
    tmp_path: Path,
) -> None:
    """Verify stack start closes compose detail when progress reports error using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the stack start closes compose detail when progress reports error scenario
    # and check its observable outcome.
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")

    def run_compose(command, *, on_event) -> subprocess.CompletedProcess:
        """Exercise run compose at the test boundary.

        Args:
            command: Command supplied by the production runner.
            on_event: Callback receiving the simulated progress event.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run compose behavior used by this scenario.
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
    """Verify stack stop streams supported resource timing using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the stack stop streams supported resource timing scenario and check its
    # observable outcome.
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    compose_calls: list[list[str]] = []
    progress = _stack_stop_streams_supported_resource_timing_progress()

    def run_compose(command, *, on_event) -> subprocess.CompletedProcess:
        """Exercise run compose at the test boundary.

        Args:
            command: Command supplied by the production runner.
            on_event: Callback receiving the simulated progress event.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run compose behavior used by this scenario.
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

    clock_values = _stack_stop_streams_supported_resource_timing_clock_values()
    monkeypatch.setattr(timing.time, "perf_counter_ns", lambda: next(clock_values))
    quiet_calls: list[list[str]] = []

    def run_quiet(command: list[str]) -> subprocess.CompletedProcess:
        """Exercise run quiet at the test boundary.

        Args:
            command: Command supplied by the production runner.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run quiet behavior used by this scenario.
        quiet_calls.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    stack = _stack_stop_streams_supported_resource_timing_stack(compose_file, env_file, run_compose, run_quiet)

    timing.enable()
    try:
        timing.mark("operational_ready")
        with timing.span("shutdown.stack"):
            stack.stop()
        timing.mark("process.exit")
        report = timing.render()
    finally:
        timing.disable()

    _stack_stop_streams_supported_resource_timing_expected_outcome(compose_calls, compose_file, env_file, stack)
    assert quiet_calls == [_compose_service_lookup_command(env_file, compose_file)]
    expected_details = _stack_stop_streams_supported_resource_timing_expected_details()
    detail_rows = _stack_stop_streams_supported_resource_timing_detail_rows(report)
    assert detail_rows == expected_details
    server_stop = next(
        line
        for line in report.splitlines()
        if line.startswith("stack.compose.server_stop")
    )
    assert server_stop.split() == ["stack.compose.server_stop", "0.004s", "0.010s"]
    assert "project-untracked" not in report


def test_stack_start_reports_constituent_lifecycle_phases(tmp_path: Path) -> None:
    """Verify stack start reports constituent lifecycle phases using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the stack start reports constituent lifecycle phases scenario and check its
    # observable outcome.
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n")
    env_file.write_text("HANABI_LIVE_PORT=1212\n")
    port_results = [True, False]

    def runner(command: list[str]) -> subprocess.CompletedProcess:
        """Exercise runner at the test boundary.

        Args:
            command: Command supplied by the production runner.

        Returns:
            The value expected by this scenario's caller.
        """
        # Supply the deterministic response expected at this test boundary.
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
        report.index("stack.inspect_existing"),
        report.index("stack.compose_up"),
        report.index("stack.wait_control_api"),
    ]
    assert phase_offsets == sorted(phase_offsets)

"""Shared scenario builders for the preserved stack checks."""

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


def _as_compose_runner(
    command_runner: stack_module.CommandRunner,
) -> stack_module.ComposeRunner:
    """Exercise as compose runner at the test boundary.

    Args:
        command_runner: Scenario value for command runner.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the as compose runner behavior used by this scenario.
    def run(command: list[str], *, on_event) -> subprocess.CompletedProcess:
        """Exercise run at the test boundary.

        Args:
            command: Command supplied by the production runner.
            on_event: Callback receiving the simulated progress event.

        Returns:
            The value expected by this scenario's caller.
        """
        # Supply the deterministic response expected at this test boundary.
        return command_runner(command)

    return run


def _compose_service_lookup_command(
    env_file: Path,
    compose_file: Path,
) -> list[str]:
    """Exercise compose service lookup command at the test boundary.

    Args:
        env_file: Scenario value for env file.
        compose_file: Scenario value for compose file.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the compose service lookup command behavior used by this scenario.
    project_name = DockerComposeStack(
        compose_file=compose_file,
        env_file=env_file,
    ).compose_project_name
    return [
        "docker",
        "compose",
        "--project-name",
        project_name,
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


@pytest.fixture(autouse=True)
def _stable_stack_source_fingerprint(monkeypatch) -> None:
    """Keep stack lifecycle tests independent of a temporary Git checkout.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Preserve the stable stack source fingerprint behavior used by this scenario.

    monkeypatch.setattr(
        stack_module,
        "source_fingerprint",
        lambda _repo: "test-source-fingerprint",
        raising=False,
    )
    monkeypatch.setattr(
        stack_module,
        "_project_resource_ids",
        lambda _runner, _project: frozenset(),
        raising=False,
    )


def _stack_start_reports_compose_progress_as_nested_semantic_spans_progress():
    """Build the progress scenario value.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return [
        ('Network project_default', 'Working', 'Creating'),
        ('Network project_default', 'Done', 'Created'),
        ('Volume project_hanabi_live_pgdata', 'Working', 'Creating'),
        ('Volume project_hanabi_live_pgdata', 'Done', 'Created'),
        ('Container project-hanabi-live-db-1', 'Working', 'Creating'),
        ('Container project-hanabi-live-db-1', 'Done', 'Created'),
        ('Container project-hanabi-live-server-1', 'Working', 'Creating'),
        ('Container project-hanabi-live-server-1', 'Done', 'Created'),
        ('Image project-untracked', 'Working', 'Pulling'),
        ('Image project-untracked', 'Done', 'Pulled'),
        ('Container project-hanabi-live-db-1', 'Working', 'Starting'),
        ('Container project-hanabi-live-db-1', 'Done', 'Started'),
        ('Container project-hanabi-live-db-1', 'Working', 'Waiting'),
        ('Container project-hanabi-live-db-1', 'Done', 'Healthy'),
        ('Container project-hanabi-live-server-1', 'Working', 'Starting'),
        ('Container project-hanabi-live-server-1', 'Done', 'Started'),
    ]


def _stack_start_reports_compose_progress_as_nested_semantic_spans_expected_outcome(compose_calls, compose_file, env_file, stack):
    """Check the scenario outcome without changing its assertions.

    Args:
        compose_calls: Existing value from the test scenario.
        compose_file: Existing value from the test scenario.
        env_file: Existing value from the test scenario.
        stack: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    assert compose_calls == [['docker', 'compose', '--project-name', stack.compose_project_name, '--progress', 'json', '--env-file', str(env_file), '-f', str(compose_file), 'up', '-d', '--build']]


def _stack_start_reports_compose_progress_as_nested_semantic_spans_expected_details():
    """Build the expected details scenario value.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return [
        'stack.compose.network_create',
        'stack.compose.volume_create',
        'stack.compose.db_create',
        'stack.compose.server_create',
        'stack.compose.db_start',
        'stack.compose.db_wait_healthy',
        'stack.compose.server_start',
    ]


def _stack_start_reports_compose_progress_as_nested_semantic_spans_compose_detail_rows(report):
    """Build the compose detail rows scenario value.

    Args:
        report: Existing value from the test scenario.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return [line.split(maxsplit=1)[0] for line in report.splitlines() if line.startswith('stack.compose.')]


def _stack_stop_streams_supported_resource_timing_progress():
    """Build the progress scenario value.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return [
        ('Container project-hanabi-live-server-1', 'Working', 'Stopping', 1004000000),
        ('Container project-hanabi-live-db-1', 'Working', 'Stopping', 1005000000),
        ('Container project-cloudflared-1', 'Working', 'Stopping', 1006000000),
        ('Container project-untracked-1', 'Working', 'Stopping', 1007000000),
        ('Container project-cloudflared-1', 'Done', 'Stopped', 1008000000),
        ('Container project-hanabi-live-db-1', 'Done', 'Stopped', 1009000000),
        ('Container project-hanabi-live-server-1', 'Done', 'Stopped', 1014000000),
        ('Container project-hanabi-live-server-1', 'Working', 'Removing', 1015000000),
        ('Container project-hanabi-live-db-1', 'Working', 'Removing', 1016000000),
        ('Container project-cloudflared-1', 'Working', 'Removing', 1017000000),
        ('Network project_default', 'Working', 'Removing', 1018000000),
        ('Volume project_hanabi_live_pgdata', 'Working', 'Removing', 1019000000),
        ('Container project-hanabi-live-server-1', 'Done', 'Removed', 1020000000),
        ('Container project-hanabi-live-db-1', 'Done', 'Removed', 1021000000),
        ('Container project-cloudflared-1', 'Done', 'Removed', 1022000000),
        ('Volume project_hanabi_live_pgdata', 'Done', 'Removed', 1023000000),
        ('Network project_default', 'Warning', 'Resource is still in use', 1024000000),
    ]


def _stack_stop_streams_supported_resource_timing_expected_outcome(compose_calls, compose_file, env_file, stack):
    """Check the scenario outcome without changing its assertions.

    Args:
        compose_calls: Existing value from the test scenario.
        compose_file: Existing value from the test scenario.
        env_file: Existing value from the test scenario.
        stack: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    assert compose_calls == [['docker', 'compose', '--project-name', stack.compose_project_name, '--progress', 'json', '--env-file', str(env_file), '-f', str(compose_file), '--profile', 'remote', 'down', '--remove-orphans', '-v']]


def _stack_stop_streams_supported_resource_timing_clock_values():
    """Build the clock values scenario value.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return iter([1000000000, 1001000000, 1002000000, 1003000000, 1025000000, 1026000000, 1027000000])


def _stack_stop_streams_supported_resource_timing_expected_details():
    """Build the expected details scenario value.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return [
        'stack.compose.server_stop',
        'stack.compose.db_stop',
        'stack.compose.cloudflared_stop',
        'stack.compose.server_remove',
        'stack.compose.db_remove',
        'stack.compose.cloudflared_remove',
        'stack.compose.network_remove',
        'stack.compose.volume_remove',
    ]


def _stack_stop_streams_supported_resource_timing_stack(compose_file, env_file, run_compose, run_quiet):
    """Build the stack scenario value.

    Args:
        compose_file: Existing value from the test scenario.
        env_file: Existing value from the test scenario.
        run_compose: Existing value from the test scenario.
        run_quiet: Existing value from the test scenario.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return DockerComposeStack(compose_file=compose_file, env_file=env_file, command_runner=run_quiet, compose_runner=run_compose)


def _stack_stop_streams_supported_resource_timing_detail_rows(report):
    """Build the detail rows scenario value.

    Args:
        report: Existing value from the test scenario.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return [line.split(maxsplit=1)[0] for line in report.splitlines() if line.startswith('stack.compose.') and (not line.startswith('stack.compose_down'))]


def _stack_reports_health_check_failures_expected_outcome(calls, compose_file, env_file, stack):
    """Check the scenario outcome without changing its assertions.

    Args:
        calls: Existing value from the test scenario.
        compose_file: Existing value from the test scenario.
        env_file: Existing value from the test scenario.
        stack: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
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


def _stack_waits_for_control_api_health_after_compose_up_expected_outcome(calls, compose_file, env_file, stack):
    """Check the scenario outcome without changing its assertions.

    Args:
        calls: Existing value from the test scenario.
        compose_file: Existing value from the test scenario.
        env_file: Existing value from the test scenario.
        stack: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    assert calls == [_compose_service_lookup_command(env_file, compose_file), ['docker', 'compose', '--project-name', stack.compose_project_name, '--progress', 'json', '--env-file', str(env_file), '-f', str(compose_file), 'up', '-d', '--build']]


def _stack_ownership_blocks_a_second_project_owner_until_stop_child(compose_file, env_file):
    """Build the child scenario value.

    Args:
        compose_file: Existing value from the test scenario.
        env_file: Existing value from the test scenario.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from pathlib import Path\n"
                "from hanabi_live.stack import (\n"
                "    DockerComposeStack, DockerStackOwnershipError,\n"
                ")\n"
                "def forbidden(command):\n"
                "    raise AssertionError(f'unexpected command: {command}')\n"
                "stack = DockerComposeStack(\n"
                f"    compose_file=Path({str(compose_file)!r}),\n"
                f"    env_file=Path({str(env_file)!r}),\n"
                "    command_runner=forbidden,\n"
                ")\n"
                "try:\n"
                "    stack.start()\n"
                "except DockerStackOwnershipError as error:\n"
                "    print(error)\n"
                "else:\n"
                "    raise AssertionError('second process unexpectedly acquired ownership')\n"
            ),
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _stack_builds_and_verifies_the_current_vendored_source_fingerprint_expected_outcome(quiet_calls):
    """Check the scenario outcome without changing its assertions.

    Args:
        quiet_calls: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    assert any(('io.llm-hanabi.hanabi-live.source-fingerprint' in argument for argument in quiet_calls[-2]))


def _stack_rejects_a_stale_built_source_label_and_releases_owner_expected_outcome(lifecycle):
    """Check the scenario outcome without changing its assertions.

    Args:
        lifecycle: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    assert lifecycle == ['namespace_inspect', 'up', 'server_lookup', 'label_inspect', 'down', 'namespace_inspect']


def _stack_start_retries_once_after_owned_compose_name_collision_expected_retry_lifecycle():
    """Build the expected retry lifecycle scenario value.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return [
        'namespace_inspect',
        'up_1',
        'collision_inspect',
        'down',
        'namespace_inspect',
        'collision_verify',
        'up_2',
    ]


def _stack_cleans_existing_services_even_when_control_api_is_already_healthy_expected_outcome(calls, compose_file, env_file, stack):
    """Check the scenario outcome without changing its assertions.

    Args:
        calls: Existing value from the test scenario.
        compose_file: Existing value from the test scenario.
        env_file: Existing value from the test scenario.
        stack: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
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
            "--profile",
            "remote",
            "down",
            "--remove-orphans",
            "-v",
        ],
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


def _make_stack_builds_and_verifies_the_current_vendored_source_fingerprint_run_quiet(fingerprint, quiet_calls):
    """Build the scenario double while preserving its captured values.

    Args:
        fingerprint: Existing value captured by the scenario double.
        quiet_calls: Existing value captured by the scenario double.

    Returns:
        The original scenario double.
    """
    # Bind this test double to the same mutable scenario state.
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
            return subprocess.CompletedProcess(command, 0, f"{fingerprint}\n", "")
        if command[-2:] == ["-q", "hanabi-live-server"]:
            return subprocess.CompletedProcess(command, 0, "server-container\n", "")
        assert "ps" in command
        return subprocess.CompletedProcess(command, 0, "", "")

    return run_quiet


def _make_stack_rejects_a_stale_built_source_label_and_releases_owner_run_quiet(lifecycle):
    """Build the scenario double while preserving its captured values.

    Args:
        lifecycle: Existing value captured by the scenario double.

    Returns:
        The original scenario double.
    """
    # Bind this test double to the same mutable scenario state.
    def run_quiet(command: list[str]) -> subprocess.CompletedProcess:
        """Exercise run quiet at the test boundary.

        Args:
            command: Command supplied by the production runner.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run quiet behavior used by this scenario.
        if command[:2] == ["docker", "inspect"]:
            lifecycle.append("label_inspect")
            return subprocess.CompletedProcess(command, 0, "stale-source\n", "")
        if command[-2:] == ["-q", "hanabi-live-server"]:
            lifecycle.append("server_lookup")
            return subprocess.CompletedProcess(command, 0, "server-container\n", "")
        assert "ps" in command
        lifecycle.append("namespace_inspect")
        return subprocess.CompletedProcess(command, 0, "", "")

    return run_quiet

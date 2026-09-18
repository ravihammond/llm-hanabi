# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check repeated profiler requests through the runtime and worker.

Advance fixed action histories through one runtime and through the installed
socket worker. Compare cached reports, startup progress, concurrent requests,
and the standalone rollout output.
"""

from concurrent import futures
import contextlib
import dataclasses
import json
import os
import pathlib
import pty
import re
import signal
import subprocess
import tempfile
import threading
import time

import pytest

from rl.hsm_profiler import configuration
from rl.conventions.h_group.profiler import boundary_inspection
from rl.conventions.h_group.profiler import runtime as runtime_lib

PRESET_ACTIONS = (
    28,
    7,
    9,
    4,
    14,
    46,
    4,
    12,
    5,
    26,
    16,
    5,
    0,
    7,
    4,
    23,
    31,
    6,
    2,
    7,
    29,
    7,
    5,
    2,
    13,
    0,
    20,
)


def _config(actions: tuple[int, ...] = ()) -> configuration.ProfilerConfig:
    """Build a five-player inspection request for an action history.

    Use seed zero and set the requested boundary to the number of supplied
    actions. Disable JSON output so direct runtime tests receive the report
    without writing a file.

    Args:
        actions: Action IDs to replay before inspecting the boundary.

    Returns:
        A profiler configuration for one seed-zero game at the end of actions.
    """

    # Build a five-player request carrying the supplied action history.
    return configuration.ProfilerConfig(
        inspect_boundary=True,
        num_games=1,
        num_players=5,
        disable_hsm=False,
        seed=0,
        game_index=0,
        turn=len(actions),
        preset_actions=actions,
        json_output=None,
    )


def _assert_idempotent_warmup(runtime) -> None:
    """Check that warming the runtime twice compiles only once.

    Record the selected-step, catalogue, and authority progress callbacks during
    the first warmup. Clear the record and require the second warmup to emit no
    progress events.

    Args:
        runtime: Boundary runtime to warm twice.
    """

    # Warm the same runtime twice and check that the compiled work is reused.
    progress = []

    def record_progress(stage: str, status: str) -> None:
        """Record a warmup stage and its status.

        Append each callback pair to the enclosing progress list. Preserve their
        arrival order so the test can compare the complete warmup sequence.

        Args:
            stage: Name of the compilation stage reported by the runtime.
            status: Running or completed status for that stage.
        """

        # Append the reported warmup stage and status for later ordering checks.
        progress.append((stage, status))

    runtime.warmup(progress=record_progress)
    assert progress == [
        ("selected", "running"),
        ("catalogue", "running"),
        ("selected", "done"),
        ("catalogue", "done"),
        ("authority", "running"),
        ("authority", "done"),
    ]
    progress.clear()
    runtime.warmup(progress=record_progress)
    assert not progress


@pytest.mark.jax
def test_incremental_reports_match_the_standalone_reproduction() -> None:
    """Check incremental reports against a fresh replay.

    Warm one runtime, inspect its opening boundary, and advance actions 28, 7,
    and 9. Check reused compilation, the first clue's following plays, and
    equality with a standalone report after separating operational measurements.
    """

    runtime = runtime_lib.BoundaryRuntime(_config())
    _assert_idempotent_warmup(runtime)
    reports = [runtime.inspect()]
    for action in (28, 7, 9):
        runtime.advance(action)
        reports.append(runtime.inspect())
    assert [report.played_actions for report in reports] == [
        (),
        (28,),
        (28, 7),
        (28, 7, 9),
    ]
    assert [report.replay_boundary for report in reports] == [0, 1, 2, 3]
    assert reports[0].timings["selected_step_compilation"] > 0
    assert reports[0].timings["catalogue_compilation"] > 0
    assert all(
        report.timings["catalogue_compilation"] == 0 for report in reports[1:]
    )
    assert all(
        report.timings["selected_step_compilation"] == 0
        for report in reports[1:]
    )
    following = {
        row["action_id"] for row in reports[1].actions if row["follows"]
    }
    assert {6, 7} <= following
    standalone = boundary_inspection.inspect_boundary(_config((28, 7, 9)))
    actual, expected = dataclasses.asdict(reports[-1]), dataclasses.asdict(
        standalone
    )
    actual.pop("timings")
    expected.pop("timings")
    # Separate clocks and compilation paths may differ; game facts must agree.
    actual_performance = actual.pop("performance")
    expected_performance = expected.pop("performance")
    assert actual_performance["buffers"] == expected_performance["buffers"]
    assert actual_performance["turn_count"] == expected_performance["turn_count"] == 3
    assert actual == expected


def _copy_terminal(master: int, output) -> None:
    """Copy a worker terminal stream into the test log.

    Read bytes from the pseudo-terminal until the stream closes or a read fails.
    Decode each chunk as UTF-8 and flush it into the output stream for the
    waiting test.

    Args:
        master: Readable file descriptor for the pseudo-terminal master.
        output: Text stream that receives the decoded worker output.
    """

    # Read the worker’s terminal stream and append it to the test log.
    while True:
        try:
            chunk = os.read(master, 65536)
        except OSError:
            return
        if not chunk:
            return
        output.write(chunk.decode("utf-8"))
        output.flush()


@contextlib.contextmanager
def _worker_output(output, terminal: bool):
    """Provide a plain stream or terminal for worker output.

    Yield the supplied stream for plain output, or create a pseudo-terminal and
    a thread that copies its text into that stream. Close the terminal and wait
    for the copy thread when the context exits.

    Args:
        output: Text stream used to store worker output.
        terminal: Whether to attach a pseudo-terminal so the worker enables
            terminal formatting.

    Yields:
        The supplied text stream, or the writable pseudo-terminal slave
        descriptor.
    """

    # Choose the requested plain or terminal output stream and close owned resources
    # afterward.
    if not terminal:
        yield output
        return
    master, slave = pty.openpty()
    reader = threading.Thread(target=_copy_terminal, args=(master, output))
    reader.start()
    try:
        yield slave
    finally:
        os.close(slave)
        reader.join(timeout=10)
        os.close(master)
        assert not reader.is_alive()


@contextlib.contextmanager
def _worker(*, terminal: bool = False):
    """Run the installed profiler worker with a temporary socket.

    Start the worker for a five-player seed-zero game and wait for its socket
    while checking that the process remains alive. Yield its address and log
    directory, then stop the process and remove the temporary files.

    Args:
        terminal: Whether to capture startup output through a pseudo-terminal.

    Yields:
        A pair containing the socket address string and the temporary directory
        path.
    """

    # Start the installed worker on the temporary socket and retain cleanup around the
    # session.
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        address = str(pathlib.Path(directory) / "hsm.sock")
        log_path = pathlib.Path(directory) / "worker.log"
        with (
            log_path.open("w") as output,
            _worker_output(output, terminal) as stream,
        ):
            process = subprocess.Popen(
                [
                    "hsm-profiler",
                    "--serve",
                    "--socket",
                    address,
                    "--num-players",
                    "5",
                    "--seed",
                    "0",
                ],
                stdout=stream,
                stderr=subprocess.STDOUT,
                env={**os.environ, "TERM": "xterm-256color"},
            )
            try:
                deadline = time.monotonic() + 20
                while not pathlib.Path(address).exists():
                    assert process.poll() is None, log_path.read_text()
                    assert (
                        time.monotonic() < deadline
                    ), "worker never bound its socket"
                    time.sleep(0.01)
                yield address, pathlib.Path(directory)
            finally:
                if process.poll() is None:
                    process.send_signal(signal.SIGINT)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()


def _boundary_command(
    address: str, actions: tuple[int, ...], destination: pathlib.Path
):
    """Request a boundary report from the installed worker client.

    Run the inspection command with the supplied action history and socket
    address. Require a successful exit and the expected printed boundary, then
    read the JSON file written by the command.

    Args:
        address: Socket address of the running profiler worker.
        actions: Action IDs identifying the boundary to request.
        destination: Path where the command writes the report JSON.

    Returns:
        The report dictionary decoded from destination.
    """

    # Build the installed client request for the selected historical boundary.
    completed = subprocess.run(
        [
            "hsm-profiler",
            "--inspect-boundary",
            "--num-players",
            "5",
            "--seed",
            "0",
            "--turn",
            str(len(actions)),
            "--preset-actions",
            ",".join(map(str, actions)),
            "--json-output",
            str(destination),
        ],
        env={**os.environ, "HSM_PROFILER_SOCKET": address},
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert completed.returncode == 0, completed.stderr
    assert f"Inspected state: boundary {len(actions)}" in completed.stdout
    return json.loads(destination.read_text())


@pytest.mark.jax
def test_worker_startup_progress_precedes_reports() -> None:
    """Check startup progress and cached reports from the worker.

    Launch the worker on a pseudo-terminal and request opening, advanced, and
    cached opening reports. Check the six ordered startup stages and their
    timing text, then require plain report output and unchanged cached data.
    """

    # Read worker output and check that startup progress appears before the cached
    # report.
    with _worker(terminal=True) as (address, directory):
        opening = _boundary_command(address, (), directory / "opening.json")
        first = _boundary_command(address, (28,), directory / "first.json")
        cached = _boundary_command(address, (), directory / "cached.json")
        output = (directory / "worker.log").read_text()
    startup, reports = output.split("Profiler boundary 0 ready.", 1)
    plain = re.sub(r"\x1b\[[0-9;]*[mFK]", "", startup)
    rows = plain.splitlines()[-6:]
    assert [re.sub(r"\s+\d+\.\d s$", "", row).strip() for row in rows] == [
        "OK Load runtime",
        "OK Initialize game",
        "OK Compile HSM step",
        "OK Compile action analysis",
        "OK Compile game step",
        "OK Prepare first report",
    ]
    assert all(re.search(r"\d+\.\d s$", row) for row in rows)
    assert "\x1b[34m" in startup and "\x1b[32mOK\x1b[0m" in startup
    assert "submoduled" not in output.lower()
    assert "\x1b[" not in reports
    assert opening == cached
    assert first["result"]["played_actions"] == [28]
    assert first["result"]["timings"]["selected_step_compilation"] == 0
    assert first["result"]["timings"]["catalogue_compilation"] == 0


def _inspect_during_extension(address, directory) -> tuple[dict, dict]:
    """Request a cached boundary while a longer replay is running.

    Start the full preset history in a background request and wait until
    boundary four appears in the worker log. Request the earlier two-action
    boundary before that replay finishes, then collect the final report.

    Args:
        address: Socket address of the running worker.
        directory: Temporary directory containing the worker log and destination
            JSON files.

    Returns:
        A pair containing the cached two-action report and the completed
        preset-history report.
    """

    # Request a cached boundary while the longer action prefix is still being extended.
    with futures.ThreadPoolExecutor() as clients:
        extension = clients.submit(
            _boundary_command,
            address,
            PRESET_ACTIONS,
            directory / "last.json",
        )
        deadline = time.monotonic() + 600
        while (
            "Profiler boundary 4 ready."
            not in (directory / "worker.log").read_text()
        ):
            assert not extension.done()
            assert time.monotonic() < deadline
            time.sleep(0.01)
        cached = _boundary_command(address, (28, 7), directory / "cached.json")
        assert (
            not extension.done()
        ), "cached request waited for the whole extension"
        final = extension.result()
    return cached, final


@pytest.mark.jax
def test_worker_serves_forward_and_historical_reproduction_commands() -> None:
    """Check forward, cached, and concurrent worker requests.

    Request short histories in changing order, then inspect a cached boundary
    while extending the game to the full preset history. Compare returned
    histories and check that later historical requests reuse compiled work.
    """

    # Exercise forward and historical requests, including cached inspection during
    # extension.
    with _worker() as (address, directory):
        opening = _boundary_command(address, (), directory / "opening.json")
        second = _boundary_command(address, (28, 7), directory / "second.json")
        first = _boundary_command(address, (28,), directory / "first.json")
        third = _boundary_command(address, (28, 7, 9), directory / "third.json")
        cached, final = _inspect_during_extension(address, directory)
        history = [
            _boundary_command(
                address, PRESET_ACTIONS[:turn], directory / f"{turn}.json"
            )
            for turn in range(4, 27)
        ]
    assert [
        item["result"]["played_actions"]
        for item in (opening, first, second, third)
    ] == [
        [],
        [28],
        [28, 7],
        [28, 7, 9],
    ]
    assert cached == second
    assert second["result"]["timings"]["selected_step_compilation"] == 0
    assert third["result"]["timings"]["catalogue_compilation"] == 0
    assert final["result"]["played_actions"] == list(PRESET_ACTIONS)
    assert final["result"]["turn"] == 27
    assert [item["result"]["turn"] for item in history] == list(range(4, 27))
    assert all(
        item["result"]["timings"]["catalogue_compilation"] == 0
        for item in history
    )


@pytest.mark.jax
def test_installed_rollout_command_retains_standalone_json_output(
    tmp_path,
) -> None:
    """Check the installed rollout command with HSM disabled.

    Run one two-player corpus game while pointing the worker environment
    variable at an unused socket. Check the standalone JSON schema, disabled-HSM
    flag, recorded turn count, and printed report.

    Args:
        tmp_path: Pytest temporary directory for the JSON report and unused
            socket path.
    """

    # Run the installed rollout command with HSM disabled and inspect its standalone
    # JSON result.
    destination = tmp_path / "rollout.json"
    completed = subprocess.run(
        [
            "hsm-profiler",
            "--time-rollout",
            "--num-games",
            "1",
            "--num-players",
            "2",
            "--disable-hsm",
            "--json-output",
            str(destination),
        ],
        env={
            **os.environ,
            "HSM_PROFILER_SOCKET": str(tmp_path / "unused.sock"),
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    document = json.loads(destination.read_text())
    assert document["schema"] == "hsm-profiler-selected-rollout-v2"
    result = document["result"]
    assert result["hsm_enabled"] is False
    assert result["hsm_call_count"] == result["games"][0]["action_count"]
    assert result["hsm_call_count"] > 0
    assert completed.stdout.endswith(document["text"])

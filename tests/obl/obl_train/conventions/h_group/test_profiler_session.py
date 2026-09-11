"""Incremental profiler behavior through its production runtime contract."""

from dataclasses import asdict
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import json
import os
import pty
import re
from pathlib import Path
import signal
import subprocess
import tempfile
import threading
from time import monotonic, sleep

import pytest

from llm_hanabi.hsm_profiler.configuration import ProfilerConfig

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


def _config(actions: tuple[int, ...] = ()) -> ProfilerConfig:
    """Describe the documented five-player seed-zero action prefix."""
    return ProfilerConfig(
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


@pytest.mark.jax
def test_incremental_reports_match_the_standalone_reproduction() -> None:
    """Warm advancement preserves the documented clue meaning and full report."""
    from obl.obl_train.conventions.h_group.profiler.inspection import inspect_boundary
    from obl.obl_train.conventions.h_group.profiler.runtime import BoundaryRuntime

    runtime = BoundaryRuntime(_config())
    progress = []

    def record_progress(stage: str, status: str) -> None:
        """Observe compilation stages through the warmup callback."""
        progress.append((stage, status))

    runtime.warmup(progress=record_progress)
    assert progress == [
        ("selected", "running"),
        ("selected", "done"),
        ("catalogue", "running"),
        ("catalogue", "done"),
        ("authority", "running"),
        ("authority", "done"),
    ]
    progress.clear()
    runtime.warmup(progress=record_progress)
    assert progress == []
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
    assert all(report.timings["catalogue_compilation"] == 0 for report in reports[1:])
    assert all(
        report.timings["selected_step_compilation"] == 0 for report in reports[1:]
    )
    following = {row["action_id"] for row in reports[1].actions if row["follows"]}
    assert {6, 7} <= following
    standalone = inspect_boundary(_config((28, 7, 9)))
    actual, expected = asdict(reports[-1]), asdict(standalone)
    actual.pop("timings")
    expected.pop("timings")
    assert actual == expected


def _copy_terminal(master: int, output) -> None:
    """Retain the isolated terminal transcript until its slave closes."""
    while True:
        try:
            chunk = os.read(master, 65536)
        except OSError:
            return
        if not chunk:
            return
        output.write(chunk.decode("utf-8"))
        output.flush()


@contextmanager
def _worker_output(output, terminal: bool):
    """Optionally attach the standalone worker to a private pseudo-terminal."""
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


@contextmanager
def _worker(*, terminal: bool = False):
    """Run the real installed worker in an isolated ordinary terminal process."""
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        address = str(Path(directory) / "hsm.sock")
        log_path = Path(directory) / "worker.log"
        with log_path.open("w") as output, _worker_output(output, terminal) as stream:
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
                deadline = monotonic() + 20
                while not Path(address).exists():
                    assert process.poll() is None, log_path.read_text()
                    assert monotonic() < deadline, "worker never bound its socket"
                    sleep(0.01)
                yield address, Path(directory)
            finally:
                if process.poll() is None:
                    process.send_signal(signal.SIGINT)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()


def _boundary_command(address: str, actions: tuple[int, ...], destination: Path):
    """Retrieve a report through the installed client and its JSON output option."""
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
    """A real terminal retains six timed stages and stops redrawing before play."""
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


@pytest.mark.jax
def test_worker_serves_forward_and_historical_reproduction_commands() -> None:
    """Independent commands share one forward history and immutable old reports."""
    with _worker() as (address, directory):
        opening = _boundary_command(address, (), directory / "opening.json")
        second = _boundary_command(address, (28, 7), directory / "second.json")
        first = _boundary_command(address, (28,), directory / "first.json")
        third = _boundary_command(address, (28, 7, 9), directory / "third.json")
        with ThreadPoolExecutor() as clients:
            extension = clients.submit(
                _boundary_command, address, PRESET_ACTIONS, directory / "last.json"
            )
            deadline = monotonic() + 600
            while (
                "Profiler boundary 4 ready."
                not in (directory / "worker.log").read_text()
            ):
                assert not extension.done()
                assert monotonic() < deadline
                sleep(0.01)
            cached = _boundary_command(address, (28, 7), directory / "cached.json")
            assert not extension.done(), "cached request waited for the whole extension"
            final = extension.result()
        history = [
            _boundary_command(
                address, PRESET_ACTIONS[:turn], directory / f"{turn}.json"
            )
            for turn in range(4, 27)
        ]
    assert [
        item["result"]["played_actions"] for item in (opening, first, second, third)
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
        item["result"]["timings"]["catalogue_compilation"] == 0 for item in history
    )


@pytest.mark.jax
def test_installed_rollout_command_retains_standalone_json_output(tmp_path) -> None:
    """The ordinary timing command still completes a real corpus game without HSM."""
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
        env={**os.environ, "HSM_PROFILER_SOCKET": str(tmp_path / "unused.sock")},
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

from __future__ import annotations

import json
import os
import queue
import re
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import TextIO

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
TERMINAL_BROWSER_SCRIPT = REPO_ROOT / Path(
    "tests/src/hanabi_live/terminal_browser_smoke.mjs",
)
JOIN_PATTERN = re.compile(r"https?://\S+/join/[^\s\x1b]+")


def _collect_output(stream: TextIO, output_lines: queue.Queue[str]) -> None:
    """Exercise collect output at the test boundary.

    Args:
        stream: Scenario value for stream.
        output_lines: Scenario value for output lines.
    """
    # Preserve the collect output behavior used by this scenario.
    for line in stream:
        output_lines.put(line)


def _browser_environment(result: Path, screenshot: Path) -> dict[str, str]:
    """Exercise browser environment at the test boundary.

    Args:
        result: Scenario value for result.
        screenshot: Scenario value for screenshot.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the browser environment behavior used by this scenario.
    npm_root = subprocess.check_output(
        ["npm", "root", "-g"],
        cwd=REPO_ROOT,
        text=True,
    ).strip()
    node_paths = [str(REPO_ROOT / "node_modules"), npm_root]
    if os.environ.get("NODE_PATH"):
        node_paths.append(os.environ["NODE_PATH"])
    return os.environ | {
        "NODE_PATH": os.pathsep.join(node_paths),
        "HANABI_LIVE_TERMINAL_REPO_ROOT": str(REPO_ROOT),
        "HANABI_LIVE_TERMINAL_RESULT": str(result),
        "HANABI_LIVE_TERMINAL_SCREENSHOT": str(screenshot),
    }


def _wait_for_launch(
    process: subprocess.Popen[str],
    output_lines: queue.Queue[str],
    capture: Path,
    *,
    timeout_seconds: float,
) -> tuple[str, str, list[str]]:
    """Exercise wait for launch at the test boundary.

    Args:
        process: Scenario value for process.
        output_lines: Scenario value for output lines.
        capture: Scenario value for capture.
        timeout_seconds: Scenario value for timeout seconds.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the wait for launch behavior used by this scenario.
    deadline = time.monotonic() + timeout_seconds
    output: list[str] = []
    join_url: str | None = None
    while time.monotonic() < deadline:
        try:
            line = output_lines.get(timeout=0.25)
        except queue.Empty:
            if process.poll() is not None:
                break
        else:
            output.append(line)
            match = JOIN_PATTERN.search(line)
            if match is not None:
                join_url = match.group(0)
        if join_url is not None and capture.exists():
            launch_url = capture.read_text().strip()
            if launch_url:
                return join_url, launch_url, output
    raise AssertionError(
        "Terminal CLI did not open its browser link.\n" + "".join(output)
    )


def _interrupt_process_group(process: subprocess.Popen[str]) -> None:
    """Exercise interrupt process group at the test boundary.

    Args:
        process: Scenario value for process.
    """
    # Preserve the interrupt process group behavior used by this scenario.
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGINT)
    try:
        process.wait(timeout=90)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=30)


def _wait_for_process_exit(pid: int, *, timeout_seconds: float) -> None:
    """Exercise wait for process exit at the test boundary.

    Args:
        pid: Scenario value for pid.
        timeout_seconds: Scenario value for timeout seconds.
    """
    # Preserve the wait for process exit behavior used by this scenario.
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    raise AssertionError(
        f"terminal shell {pid} remained after hanabi-live stopped",
    )


def _assert_compose_stopped(output: list[str]) -> None:
    """Exercise assert compose stopped at the test boundary.

    Args:
        output: Scenario value for output.
    """
    # Preserve the assert compose stopped behavior used by this scenario.
    compose_ps = subprocess.run(
        [
            "docker",
            "compose",
            "--project-name",
            "llm-hanabi",
            "--env-file",
            "configs/hanabi_live/hanabi-live.local.env",
            "-f",
            "docker-compose.hanabi-live.yml",
            "ps",
            "-a",
            "-q",
        ],
        cwd=REPO_ROOT,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert compose_ps.stdout.strip() == "", "".join(output)


@pytest.mark.hanabi_live_compose
def test_terminal_survives_minimize_and_reload_then_stops_with_cli(
    tmp_path: Path,
) -> None:
    """Verify terminal survives minimize and reload then stops with cli using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the terminal survives minimize and reload then stops with cli scenario and
    # check its observable outcome.
    if os.environ.get("RUN_HANABI_LIVE_TERMINAL_SMOKE") != "1":
        pytest.skip(
            "set RUN_HANABI_LIVE_TERMINAL_SMOKE=1 to run terminal smoke",
        )

    browser_capture = tmp_path / "browser-url"
    browser_shim = tmp_path / "capture-browser"
    browser_shim.write_text(
        '#!/bin/sh\nprintf \'%s\' "$1" > "$HANABI_LIVE_BROWSER_CAPTURE"\n',
    )
    browser_shim.chmod(0o700)
    process = _terminal_survives_minimize_and_reload_then_stops_with_cli_process(browser_capture, browser_shim)
    assert process.stdout is not None
    output_lines: queue.Queue[str] = queue.Queue()
    reader = _terminal_survives_minimize_and_reload_then_stops_with_cli_reader(output_lines, process)
    reader.start()
    captured: list[str] = []
    result_path = tmp_path / "terminal-result.json"
    screenshot_setting = os.environ.get("HANABI_LIVE_TERMINAL_SMOKE_SCREENSHOT")
    screenshot_path = _terminal_survives_minimize_and_reload_then_stops_with_cli_screenshot_path(screenshot_setting, tmp_path)
    result: dict[str, int] | None = None
    try:
        join_url, launch_url, captured = _wait_for_launch(
            process,
            output_lines,
            browser_capture,
            timeout_seconds=600,
        )
        assert "/launch/" not in join_url
        assert launch_url != join_url
        subprocess.run(['node', str(TERMINAL_BROWSER_SCRIPT), launch_url], cwd=REPO_ROOT, env=_browser_environment(result_path, screenshot_path), check=True, text=True)
        result = json.loads(result_path.read_text())
    finally:
        _interrupt_process_group(process)
        reader.join(timeout=5)
        while not output_lines.empty():
            captured.append(output_lines.get_nowait())

    assert result is not None
    assert screenshot_path.stat().st_size > 0
    assert process.returncode in {0, 130, -signal.SIGINT}
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", result["port"]), timeout=0.2)
    _wait_for_process_exit(result["shellPid"], timeout_seconds=5)
    _assert_compose_stopped(captured)


def _terminal_survives_minimize_and_reload_then_stops_with_cli_process(browser_capture, browser_shim):
    """Build the process scenario value.

    Args:
        browser_capture: Existing value from the test scenario.
        browser_shim: Existing value from the test scenario.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return subprocess.Popen(['uv', 'run', 'hanabi-live', '--unified', '--terminal', '--num-players', '5', '--seed', '0'], cwd=REPO_ROOT, env=os.environ | {'BROWSER': str(browser_shim), 'HANABI_LIVE_BROWSER_CAPTURE': str(browser_capture), 'PYTHONUNBUFFERED': '1'}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)


def _terminal_survives_minimize_and_reload_then_stops_with_cli_reader(output_lines, process):
    """Build the reader scenario value.

    Args:
        output_lines: Existing value from the test scenario.
        process: Existing value from the test scenario.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return threading.Thread(target=_collect_output, args=(process.stdout, output_lines), daemon=True)


def _terminal_survives_minimize_and_reload_then_stops_with_cli_screenshot_path(screenshot_setting, tmp_path):
    """Build the screenshot path scenario value.

    Args:
        screenshot_setting: Existing value from the test scenario.
        tmp_path: Existing value from the test scenario.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return Path(screenshot_setting) if screenshot_setting is not None else tmp_path / 'terminal-browser-smoke.png'

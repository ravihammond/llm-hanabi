from __future__ import annotations

import os
import queue
import re
import signal
import subprocess
import threading
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
UNIFIED_BROWSER_SCRIPT = REPO_ROOT / "tests/src/hanabi_live/unified_browser_smoke.mjs"
UNIFIED_JOIN_PATTERN = re.compile(r"https?://\S+/join/[^\s\x1b]+")


def _playwright_environment(join_url: str, screenshot: Path) -> dict[str, str]:
    """Exercise playwright environment at the test boundary.

    Args:
        join_url: Scenario value for join url.
        screenshot: Scenario value for screenshot.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the playwright environment behavior used by this scenario.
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
        "HANABI_LIVE_UNIFIED_JOIN_URL": join_url,
        "HANABI_LIVE_UNIFIED_SCREENSHOT": str(screenshot),
    }


def _wait_for_unified_join_link(
    process: subprocess.Popen[str],
    output_lines: queue.Queue[str],
    *,
    timeout_seconds: float,
) -> tuple[str, list[str]]:
    """Exercise wait for unified join link at the test boundary.

    Args:
        process: Scenario value for process.
        output_lines: Scenario value for output lines.
        timeout_seconds: Scenario value for timeout seconds.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the wait for unified join link behavior used by this scenario.
    deadline = time.monotonic() + timeout_seconds
    output: list[str] = []
    while time.monotonic() < deadline:
        try:
            line = output_lines.get(timeout=0.25)
        except queue.Empty:
            if process.poll() is not None:
                break
            continue
        output.append(line)
        match = UNIFIED_JOIN_PATTERN.search(line)
        if match is not None:
            return match.group(0), output
    raise AssertionError("Unified CLI did not print a bearer link.\n" + "".join(output))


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


@pytest.mark.hanabi_live_compose
def test_unified_cli_runtime_uses_one_revisioned_browser_controller(
    tmp_path: Path,
) -> None:
    """Verify unified cli runtime uses one revisioned browser controller using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the unified cli runtime uses one revisioned browser controller scenario and
    # check its observable outcome.
    if os.environ.get("RUN_HANABI_LIVE_UNIFIED_SMOKE") != "1":
        pytest.skip("set RUN_HANABI_LIVE_UNIFIED_SMOKE=1 to run unified smoke")

    process = _unified_cli_runtime_uses_one_revisioned_browser_controller_process()
    assert process.stdout is not None
    output_lines: queue.Queue[str] = queue.Queue()

    def collect_output() -> None:
        """Exercise collect output at the test boundary.
        """
        # Preserve the collect output behavior used by this scenario.
        assert process.stdout is not None
        for line in process.stdout:
            output_lines.put(line)

    reader = threading.Thread(target=collect_output, daemon=True)
    reader.start()
    captured: list[str] = []
    try:
        join_url, captured = _wait_for_unified_join_link(
            process,
            output_lines,
            timeout_seconds=600,
        )
        screenshot = tmp_path / "unified-browser-smoke.png"
        subprocess.run(
            ["node", str(UNIFIED_BROWSER_SCRIPT)],
            cwd=REPO_ROOT,
            env=_playwright_environment(join_url, screenshot),
            check=True,
            text=True,
        )
        assert screenshot.stat().st_size > 0
    finally:
        _interrupt_process_group(process)
        reader.join(timeout=5)
        while not output_lines.empty():
            captured.append(output_lines.get_nowait())

    assert process.returncode in {0, 130, -signal.SIGINT}
    compose_ps = _unified_cli_runtime_uses_one_revisioned_browser_controller_compose_ps()
    assert compose_ps.stdout.strip() == "", "".join(captured)


def _unified_cli_runtime_uses_one_revisioned_browser_controller_compose_ps():
    """Build the compose ps scenario value.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return subprocess.run(['docker', 'compose', '--project-name', 'llm-hanabi', '--env-file', 'configs/hanabi_live/hanabi-live.local.env', '-f', 'docker-compose.hanabi-live.yml', 'ps', '-a', '-q'], cwd=REPO_ROOT, check=True, stdout=subprocess.PIPE, text=True)


def _unified_cli_runtime_uses_one_revisioned_browser_controller_process():
    """Build the process scenario value.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return subprocess.Popen(['uv', 'run', 'hanabi-live', '--unified', '--num-players', '5', '--no-browser'], cwd=REPO_ROOT, env=os.environ | {'PYTHONUNBUFFERED': '1'}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)

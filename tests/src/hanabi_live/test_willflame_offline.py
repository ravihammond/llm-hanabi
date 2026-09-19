"""Check that the live Willflame client initializes without internet access."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_willflame_initializes_without_internet() -> None:
    """Run the real bot initialization with external data requests forbidden."""
    # Exercise the willflame initializes without internet scenario and check its observable
    # outcome.
    node = shutil.which("node")
    if node is None:
        pytest.skip("Willflame requires Node.js 22 or newer")
    version = subprocess.run(
        [node, "--version"], capture_output=True, text=True, check=True
    )
    if int(version.stdout.strip().removeprefix("v").split(".")[0]) < 22:
        pytest.skip("Willflame requires Node.js 22 or newer")
    root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [
            node,
            "--experimental-strip-types",
            "--test",
            "tests/src/hanabi_live/willflame_offline.test.mjs",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr

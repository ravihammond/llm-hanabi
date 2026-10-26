from __future__ import annotations

import os
import subprocess
import textwrap
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]


def _write_vanilla_browser_smoke_script(tmp_path: Path) -> Path:
    """Copy the unchanged browser scenario into the temporary workspace.

    Args:
        tmp_path: Pytest temporary directory for this browser run.

    Returns:
        Path to the executable browser scenario.
    """
    # Preserve the original generated script bytes and its temporary location.
    script = tmp_path / "hanabi-live-smoke.mjs"
    script.write_text(
        Path(__file__).with_name("vanilla_browser_smoke.mjs").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    return script


def _run_vanilla_browser_smoke(script: Path) -> None:
    """Exercise run vanilla browser smoke at the test boundary.

    Args:
        script: Scenario value for script.
    """
    # Preserve the run vanilla browser smoke behavior used by this scenario.
    npm_root = subprocess.check_output(
        ["npm", "root", "-g"],
        cwd=REPO_ROOT,
        text=True,
    ).strip()
    node_paths = [str(REPO_ROOT / "node_modules"), npm_root]
    if os.environ.get("NODE_PATH"):
        node_paths.append(os.environ["NODE_PATH"])
    env = os.environ | {"NODE_PATH": os.pathsep.join(node_paths)}
    subprocess.run(
        ["node", str(script)],
        cwd=REPO_ROOT,
        check=True,
        env=env,
        text=True,
    )


@pytest.mark.hanabi_live_compose
def test_compose_stack_starts_observable_vanilla_hanabi_live_game(
    tmp_path: Path,
) -> None:
    """Verify compose stack starts observable vanilla hanabi live game using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the compose stack starts observable vanilla hanabi live game scenario and
    # check its observable outcome.
    if os.environ.get("RUN_HANABI_LIVE_COMPOSE_SMOKE") != "1":
        pytest.skip("set RUN_HANABI_LIVE_COMPOSE_SMOKE=1 to run Compose browser smoke")

    script = _write_vanilla_browser_smoke_script(tmp_path)

    try:
        subprocess.run(
            ["make", "hanabi-live-compose-up"],
            cwd=REPO_ROOT,
            check=True,
            text=True,
        )
        _run_vanilla_browser_smoke(script)
    finally:
        subprocess.run(
            ["make", "hanabi-live-compose-down"],
            cwd=REPO_ROOT,
            check=False,
            text=True,
        )

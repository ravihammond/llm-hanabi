"""Existing WillFlame  scenarios."""

import io
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
BOT_ENGINE = (
    ROOT / "third_party" / "willflame-bot" / "src" / "conventions" / "h-group.js"
)

pytestmark = pytest.mark.jax


def _require_willflame_toolchain() -> None:
    """Skip the external smoke scenario when its required bot toolchain is absent.

    """

    # The real-loop scenario requires both the supported Node version and the vendored
    # bot source.
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required for WillFlame eval smoke tests.")
    version = subprocess.run(
        [node, "--version"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    major = int(version.removeprefix("v").split(".", maxsplit=1)[0])
    if major < 22:
        pytest.skip(f"WillFlame Bot requires Node >=22, found {version}.")
    if not BOT_ENGINE.exists():
        pytest.skip("third_party/willflame-bot is not checked out.")


@pytest.mark.willflame
@pytest.mark.jax
def test_eval_driver_smoke_runs_real_loop_and_writes_results(tmp_path) -> None:
    """Verify eval driver smoke runs real loop and writes results.

    Args:
        tmp_path: Temporary directory supplied by pytest.
    """

    # Run the original real-adapter scenario and verify its results artifact and process
    # cleanup.
    _require_willflame_toolchain()
    from willflame_interface import eval_driver

    policy_config, output_path = _prepare_smoke_policy(tmp_path)

    result = eval_driver.run_eval(
        policy_config=policy_config,
        num_games=3,
        policy_seat=0,
        level=1,
        run_seed=0,
        output_path=output_path,
    )

    assert result.completed_games == 3
    assert len(result.games) == 3
    assert all(0 <= game.score <= 25 for game in result.games)
    assert result.adapter_pid is not None
    with pytest.raises(ProcessLookupError):
        os.kill(result.adapter_pid, 0)
    assert output_path.exists()
    data = json.loads(output_path.read_text())
    assert data["policy_config"] == str(policy_config)
    assert data["run_seed"] == 0
    assert data["level"] == 1
    assert data["requested_games"] == 3
    assert data["completed_games"] == 3
    assert isinstance(data["mean"], float)
    assert isinstance(data["standard_error"], float)
    assert isinstance(data["bomb_out_rate"], float)
    assert data["crash_count"] == 0
    assert data["per_seat"]["bot_seat_1"]["scores"] == [
        game.score for game in result.games
    ]
    assert [game["score"] for game in data["games"]] == [
        game.score for game in result.games
    ]


def _prepare_smoke_policy(tmp_path):
    """Write the existing smoke policy configuration and resolve its output path.

    Args:
        tmp_path: Temporary directory supplied by pytest.

    Returns:
        Policy configuration path and explicit results path.
    """

    # Use the committed proxy weights and the original network configuration for the
    # real-loop scenario.
    params_path = (
        ROOT
        / "src"
        / "obl"
        / "obl_train"
        / "proxy_eval"
        / "bc_test_proxies"
        / "bc_proxy_1"
        / "proxy_1.safetensors"
    )
    policy_config = tmp_path / "bc_policy.yaml"
    policy_config.write_text(
        "\n".join(
            [
                "type: rl_bc",
                f"params_path: {params_path}",
                "network:",
                "  preprocessing_features: [1024]",
                "  lstm_features: [512]",
                "  postprocessing_features: [256]",
                "  dropout: 0.0",
                "  act_fn: gelu",
                "",
            ]
        )
    )
    output_path = tmp_path / "willflame-results.json"

    return policy_config, output_path

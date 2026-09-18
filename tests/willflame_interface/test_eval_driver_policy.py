"""Existing WillFlame policy scenarios."""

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


def test_run_eval_accepts_sampled_action_selection_alias(monkeypatch, tmp_path) -> None:
    """Verify run eval accepts sampled action selection alias.

    Args:
        monkeypatch: Pytest fixture for restoring patched dependencies.
        tmp_path: Temporary directory supplied by pytest.
    """

    # Capture the policy mode and game options to verify the public sampled alias.
    from willflame_interface import eval_driver

    captured = {}
    monkeypatch.setattr(
        eval_driver,
        "_build_policy",
        lambda policy_config, *, env, action_selection: captured.setdefault(
            "selection", action_selection
        )
        or object(),
    )
    monkeypatch.setattr(
        eval_driver,
        "_play_one_game",
        lambda **kwargs: eval_driver.GameResult(
            game_index=kwargs["game_index"],
            policy_seat=0,
            bot_seat=1,
            score=3,
            bombed=True,
            turns=5,
        ),
    )

    eval_driver.run_eval(
        policy_config=tmp_path / "policy.yaml",
        bot_url="ws://127.0.0.1:12345",
        num_games=1,
        policy_seat=0,
        action_selection="sampled",
        output_path=tmp_path / "results.json",
    )

    assert captured["selection"] == "sample"


def test_run_eval_writes_model_and_seed_identity_to_results(
    monkeypatch, tmp_path
) -> None:
    """Verify run eval writes model and seed identity to results.

    Args:
        monkeypatch: Pytest fixture for restoring patched dependencies.
        tmp_path: Temporary directory supplied by pytest.
    """

    # Supply checkpoint and seed identities and check the original serialized model
    # metadata.
    from willflame_interface import eval_driver

    output_path = tmp_path / "results.json"
    checkpoint_dir = tmp_path / "checkpoint"
    seed_file = checkpoint_dir / "seed_3.safetensors"
    synthesized_policy = tmp_path / "synthesized.yaml"

    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        eval_driver, "_resolve_policy_config", lambda **kwargs: synthesized_policy
    )
    monkeypatch.setattr(
        eval_driver,
        "_play_one_game",
        lambda **kwargs: eval_driver.GameResult(
            game_index=kwargs["game_index"],
            policy_seat=0,
            bot_seat=1,
            score=19,
            bombed=False,
            turns=40,
        ),
    )

    eval_driver.run_eval(
        checkpoint_dir=checkpoint_dir,
        seed_file=seed_file,
        bot_url="ws://127.0.0.1:12345",
        num_games=1,
        policy_seat=0,
        output_path=output_path,
    )

    data = json.loads(output_path.read_text())
    assert data["policy_config"] == str(synthesized_policy)
    assert data["checkpoint_dir"] == str(checkpoint_dir)
    assert data["seed_file"] == str(seed_file)


def test_run_eval_checkpoint_source_resolves_relative_model_paths(
    monkeypatch, tmp_path
) -> None:
    """Verify run eval checkpoint source resolves relative model paths.

    Args:
        monkeypatch: Pytest fixture for restoring patched dependencies.
        tmp_path: Temporary directory supplied by pytest.
    """

    # Change the working directory and capture the absolute paths passed to the
    # configuration writer.
    from willflame_interface import eval_driver

    captured = {}
    checkpoint_dir = tmp_path / "checkpoint"
    checkpoint_dir.mkdir()
    seed_file = checkpoint_dir / "seed_3.safetensors"
    seed_file.write_bytes(b"")

    def make_model_cfg(checkpoint_dir_arg, tmp_path_arg, params_path=None):
        """Capture model paths and write the scenario policy configuration.

        Args:
            checkpoint_dir_arg: Checkpoint directory captured by the fake configuration
                writer.
            tmp_path_arg: Temporary configuration path supplied by the driver.
            params_path: Explicit parameter file captured by the fake configuration
                writer.

        Returns:
            Temporary policy configuration path supplied by the driver.
        """

        # Record resolved checkpoint inputs while supplying the same minimal policy
        # YAML.
        captured["checkpoint_dir"] = checkpoint_dir_arg
        captured["params_path"] = params_path
        Path(tmp_path_arg).write_text("type: rl_conv\n")

        return tmp_path_arg

    fake_module = types.SimpleNamespace(make_model_cfg=make_model_cfg)
    monkeypatch.setitem(sys.modules, "obl.obl_train.proxy_eval.run_pipeline_eval", fake_module)
    monkeypatch.setattr(eval_driver, "_ensure_proxy_eval_on_path", lambda: None)
    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        eval_driver,
        "_play_one_game",
        lambda **kwargs: eval_driver.GameResult(
            game_index=kwargs["game_index"],
            policy_seat=0,
            bot_seat=1,
            score=19,
            bombed=False,
            turns=40,
        ),
    )
    monkeypatch.chdir(tmp_path)

    eval_driver.run_eval(
        checkpoint_dir=Path("checkpoint"),
        seed_file=Path("checkpoint/seed_3.safetensors"),
        bot_url="ws://127.0.0.1:12345",
        num_games=1,
        policy_seat=0,
        output_path=tmp_path / "results.json",
    )

    assert captured["checkpoint_dir"] == checkpoint_dir.resolve()
    assert captured["params_path"] == seed_file.resolve()


def test_main_prints_summary_when_all_games_are_excluded(monkeypatch, capsys) -> None:
    """Verify main prints summary when all games are excluded.

    Args:
        monkeypatch: Pytest fixture for restoring patched dependencies.
        capsys: Pytest fixture capturing printed diagnostics.
    """

    # Return an empty aggregate and check the existing unavailable-metric summary
    # formatting.
    from willflame_interface import eval_driver

    monkeypatch.setattr(
        eval_driver,
        "run_eval",
        lambda **kwargs: eval_driver.EvalResult(
            requested_games=1,
            completed_games=0,
            policy_seat=0,
            bot_seat=1,
            level=1,
            action_selection="greedy",
            run_seed=0,
            policy_config=str(kwargs["policy_config"]),
            checkpoint_dir=None,
            seed_file=None,
            adapter_pid=None,
            mean=None,
            standard_error=None,
            bomb_out_rate=None,
            crash_count=1,
            per_seat={},
            games=[],
        ),
    )

    eval_driver.main(
        ["--policy-config", "policy.yaml", "--bot-url", "ws://127.0.0.1:12345"]
    )

    assert "n/a +/- n/a" in capsys.readouterr().out

"""Exercise the shared checkpoint inputs and proxy evaluation commands."""

from pathlib import Path
import sys

import pytest
import yaml

from rl.proxy_eval import manual_game, sample_crossplay
from rl.proxy_eval.pipeline_batched import run_batched_evals
from rl.proxy_eval.pipeline_config import load_model_config
from rl.proxy_eval.policy_config import infer_convention_cfg_from_policy_cfg
from rl.proxy_eval.run_pipeline_eval import PROXY_EVAL_DIR, make_model_cfg, run_sp_eval


@pytest.mark.parametrize("preset", ["ippo_full.yaml", "obl_full.yaml"])
def test_ordinary_proxy_presets_use_raw_scoring(preset: str) -> None:
    """Load the same plain policies used by the Makefile's evaluation commands.

    Args:
        preset: Expanded proxy policy configuration.
    """

    # Exercise the CLI loader before checking the settings passed to the policy.
    path = PROXY_EVAL_DIR / "eval_configs" / preset
    config = sample_crossplay.parse_policy_cfg(path)["train_config"]
    assert config["VERIFIER_TYPE"] == config["REWARD_SHAPING_MODE"] == "none"
    assert not any(key.startswith("CONV_") for key in config)
    assert "CONVENTIONS" not in config and "R_MIX" not in config


@pytest.mark.parametrize("mode", ["none", "h-group"])
def test_pipeline_preserves_checkpoint_mode(tmp_path: Path, mode: str) -> None:
    """Keep the saved convention mode in both proxy evaluation paths.

    Args:
        tmp_path: Empty model directory for checkpoint settings.
        mode: Mode recorded by the trainer.
    """

    # The batched evaluator loads this file directly. The child process gets a copy.
    settings = {"VERIFIER_TYPE": mode, "ENV_KWARGS": {"num_agents": 2}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(settings))
    assert load_model_config(tmp_path, PROXY_EVAL_DIR) == settings

    model_path = make_model_cfg(tmp_path, tmp_path / "model.yaml")
    copied = yaml.safe_load(model_path.read_text())
    assert copied["VERIFIER_TYPE"] == mode
    assert "CONVENTIONS" not in copied
    assert infer_convention_cfg_from_policy_cfg(model_path) == {"VERIFIER_TYPE": mode}
    assert sample_crossplay.load_metric_config(None, model_path, None) == {"VERIFIER_TYPE": mode}


def test_proxy_subprocess_uses_only_requested_scoring(capsys) -> None:
    """Run proxy policies without requesting an extra set of verifier metrics.

    Args:
        capsys: Captures the CLI's dry-run command.
    """

    # A dry run prints the exact arguments sent to the evaluation process.
    run_sp_eval("policy.yaml", num_rollouts=2, gpu=None, dry_run=True)
    command = capsys.readouterr().out
    assert "--pol1_cfg policy.yaml" in command
    assert "--pol2_cfg policy.yaml" in command
    assert "--convention_metrics" not in command
    assert "--convention_cfg" not in command


def _plain_checkpoint(tmp_path: Path) -> Path:
    """Describe a saved actor as a plain training checkpoint.

    Args:
        tmp_path: Directory for temporary pipeline settings.

    Returns:
        Path to the model weights for one seed.
    """

    # Describe the fixture policy as a newly trained plain model.
    fixture = Path(__file__).parents[1] / "models" / "fixtures" / "rcpo_eval_checkpoint"
    config = yaml.safe_load((fixture / "config.yaml").read_text())
    config.pop("CONVENTIONS")
    config.pop("CONV_PI_INJECTION")
    config["VERIFIER_TYPE"] = "none"
    (tmp_path / "pipeline_config.yaml").write_text(yaml.safe_dump(config))
    return fixture / "seed_0.safetensors"


@pytest.mark.jax
def test_batched_proxy_scores_a_plain_policy(tmp_path: Path) -> None:
    """Run a real game from a frozen configuration without a verifier.

    Args:
        tmp_path: Directory for temporary pipeline settings.
    """

    # A single seed without partner bots runs only the batched self-play job.
    scores, failures, *_ = run_batched_evals(
        tmp_path,
        tmp_path,
        [_plain_checkpoint(tmp_path)],
        num_rollouts=1,
        gpu=None,
        resume=False,
        proxy_eval_dir=PROXY_EVAL_DIR,
        bot_configs={},
        build_bot_agent=None,
    )
    assert 0 <= scores[0]["sp"] <= 25
    assert failures[0]["sp"] == float(scores[0]["sp"] == 0)


@pytest.mark.jax
def test_proxy_command_respects_explicit_plain_mode(tmp_path, monkeypatch, capsys) -> None:
    """Score a plain checkpoint when the proxy's metrics flag is enabled.

    Args:
        tmp_path: Directory for the generated proxy policy configuration.
        monkeypatch: Supplies CLI arguments for the evaluation command.
        capsys: Captures score and optional convention reports.
    """

    # Even a metrics request must honour the supplied plain evaluation configuration.
    checkpoint = _plain_checkpoint(tmp_path)
    model = str(make_model_cfg(tmp_path, tmp_path / "model.yaml", checkpoint))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sample_crossplay",
            "--pol1_cfg", model,
            "--pol2_cfg", model,
            "--num_rollouts", "1",
            "--convention_metrics",
            "--convention_cfg", model,
        ],
    )
    sample_crossplay.main()
    output = capsys.readouterr().out
    assert "Cross-play result over 1 rollouts" in output
    assert "Convention rates" not in output


@pytest.mark.jax
def test_manual_proxy_respects_plain_mode(tmp_path, monkeypatch, capsys) -> None:
    """Use the same explicit metric configuration for manual and batched games.

    Args:
        tmp_path: Directory for the evaluation configuration.
        monkeypatch: Supplies the human player choices to the command.
        capsys: Captures the new game's public output.
    """

    # Open a human game and stop at the initial deal, before any input is needed.
    config = tmp_path / "plain.yaml"
    config.write_text("VERIFIER_TYPE: none\n")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "manual_game",
            "--player1", "human",
            "--max_steps", "0",
            "--use_jit", "1",
            "--convention_metrics",
            "--convention_cfg", str(config),
        ],
    )
    manual_game.main()
    assert "Game Ended. Score: 0" in capsys.readouterr().out

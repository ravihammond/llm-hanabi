from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from rl.evaluation import eval_folder

ROOT = Path(__file__).resolve().parents[4]
FIXTURE_CHECKPOINT_DIR = ROOT / "tests" / "src" / "rl" / "models" / "fixtures" / "rcpo_eval_checkpoint"


from tests.src.rl.evaluation.evaluation_test_support import (
    _clear_eval_color_env,
)


def test_parse_args_sets_game_seed_defaults() -> None:
    """Check parse args sets game seed defaults."""

    # Parse the same command arguments before checking the public defaults and flags.
    args = eval_folder.parse_args(["checkpoints"])

    assert args.model_seed == 0
    assert args.game_seed == 0
    assert args.game_index == 0
    assert args.num_games == 5000
    assert args.joint_policy_batch_size == 1
    assert args.all is False
    assert not hasattr(args, "seed")
    assert args.render is False
    assert not hasattr(args, "hsm_performance")
    assert args.remote is None
    assert args.gpu is None
    assert args.remote_root is None
    assert args.no_code_sync is False


def test_parse_args_sets_render_flag() -> None:
    """Check parse args sets render flag."""

    # Parse the same command arguments before checking the public defaults and flags.
    args = eval_folder.parse_args(["checkpoints", "--render"])

    assert args.render is True


def test_main_passes_all_num_games_and_batch_size_to_local_eval(monkeypatch) -> None:
    """Check main passes all num games and batch size to local eval.

    Args:
        monkeypatch: Pytest fixture that restores patched objects and environment variables.
    """

    # Replace local evaluation with a recorder, then inspect the complete forwarded request.
    calls = []

    def fake_run_folder_eval(*args, **kwargs):
        """Record the arguments forwarded by the local command.

        Args:
            *args: Positional arguments recorded from the command interface.
            **kwargs: Keyword arguments recorded or accepted by the test double.
        """

        # Capture both argument forms so the CLI test can compare the full request.
        calls.append((args, kwargs))

    monkeypatch.setattr(eval_folder, "run_folder_eval", fake_run_folder_eval)

    eval_folder.main(
        [
            "checkpoints",
            "--all",
            "--num-games",
            "17",
            "--joint-policy-batch-size",
            "4",
        ]
    )

    assert calls == [
        (
            ("checkpoints",),
            {
                "config_path": None,
                "model_seed": 0,
                "all_models": True,
                "game_seed": 0,
                "game_index": 0,
                "num_games": 17,
                "joint_policy_batch_size": 4,
                "render": False,
            },
        )
    ]


def test_load_eval_config_uses_folder_config_and_normalizes_masks() -> None:
    """Check load eval config uses folder config and normalizes masks."""

    # Load the committed folder configuration and check its evaluation-specific normalization.
    config = eval_folder.load_eval_config(FIXTURE_CHECKPOINT_DIR, None)

    assert config["ACTOR_CRITIC_FOLDER"] == str(FIXTURE_CHECKPOINT_DIR)
    assert config["GREEDY_EVAL"] is True
    assert config["CONV_PI_INJECTION"] == ["None"]


@pytest.mark.jax
def test_plain_checkpoint_scores_self_play_and_cross_play(tmp_path: Path) -> None:
    """Score plain policies without supplying any historical convention settings.

    Args:
        tmp_path: Temporary directory for the selected configuration.
    """

    # Reuse the saved networks and describe their architecture as a plain checkpoint.
    config = yaml.safe_load((FIXTURE_CHECKPOINT_DIR / "config.yaml").read_text())
    config.pop("CONVENTIONS")
    config.pop("CONV_PI_INJECTION")
    config["VERIFIER_TYPE"] = "none"
    config_path = tmp_path / "plain.yaml"
    config_path.write_text(yaml.safe_dump(config))

    # Two models produce two self-play scores and both cross-play seat orders.
    (summary,) = eval_folder.run_folder_eval(
        FIXTURE_CHECKPOINT_DIR,
        config_path=config_path,
        all_models=True,
        num_games=1,
    )
    assert len(summary.sp_scores) == len(summary.xp_scores) == 2
    assert all(0 <= score <= 25 for score in summary.sp_scores + summary.xp_scores)


@pytest.mark.jax
def test_standalone_scoring_runs_without_convention_implementations(tmp_path: Path) -> None:
    """Score an HSM-trained checkpoint with only the game and model installed.

    Args:
        tmp_path: Temporary destination for the evaluation plots.
    """

    # Start a fresh interpreter so previous test imports cannot hide dependencies.
    script = """
import os
import sys
from pathlib import Path

sys.modules["rl.conventions"] = None
from rl.evaluation.eval import evaluate
from rl.evaluation.eval_folder import load_eval_config

os.chdir(sys.argv[1])
config = load_eval_config(Path(sys.argv[2]), None)
config.pop("CONVENTIONS")
config.pop("CONV_PI_INJECTION")
config.update(VERIFIER_TYPE="h-group", NUM_ENVS=1, EVAL_NUM_GAMES=1,
              EVAL_POLICY=True, EVAL_BELIEF_MODEL=True)
evaluate(config)
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), str(FIXTURE_CHECKPOINT_DIR)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("[eval] Joint policies") == 1
    assert "Avg SP:" in result.stdout and "Avg XP:" in result.stdout


def test_print_summary_fallback_score_lists_include_sem(capsys) -> None:
    """Check print summary fallback score lists include sem.

    Args:
        capsys: Pytest fixture capturing terminal output.
    """

    # Render the fixed summary and inspect the score, uncertainty, and color output.
    summary = eval_folder.EvalSummary(
        label="Unlabeled",
        sp_scores=[20.0, 22.0],
        xp_scores=[18.0],
        sp_score_sems=[0.1, 0.2],
        xp_score_sems=[0.3],
    )

    eval_folder.print_summary(summary, checkpoint_paths=[], num_agents=2)

    output = capsys.readouterr().out
    assert "scores: [20.0000 ± 0.1000, 22.0000 ± 0.2000]" in output
    assert "scores: [18.0000 ± 0.3000]" in output


def test_print_summary_uses_minimal_color_when_forced(
    capsys,
    monkeypatch,
) -> None:
    """Check print summary uses minimal color when forced.

    Args:
        capsys: Pytest fixture capturing terminal output.
        monkeypatch: Pytest fixture that restores patched objects and environment variables.
    """

    # Render the fixed summary and inspect the score, uncertainty, and color output.
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.delenv("NO_COLOR", raising=False)
    summary = eval_folder.EvalSummary(
        label="Colored",
        sp_scores=[21.0],
        xp_scores=[],
        sp_score_sems=[0.1],
    )

    eval_folder.print_summary(summary, checkpoint_paths=[], num_agents=2)

    output = capsys.readouterr().out
    assert "\033[" in output
    assert "Results (Colored)" in output
    assert "SP:" in output
    assert "21.0000 ± 0.1000" in output


def test_no_color_overrides_forced_eval_color(capsys, monkeypatch) -> None:
    """Check no color overrides forced eval color.

    Args:
        capsys: Pytest fixture capturing terminal output.
        monkeypatch: Pytest fixture that restores patched objects and environment variables.
    """

    # Set both color overrides and check that the disabling override still wins.
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.setenv("NO_COLOR", "1")
    summary = eval_folder.EvalSummary(
        label="Plain",
        sp_scores=[21.0],
        xp_scores=[],
    )

    eval_folder.print_summary(summary, checkpoint_paths=[], num_agents=2)

    assert "\033[" not in capsys.readouterr().out


def test_discover_checkpoint_paths_returns_sorted_safetensors(tmp_path: Path) -> None:
    """Check discover checkpoint paths returns sorted safetensors.

    Args:
        tmp_path: Isolated directory supplied by pytest.
    """

    # Create checkpoint filenames out of order and check the sorted discovery result.
    (tmp_path / "b.safetensors").write_bytes(b"")
    (tmp_path / "a.safetensors").write_bytes(b"")
    (tmp_path / "not-a-checkpoint.txt").write_text("")

    assert eval_folder.discover_checkpoint_paths(tmp_path) == [
        tmp_path / "a.safetensors",
        tmp_path / "b.safetensors",
    ]


def test_select_checkpoint_paths_keeps_all_for_all_selector(tmp_path: Path) -> None:
    """Check select checkpoint paths keeps all for all selector.

    Args:
        tmp_path: Isolated directory supplied by pytest.
    """

    # Create the original seed filenames and check selection or ambiguity handling.
    checkpoint_paths = [
        tmp_path / "seed_0.safetensors",
        tmp_path / "seed_1.safetensors",
    ]

    assert (
        eval_folder.select_checkpoint_paths(checkpoint_paths, "all") == checkpoint_paths
    )


def test_select_checkpoint_paths_finds_exact_model_seed(tmp_path: Path) -> None:
    """Check select checkpoint paths finds exact model seed.

    Args:
        tmp_path: Isolated directory supplied by pytest.
    """

    # Create the original seed filenames and check selection or ambiguity handling.
    checkpoint_paths = [
        tmp_path / "seed_1.safetensors",
        tmp_path / "seed_10.safetensors",
    ]

    assert eval_folder.select_checkpoint_paths(checkpoint_paths, 1) == [
        tmp_path / "seed_1.safetensors"
    ]


def test_select_checkpoint_paths_rejects_ambiguous_model_seed(tmp_path: Path) -> None:
    """Check select checkpoint paths rejects ambiguous model seed.

    Args:
        tmp_path: Isolated directory supplied by pytest.
    """

    # Create the original seed filenames and check selection or ambiguity handling.
    checkpoint_paths = [
        tmp_path / "seed_1.safetensors",
        tmp_path / "recent_seed1_score20.safetensors",
    ]

    try:
        eval_folder.select_checkpoint_paths(checkpoint_paths, "1")
    except ValueError as exc:
        assert "matched multiple checkpoints" in str(exc)
    else:
        raise AssertionError("expected ambiguous model seed to fail")

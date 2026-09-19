from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from rl.evaluation import eval_folder
from rl.evaluation import cross_play as eval_utils


from tests.src.rl.evaluation.evaluation_test_support import (
    _clear_eval_color_env,
    _two_model_inputs,
    _patch_folder_inputs,
    _record_all_policy_scores,
    _record_default_policy_scores,
    _record_seed_policy_scores,
    _record_render_score,
)
from rl.evaluation import cross_play
from rl.envs import evaluation_environment


def test_run_folder_eval_rejects_game_seed_aliases_before_loading_models(
    tmp_path: Path,
) -> None:
    """Evaluation public Game Seed coordinates cannot wrap modulo 2^32.

    Args:
        tmp_path: Isolated directory supplied by pytest.
    """

    # Reject both overflowing seed coordinates before any checkpoint access can occur.
    with pytest.raises(ValueError, match="unsigned 32-bit"):
        eval_folder.run_folder_eval(
            tmp_path,
            game_seed=4_294_967_295,
            game_index=1,
            num_games=1,
        )
    with pytest.raises(ValueError, match="unsigned 32-bit"):
        eval_folder.run_folder_eval(
            tmp_path,
            game_seed=4_294_967_295,
            game_index=0,
            num_games=2,
        )


def test_run_folder_eval_calls_cross_play_once_for_folder(
    capsys,
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Check run folder eval calls cross play once for folder.

    Args:
        capsys: Pytest fixture capturing terminal output.
        monkeypatch: Pytest fixture that restores patched objects and environment variables.
        tmp_path: Isolated directory supplied by pytest.
    """

    # Record one folder-level score request and check the selected checkpoint and summary output.
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    checkpoint_path = checkpoint_dir / "seed_0.safetensors"
    checkpoint_path.write_bytes(b"")
    config = {
        "SEED": 10,
        "CONVENTIONS": ["play", "chop"],
        "CONV_PI_INJECTION": ["None", "None"],
    }
    calls = []
    _patch_folder_inputs(monkeypatch, config)

    _record_default_policy_scores(monkeypatch, calls)

    summaries = eval_folder.run_folder_eval(checkpoint_dir)
    output = capsys.readouterr().out

    assert calls == [(None, [("params", checkpoint_path.name)], -1, 0, 0, 5000, 1, 1)]
    assert "Eval seed:" not in output
    assert "[eval-folder] Setup" in output
    assert f"Folder: {checkpoint_dir.resolve()}" in output
    assert "Backend:" in output
    assert "Mode: seed 0" in output
    assert "Checkpoints (1):" in output
    assert "seed 0  seed_0.safetensors" in output
    assert "Game seeds: 0..4999 (base 0, index 0, games 5000)" in output
    assert "Policies: 1 total (SP 1, XP 0)" in output
    assert "Conventions: Play, Chop" in output
    assert "Loaded ActorCritic checkpoints:" not in output
    assert "[eval-folder] Evaluation" in output
    assert "starting get_cross_play_scores" not in output
    assert "[eval-folder] Done in " in output
    assert "Avg XP" not in output
    assert "XP scores" not in output
    assert summaries == [
        eval_folder.EvalSummary(
            label="Seed 0",
            sp_scores=[20.0],
            xp_scores=[],
        )
    ]


def test_run_folder_eval_filters_to_model_seed_for_sp_only(
    capsys,
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Check run folder eval filters to model seed for sp only.

    Args:
        capsys: Pytest fixture capturing terminal output.
        monkeypatch: Pytest fixture that restores patched objects and environment variables.
        tmp_path: Isolated directory supplied by pytest.
    """

    # Select one of two Model Seeds and require only its self-play score and labels.
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "seed_0.safetensors").write_bytes(b"")
    seed_one_path = checkpoint_dir / "seed_1.safetensors"
    seed_one_path.write_bytes(b"")
    config = {
        "SEED": 10,
        "CONVENTIONS": ["play", "chop"],
        "CONV_PI_INJECTION": ["None", "None"],
    }
    calls = []

    _patch_folder_inputs(monkeypatch, config)

    _record_seed_policy_scores(monkeypatch, calls)

    summaries = eval_folder.run_folder_eval(
        checkpoint_dir,
        model_seed="1",
        game_seed=1300,
        game_index=2,
    )
    output = capsys.readouterr().out

    assert calls == [([("params", seed_one_path.name)], -1, 10, 1300, 2, 1, 1)]
    assert "Eval seed:" not in output
    assert "Mode: seed 1" in output
    assert "Game seeds: 1302..6301 (base 1300, index 2, games 5000)" in output
    assert "Results (Seed 1)" in output
    assert "SP: avg 21.0000 ± 0.0000 | min 21.0000 | max 21.0000" in output
    assert "Avg XP" not in output
    assert "XP:" not in output
    assert summaries == [
        eval_folder.EvalSummary(
            label="Seed 1",
            sp_scores=[21.0],
            xp_scores=[],
            sp_score_sems=None,
            xp_score_sems=None,
        )
    ]


def test_run_folder_eval_all_models_runs_sp_and_xp(
    capsys,
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Check run folder eval all models runs sp and xp.

    Args:
        capsys: Pytest fixture capturing terminal output.
        monkeypatch: Pytest fixture that restores patched objects and environment variables.
        tmp_path: Isolated directory supplied by pytest.
    """

    # Select both checkpoints and check the reported self-play and ordered cross-play scores.
    checkpoint_dir, seed_zero_path, seed_one_path, config = _two_model_inputs(tmp_path)
    calls = []

    _patch_folder_inputs(monkeypatch, config)

    _record_all_policy_scores(monkeypatch, calls)

    summaries = eval_folder.run_folder_eval(
        checkpoint_dir,
        all_models=True,
        num_games=17,
        joint_policy_batch_size=4,
    )
    output = capsys.readouterr().out

    assert calls == [
        (
            [("params", seed_zero_path.name), ("params", seed_one_path.name)],
            -1,
            17,
            True,
            4,
            4,
        )
    ]
    assert "Mode: all checkpoints" in output
    assert "Policies: 4 total (SP 2, XP 2)" in output
    assert "Policy batch size: 4" in output
    assert "Results (All)" in output
    assert "SP: avg 20.5000 ± 0.5000 | min 20.0000 | max 21.0000" in output
    assert "seed 0  20.0000 ± 1.0000" in output
    assert "seed 1  21.0000 ± 1.0000" in output
    assert "XP: avg 18.5000 ± 0.5000" in output
    assert "seed 0 -> seed 1  18.0000 ± 1.0000" in output
    assert "seed 1 -> seed 0  19.0000 ± 1.0000" in output
    assert "All Avg SP" not in output
    assert summaries == [
        eval_folder.EvalSummary(
            label="All",
            sp_scores=[20.0, 21.0],
            xp_scores=[18.0, 19.0],
            sp_score_sems=[1.0, 1.0],
            xp_score_sems=[1.0, 1.0],
        )
    ]


def test_get_cross_play_scores_uses_num_games_with_explicit_game_seed(
    capsys,
    monkeypatch,
) -> None:
    """Check get cross play scores uses num games with explicit game seed.

    Args:
        capsys: Pytest fixture capturing terminal output.
        monkeypatch: Pytest fixture that restores patched objects and environment variables.
    """

    # Stop before policy initialization and check the printed rollout and seed coordinates.
    class StopAfterRolloutSetup(Exception):
        pass

    class FakeEnv:
        agents = ["agent_0", "agent_1"]
        hand_size = 5
        num_agents = 2

        def action_space(self, _agent):
            """Return the action count needed by the evaluation fixture.

            Args:
                _agent: Unused agent identifier accepted by the environment interface.

            Returns:
                Object exposing the fixture’s action-space size."""

            # Expose the original 21-action space without constructing a real environment.
            return SimpleNamespace(n=21)

    def stop_before_agent_init(*_args, **_kwargs):
        """Stop evaluation after rollout setup has been printed.

        Args:
            *_args: Unused positional arguments accepted by the test double.
            **_kwargs: Unused keyword arguments accepted by the test double.
        """

        # Raise the test sentinel before model initialization or game execution can begin.
        raise StopAfterRolloutSetup

    monkeypatch.setattr(evaluation_environment.jaxmarl, "make", lambda *_args, **_kwargs: FakeEnv())
    monkeypatch.setattr(evaluation_environment, "get_verifier", lambda _cfg: (object(), []))
    monkeypatch.setattr(
        evaluation_environment,
        "BaseConventionRewardWrapper",
        lambda *, env, verifier, r_mix: env,
    )
    monkeypatch.setattr(cross_play, "Agent", stop_before_agent_init)

    with pytest.raises(StopAfterRolloutSetup):
        eval_utils.get_cross_play_scores(
            None,
            ["params"],
            -1,
            {
                "ENV_NAME": "hanabi",
                "ENV_KWARGS": {},
                "CONV_PI_INJECTION": ["None"],
                "VERIFIER_TYPE": "test",
                "EVAL_GAME_SEED": 1300,
                "EVAL_GAME_INDEX": 2,
                "EVAL_NUM_GAMES": 17,
            },
        )

    output = capsys.readouterr().out
    assert "[eval] Joint policies" in output
    assert "Models: 1 | policies: 1 (SP 1, XP 0) | games/policy: 17" in output
    assert "Verifier: test | conv_idx: all" in output
    assert "Game seeds: 1302..1318 (base 1300, index 2)" in output


def test_run_folder_eval_render_uses_single_game_renderer(
    capsys,
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Check run folder eval render uses single game renderer.

    Args:
        capsys: Pytest fixture capturing terminal output.
        monkeypatch: Pytest fixture that restores patched objects and environment variables.
        tmp_path: Isolated directory supplied by pytest.
    """

    # Record the single-game renderer call and check its checkpoint, seed, and score summary.
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    seed_one_path = checkpoint_dir / "seed_1.safetensors"
    seed_one_path.write_bytes(b"")
    config = {
        "SEED": 10,
        "CONVENTIONS": ["play", "chop"],
        "CONV_PI_INJECTION": ["None", "None"],
    }
    render_calls = []

    _patch_folder_inputs(monkeypatch, config)
    monkeypatch.setattr(
        eval_folder,
        "get_cross_play_scores",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("cross-play eval should not run in render mode")
        ),
    )

    _record_render_score(monkeypatch, render_calls)

    summaries = eval_folder.run_folder_eval(
        checkpoint_dir,
        model_seed="1",
        game_seed=1300,
        game_index=2,
        render=True,
    )
    output = capsys.readouterr().out

    assert render_calls == [
        (("params", seed_one_path.name), 1300, 2, seed_one_path, "1")
    ]
    assert "Game seed: 1302 (base 1300, index 2)" in output
    assert "Results (Seed 1)" in output
    assert "SP: avg 19.0000 ± 0.0000 | min 19.0000 | max 19.0000" in output
    assert "Avg XP" not in output
    assert "XP:" not in output
    assert summaries == [
        eval_folder.EvalSummary(
            label="Seed 1",
            sp_scores=[19.0],
            xp_scores=[],
            sp_score_sems=[0.0],
            xp_score_sems=None,
        )
    ]


def test_run_folder_eval_render_rejects_multiple_selected_checkpoints(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Check run folder eval render rejects multiple selected checkpoints.

    Args:
        monkeypatch: Pytest fixture that restores patched objects and environment variables.
        tmp_path: Isolated directory supplied by pytest.
    """

    # Select multiple checkpoints and require the render-mode selection error.
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "seed_0.safetensors").write_bytes(b"")
    (checkpoint_dir / "seed_1.safetensors").write_bytes(b"")
    config = {
        "SEED": 10,
        "CONVENTIONS": ["play"],
        "CONV_PI_INJECTION": ["None"],
    }

    monkeypatch.setattr(
        eval_folder,
        "load_eval_config",
        lambda folder, config_path: config,
    )
    monkeypatch.setattr(
        eval_folder,
        "load_actor_critic_params",
        lambda _paths: (_ for _ in ()).throw(
            AssertionError("params should not load after render guard")
        ),
    )

    with pytest.raises(ValueError, match="--render requires exactly one"):
        eval_folder.run_folder_eval(
            checkpoint_dir,
            model_seed="all",
            render=True,
        )

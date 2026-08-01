from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from obl.obl_train import eval_folder
from obl.obl_train import hanabi_render
from obl.obl_train import utils as eval_utils

ROOT = Path(__file__).resolve().parents[3]
FIXTURE_CHECKPOINT_DIR = ROOT / "tests" / "fixtures" / "rcpo_eval_checkpoint"


@pytest.fixture(autouse=True)
def _clear_eval_color_env(monkeypatch) -> None:
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)


def test_parse_args_sets_game_seed_defaults() -> None:
    args = eval_folder.parse_args(["checkpoints"])

    assert args.model_seed == 0
    assert args.game_seed == 0
    assert args.game_index == 0
    assert args.num_games == 5000
    assert args.joint_policy_batch_size == 1
    assert args.all is False
    assert not hasattr(args, "seed")
    assert args.render is False
    assert args.hsm_performance is False
    assert args.remote is None
    assert args.gpu is None
    assert args.remote_root is None
    assert args.no_code_sync is False


def test_parse_args_sets_render_flag() -> None:
    args = eval_folder.parse_args(["checkpoints", "--render"])

    assert args.render is True


def test_main_passes_all_num_games_and_batch_size_to_local_eval(monkeypatch) -> None:
    calls = []

    def fake_run_folder_eval(*args, **kwargs):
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
                "hsm_performance": False,
            },
        )
    ]


def test_load_eval_config_uses_folder_config_and_normalizes_masks() -> None:
    config = eval_folder.load_eval_config(FIXTURE_CHECKPOINT_DIR, None)

    assert config["ACTOR_CRITIC_FOLDER"] == str(FIXTURE_CHECKPOINT_DIR)
    assert config["GREEDY_EVAL"] is True
    assert config["CONV_PI_INJECTION"] == ["None"]


def test_print_summary_fallback_score_lists_include_sem(capsys) -> None:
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
    (tmp_path / "b.safetensors").write_bytes(b"")
    (tmp_path / "a.safetensors").write_bytes(b"")
    (tmp_path / "not-a-checkpoint.txt").write_text("")

    assert eval_folder.discover_checkpoint_paths(tmp_path) == [
        tmp_path / "a.safetensors",
        tmp_path / "b.safetensors",
    ]


def test_select_checkpoint_paths_keeps_all_for_all_selector(tmp_path: Path) -> None:
    checkpoint_paths = [
        tmp_path / "seed_0.safetensors",
        tmp_path / "seed_1.safetensors",
    ]

    assert (
        eval_folder.select_checkpoint_paths(checkpoint_paths, "all") == checkpoint_paths
    )


def test_select_checkpoint_paths_finds_exact_model_seed(tmp_path: Path) -> None:
    checkpoint_paths = [
        tmp_path / "seed_1.safetensors",
        tmp_path / "seed_10.safetensors",
    ]

    assert eval_folder.select_checkpoint_paths(checkpoint_paths, 1) == [
        tmp_path / "seed_1.safetensors"
    ]


def test_select_checkpoint_paths_rejects_ambiguous_model_seed(tmp_path: Path) -> None:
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


def test_run_remote_folder_eval_syncs_code_and_copies_selected_checkpoint(
    monkeypatch,
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    checkpoint_dir = repo_root / "src" / "obl" / "obl_train" / "outputs" / "run"
    checkpoint_dir.mkdir(parents=True)
    seed_zero_path = checkpoint_dir / "seed_0.safetensors"
    seed_zero_path.write_bytes(b"")
    seed_one_path = checkpoint_dir / "seed_1.safetensors"
    seed_one_path.write_bytes(b"")
    config_path = repo_root / "configs" / "eval.yaml"
    config_path.parent.mkdir()
    config_path.write_text("SEED: 10\n", encoding="utf-8")
    calls = []

    def fake_run(command, **kwargs):
        calls.append((list(command), kwargs))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(eval_folder.subprocess, "run", fake_run)
    args = eval_folder.parse_args(
        [
            str(checkpoint_dir),
            "--remote",
            "arrakis",
            "--remote-root",
            "~/remote/llm-hanabi",
            "--config",
            str(config_path),
            "--model-seed",
            "1",
        ]
    )

    exit_code = eval_folder.run_remote_folder_eval(args, repo_root=repo_root)

    assert exit_code == 0
    assert calls[0] == (
        ["bash", "scripts/mutagen_sync.sh", "arrakis"],
        {"cwd": repo_root},
    )
    checkpoint_rsync = _single_call_with(calls, "rsync", ".safetensors")
    assert str(seed_one_path) in checkpoint_rsync
    assert str(seed_zero_path) not in checkpoint_rsync
    assert checkpoint_rsync[-1] == (
        "arrakis:~/remote/llm-hanabi/src/obl/obl_train/outputs/run/"
    )
    config_rsync = _single_call_with(calls, "rsync", "eval.yaml")
    assert str(config_path) in config_rsync
    assert config_rsync[-1] == "arrakis:~/remote/llm-hanabi/configs/"

    ssh_command = calls[-1][0]
    shell_script = ssh_command[-1]
    assert ssh_command[:4] == ["ssh", "arrakis", "bash", "-lc"]
    assert "cd $HOME/remote/llm-hanabi" in shell_script
    assert "uv run --frozen python -u" in shell_script
    assert "--extra gpu" not in shell_script
    assert "src/obl/obl_train/eval_folder.py" in shell_script
    assert "src/obl/obl_train/outputs/run" in shell_script
    assert "--config" in shell_script
    assert "configs/eval.yaml" in shell_script
    assert "--model-seed 1" in shell_script
    assert "--num-games 5000" in shell_script
    assert "--remote" not in shell_script


def test_run_remote_folder_eval_gpu_sets_cuda_visible_devices(
    monkeypatch,
    tmp_path: Path,
) -> None:
    repo_root, checkpoint_dir = _remote_checkpoint_fixture(tmp_path)
    calls = []

    def fake_run(command, **kwargs):
        calls.append((list(command), kwargs))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(eval_folder.subprocess, "run", fake_run)
    args = eval_folder.parse_args(
        [
            str(checkpoint_dir),
            "--remote",
            "arrakis",
            "--gpu",
            "0,1",
            "--no-code-sync",
        ]
    )

    exit_code = eval_folder.run_remote_folder_eval(args, repo_root=repo_root)

    assert exit_code == 0
    assert calls[0][0][0] == "ssh"
    assert "CUDA_VISIBLE_DEVICES=0,1" in calls[-1][0][-1]
    assert all(
        call[0][:3] != ["bash", "scripts/mutagen_sync.sh", "arrakis"] for call in calls
    )


def test_remote_eval_command_propagates_forced_color(monkeypatch) -> None:
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.delenv("NO_COLOR", raising=False)
    args = eval_folder.parse_args(["checkpoints", "--remote", "arrakis"])

    command = eval_folder.build_remote_eval_command(
        args,
        remote="arrakis",
        remote_root="~/remote/llm-hanabi",
        remote_checkpoint_folder="~/remote/llm-hanabi/checkpoints",
        remote_config_path="~/remote/llm-hanabi/checkpoints/config.yaml",
        explicit_config=False,
    )

    assert "FORCE_COLOR=1" in command[-1]
    assert "uv run --frozen python -u" in command[-1]


def test_remote_eval_command_sets_persistent_jax_compile_cache() -> None:
    args = eval_folder.parse_args(["checkpoints", "--remote", "arrakis"])

    command = eval_folder.build_remote_eval_command(
        args,
        remote="arrakis",
        remote_root="~/remote/llm-hanabi",
        remote_checkpoint_folder="~/remote/llm-hanabi/checkpoints",
        remote_config_path="~/remote/llm-hanabi/checkpoints/config.yaml",
        explicit_config=False,
    )

    assert "JAX_COMPILATION_CACHE_DIR=$HOME/.cache/jax/llm-hanabi " in command[-1]
    assert "mkdir -p $HOME/.cache/jax/llm-hanabi" in command[-1]
    assert "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 " in command[-1]
    assert "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=-1 " in command[-1]


def test_remote_eval_command_passes_joint_policy_batch_size() -> None:
    args = eval_folder.parse_args(
        [
            "checkpoints",
            "--remote",
            "arrakis",
            "--joint-policy-batch-size",
            "4",
        ]
    )

    command = eval_folder.build_remote_eval_command(
        args,
        remote="arrakis",
        remote_root="~/remote/llm-hanabi",
        remote_checkpoint_folder="~/remote/llm-hanabi/checkpoints",
        remote_config_path="~/remote/llm-hanabi/checkpoints/config.yaml",
        explicit_config=False,
    )

    assert "--joint-policy-batch-size 4" in command[-1]


def test_run_remote_folder_eval_all_copies_all_checkpoints(
    monkeypatch,
    tmp_path: Path,
) -> None:
    repo_root, checkpoint_dir = _remote_checkpoint_fixture(tmp_path)
    seed_two_path = checkpoint_dir / "seed_2.safetensors"
    seed_two_path.write_bytes(b"")
    calls = []

    def fake_run(command, **kwargs):
        calls.append((list(command), kwargs))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(eval_folder.subprocess, "run", fake_run)
    args = eval_folder.parse_args(
        [
            str(checkpoint_dir),
            "--remote",
            "arrakis",
            "--all",
            "--no-code-sync",
        ]
    )

    exit_code = eval_folder.run_remote_folder_eval(args, repo_root=repo_root)

    assert exit_code == 0
    checkpoint_rsync = _single_call_with(calls, "rsync", ".safetensors")
    assert str(checkpoint_dir / "seed_0.safetensors") in checkpoint_rsync
    assert str(checkpoint_dir / "seed_1.safetensors") in checkpoint_rsync
    assert str(seed_two_path) in checkpoint_rsync
    assert "--all" in calls[-1][0][-1]


def test_run_folder_eval_rejects_game_seed_aliases_before_loading_models(
    tmp_path: Path,
) -> None:
    """Evaluation public Game Seed coordinates cannot wrap modulo 2^32."""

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
    hsm_performance = {
        "decision_count": 12,
        "rates": {"pruning": {"numerator": 3, "denominator": 12, "value": 0.25}},
    }

    monkeypatch.setattr(
        eval_folder,
        "load_eval_config",
        lambda folder, config_path: config,
    )
    monkeypatch.setattr(
        eval_folder,
        "load_actor_critic_params",
        lambda paths: [("params", path.name) for path in paths],
    )
    monkeypatch.setattr(
        eval_folder,
        "get_verifier",
        lambda cfg: (object(), ["Play", "Chop"]),
    )

    def fake_get_cross_play_scores(
        rng,
        params,
        conv_idx,
        cfg,
        *,
        joint_policy_batch_size=1,
    ):
        calls.append(
            (
                rng,
                params,
                conv_idx,
                cfg["EVAL_GAME_SEED"],
                cfg["EVAL_GAME_INDEX"],
                cfg["EVAL_NUM_GAMES"],
                cfg["EVAL_JOINT_POLICY_BATCH_SIZE"],
                joint_policy_batch_size,
            )
        )
        return (
            np.array([20.0]),
            np.array([]),
            None,
            {"hsm_performance": hsm_performance},
        )

    monkeypatch.setattr(
        eval_folder,
        "get_cross_play_scores",
        fake_get_cross_play_scores,
    )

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
            hsm_performance=hsm_performance,
        )
    ]


def test_run_folder_eval_filters_to_model_seed_for_sp_only(
    capsys,
    monkeypatch,
    tmp_path: Path,
) -> None:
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

    monkeypatch.setattr(
        eval_folder,
        "load_eval_config",
        lambda folder, config_path: config,
    )
    monkeypatch.setattr(
        eval_folder,
        "load_actor_critic_params",
        lambda paths: [("params", path.name) for path in paths],
    )
    monkeypatch.setattr(
        eval_folder,
        "get_verifier",
        lambda cfg: (object(), ["Play", "Chop"]),
    )

    def fake_get_cross_play_scores(
        rng,
        params,
        conv_idx,
        cfg,
        *,
        joint_policy_batch_size=1,
    ):
        calls.append(
            (
                params,
                conv_idx,
                cfg["SEED"],
                cfg["EVAL_GAME_SEED"],
                cfg["EVAL_GAME_INDEX"],
                cfg["EVAL_JOINT_POLICY_BATCH_SIZE"],
                joint_policy_batch_size,
            )
        )
        return np.array([21.0]), np.array([]), None

    monkeypatch.setattr(
        eval_folder,
        "get_cross_play_scores",
        fake_get_cross_play_scores,
    )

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
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    seed_zero_path = checkpoint_dir / "seed_0.safetensors"
    seed_zero_path.write_bytes(b"")
    seed_one_path = checkpoint_dir / "seed_1.safetensors"
    seed_one_path.write_bytes(b"")
    config = {
        "SEED": 10,
        "CONVENTIONS": ["play", "chop"],
        "CONV_PI_INJECTION": ["None", "None"],
    }
    calls = []

    monkeypatch.setattr(
        eval_folder,
        "load_eval_config",
        lambda folder, config_path: config,
    )
    monkeypatch.setattr(
        eval_folder,
        "load_actor_critic_params",
        lambda paths: [("params", path.name) for path in paths],
    )
    monkeypatch.setattr(
        eval_folder,
        "get_verifier",
        lambda cfg: (object(), ["Play", "Chop"]),
    )

    def fake_get_cross_play_scores(
        rng,
        params,
        conv_idx,
        cfg,
        *,
        joint_policy_batch_size=1,
    ):
        calls.append(
            (
                params,
                conv_idx,
                cfg["EVAL_NUM_GAMES"],
                cfg["EVAL_RETURN_SCORE_RAWS"],
                cfg["EVAL_JOINT_POLICY_BATCH_SIZE"],
                joint_policy_batch_size,
            )
        )
        return (
            np.array([20.0, 21.0]),
            np.array([18.0, 19.0]),
            None,
            None,
            None,
            None,
            None,
            None,
            np.array([[19.0, 21.0], [20.0, 22.0]]),
            np.array([[17.0, 19.0], [18.0, 20.0]]),
        )

    monkeypatch.setattr(
        eval_folder,
        "get_cross_play_scores",
        fake_get_cross_play_scores,
    )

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
    class StopAfterRolloutSetup(Exception):
        pass

    class FakeEnv:
        agents = ["agent_0", "agent_1"]
        hand_size = 5
        num_agents = 2

        def action_space(self, _agent):
            return SimpleNamespace(n=21)

    def stop_before_agent_init(*_args, **_kwargs):
        raise StopAfterRolloutSetup

    monkeypatch.setattr(eval_utils.jaxmarl, "make", lambda *_args, **_kwargs: FakeEnv())
    monkeypatch.setattr(eval_utils, "get_verifier", lambda _cfg: (object(), []))
    monkeypatch.setattr(
        eval_utils,
        "BaseConventionRewardWrapper",
        lambda *, env, verifier, r_mix: env,
    )
    monkeypatch.setattr(eval_utils, "Agent", stop_before_agent_init)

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

    monkeypatch.setattr(
        eval_folder,
        "load_eval_config",
        lambda folder, config_path: config,
    )
    monkeypatch.setattr(
        eval_folder,
        "load_actor_critic_params",
        lambda paths: [("params", path.name) for path in paths],
    )
    monkeypatch.setattr(
        eval_folder,
        "get_verifier",
        lambda cfg: (object(), ["Play", "Chop"]),
    )
    monkeypatch.setattr(
        eval_folder,
        "get_cross_play_scores",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("cross-play eval should not run in render mode")
        ),
    )

    def fake_render_self_play_game(params, cfg, *, checkpoint_path, model_seed):
        render_calls.append(
            (
                params,
                cfg["EVAL_GAME_SEED"],
                cfg["EVAL_GAME_INDEX"],
                checkpoint_path,
                model_seed,
            )
        )
        return 19.0

    monkeypatch.setattr(
        eval_folder,
        "render_self_play_game",
        fake_render_self_play_game,
    )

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


def test_format_render_action_describes_discard_slot_with_card_identity() -> None:
    env = _fake_env()
    state = _fake_state()
    state.player_hands[0, 2, 2, 3] = 1

    assert (
        eval_folder.format_render_action(env, state, actor_seat=0, action=2)
        == "Player 0 -> Discard 2 (G4)"
    )


def test_format_render_action_describes_play_slot_with_card_identity() -> None:
    env = _fake_env()
    state = _fake_state()
    state.player_hands[0, 2, 2, 3] = 1

    assert (
        eval_folder.format_render_action(env, state, actor_seat=0, action=7)
        == "Player 0 -> Play 2 (G4)"
    )


def test_format_render_action_can_color_code_card_identity() -> None:
    env = _fake_env()
    state = _fake_state()
    state.player_hands[0, 2, 2, 3] = 1

    styled = eval_folder.format_render_action(
        env,
        state,
        actor_seat=0,
        action=7,
        color=True,
    )

    assert "\033[" in styled
    assert "G4" in styled
    assert "Play" in styled


def test_compact_game_state_renders_complete_authority_snapshot() -> None:
    env = _fake_env()
    state = _fake_state()
    state.seat_order = np.array([1, 0], dtype=np.int32)
    state.player_hands[0, 0, 3, 2] = 1
    state.player_hands[1, 0, 0, 0] = 1
    state.fireworks[0, 0] = 1
    state.discard_pile[0, 4, 4] = 1
    state.num_cards_discarded = np.array(1, dtype=np.int32)

    rows = hanabi_render.format_compact_game_state(
        env,
        state,
        turn=3,
        replay_boundary=3,
        final_round=2,
        player_names=("Alice", "Bob"),
    )

    assert rows[:7] == (
        "Turn 3  •  Replay Boundary 3  •  3 actions completed",
        "Board: score 0/25, clues 8/8, lives 3/3, deck 40",
        "Fireworks: R1 Y0 G0 W0 B0",
        "Discards: B5",
        "Final round: 2 turns remaining",
        "",
        "Hand format: slot actual-card || literal-hints|JAXMARL possibilities",
    )
    assert "Alice — Player 1 seat 0 <- current player" in rows
    assert "  0 W3 || XX|RYGWB12345" in rows
    assert "Bob — Player 0 seat 1" in rows
    assert "  0 R1 || XX|RYGWB12345" in rows


def test_render_result_line_uses_compact_post_action_snapshot() -> None:
    env = _fake_env()
    theme = eval_utils._RenderTheme(enabled=False)
    post_snapshot = {
        "score": 12,
        "clues": 6,
        "lives": 2,
        "deck": 33,
    }

    line = eval_utils._format_step_result(env, post_snapshot, 1.0, theme)

    assert line == "reward +1, score 12/25, clues 6/8, lives 2/3, deck 33"
    assert "->" not in line
    assert ";" not in line


def test_render_turn_header_omits_acting_player_suffix() -> None:
    theme = eval_utils._RenderTheme(enabled=False)

    header = eval_utils._format_turn_header(
        turn=3,
        actor_player=1,
        actor_seat=0,
        theme=theme,
    )

    assert header.endswith("\nTURN 3")
    assert "Acting Player" not in header
    assert "seat" not in header


def test_format_render_action_describes_color_clue() -> None:
    env = _fake_env()
    state = _fake_state()

    assert (
        eval_folder.format_render_action(env, state, actor_seat=1, action=10)
        == "Player 1 -> Hint red"
    )


def test_format_render_action_describes_rank_clue() -> None:
    env = _fake_env()
    state = _fake_state()

    assert (
        eval_folder.format_render_action(env, state, actor_seat=0, action=17)
        == "Player 0 -> Hint 3"
    )


class _FakeEnv:
    agents = ["agent_0", "agent_1"]
    hand_size = 5
    num_agents = 2
    num_colors = 5
    num_ranks = 5
    max_info_tokens = 8
    max_life_tokens = 3
    color_map = ["R", "Y", "G", "W", "B"]

    def action_space(self, _agent):
        return SimpleNamespace(n=21)


def _fake_env() -> _FakeEnv:
    return _FakeEnv()


def _fake_state() -> SimpleNamespace:
    return SimpleNamespace(
        player_hands=np.zeros((2, 5, 5, 5), dtype=np.int32),
        colors_revealed=np.zeros((2, 5, 5), dtype=np.int32),
        ranks_revealed=np.zeros((2, 5, 5), dtype=np.int32),
        card_knowledge=np.ones((2, 5, 25), dtype=np.int32),
        seat_order=np.array([0, 1], dtype=np.int32),
        cur_player_idx=np.array([1, 0], dtype=np.int32),
        score=np.array(0, dtype=np.int32),
        info_tokens=np.ones(8, dtype=np.int32),
        life_tokens=np.ones(3, dtype=np.int32),
        deck=np.ones(40, dtype=np.int32),
        fireworks=np.zeros((5, 5), dtype=np.int32),
        discard_pile=np.zeros((50, 5, 5), dtype=np.int32),
        num_cards_discarded=np.array(0, dtype=np.int32),
    )


def _remote_checkpoint_fixture(tmp_path: Path) -> tuple[Path, Path]:
    repo_root = tmp_path / "repo"
    checkpoint_dir = repo_root / "src" / "obl" / "obl_train" / "outputs" / "run"
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / "seed_0.safetensors").write_bytes(b"")
    (checkpoint_dir / "seed_1.safetensors").write_bytes(b"")
    (checkpoint_dir / "config.yaml").write_text("SEED: 10\n", encoding="utf-8")
    return repo_root, checkpoint_dir


def _single_call_with(calls, command_name: str, contained_text: str) -> list[str]:
    matches = [
        command
        for command, _kwargs in calls
        if command[0] == command_name and any(contained_text in arg for arg in command)
    ]
    assert len(matches) == 1
    return matches[0]

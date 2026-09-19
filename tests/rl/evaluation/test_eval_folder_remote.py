from __future__ import annotations

from pathlib import Path


from rl.evaluation import eval_folder


from tests.rl.evaluation.evaluation_test_support import (
    _clear_eval_color_env,
    _record_subprocess_calls,
    _remote_checkpoint_fixture,
    _remote_config_fixture,
    _single_call_with,
)


def test_run_remote_folder_eval_syncs_code_and_copies_selected_checkpoint(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Check run remote folder eval syncs code and copies selected checkpoint.

    Args:
        monkeypatch: Pytest fixture that restores patched objects and environment variables.
        tmp_path: Isolated directory supplied by pytest.
    """

    # Record every subprocess request, then check copy paths and launch arguments without executing them.
    (repo_root, checkpoint_dir, seed_zero_path, seed_one_path, config_path) = (
        _remote_config_fixture(tmp_path)
    )
    calls = _record_subprocess_calls(monkeypatch)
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
        "arrakis:~/remote/llm-hanabi/artifacts/legacy-obl/obl_train/outputs/run/"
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
    assert "-m rl.evaluation.eval_folder" in shell_script
    assert "artifacts/legacy-obl/obl_train/outputs/run" in shell_script
    assert "--config" in shell_script
    assert "configs/eval.yaml" in shell_script
    assert "--model-seed 1" in shell_script
    assert "--num-games 5000" in shell_script
    assert "--remote" not in shell_script


def test_run_remote_folder_eval_gpu_sets_cuda_visible_devices(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Check run remote folder eval gpu sets cuda visible devices.

    Args:
        monkeypatch: Pytest fixture that restores patched objects and environment variables.
        tmp_path: Isolated directory supplied by pytest.
    """

    # Record every subprocess request, then check copy paths and launch arguments without executing them.
    repo_root, checkpoint_dir = _remote_checkpoint_fixture(tmp_path)
    calls = _record_subprocess_calls(monkeypatch)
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
    """Check remote eval command propagates forced color.

    Args:
        monkeypatch: Pytest fixture that restores patched objects and environment variables.
    """

    # Build the command locally and inspect its flags and environment settings.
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
    """Check remote eval command sets persistent jax compile cache."""

    # Build the command locally and inspect its flags and environment settings.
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
    """Check remote eval command passes joint policy batch size."""

    # Build the command locally and inspect its flags and environment settings.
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
    """Check run remote folder eval all copies all checkpoints.

    Args:
        monkeypatch: Pytest fixture that restores patched objects and environment variables.
        tmp_path: Isolated directory supplied by pytest.
    """

    # Record every subprocess request, then check copy paths and launch arguments without executing them.
    repo_root, checkpoint_dir = _remote_checkpoint_fixture(tmp_path)
    seed_two_path = checkpoint_dir / "seed_2.safetensors"
    seed_two_path.write_bytes(b"")
    calls = _record_subprocess_calls(monkeypatch)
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

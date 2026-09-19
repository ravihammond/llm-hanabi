from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rl.evaluation import eval_folder


@pytest.fixture(autouse=True)
def _clear_eval_color_env(monkeypatch) -> None:
    """Isolate terminal-color choices for the original evaluation cases.

    Args:
        monkeypatch: Pytest fixture that restores patched objects and environment variables.
    """

    # Clear both overrides before each case so ambient terminal settings cannot affect it.
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)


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
        """Return the action count needed by the evaluation fixture.

        Args:
            _agent: Unused agent identifier accepted by the environment interface.

        Returns:
            Object exposing the fixture’s action-space size."""

        # Expose the original 21-action space without constructing a real environment.
        return SimpleNamespace(n=21)


def _fake_env() -> _FakeEnv:
    """Build the renderer’s small environment description.

    Returns:
        Minimal environment metadata used by rendering fixtures."""

    # Supply the shared dimensions and labels used by the rendering assertions.
    return _FakeEnv()


def _fake_state() -> SimpleNamespace:
    """Build the original empty authority snapshot.

    Returns:
        Empty authority state with the original fixed arrays."""

    # Populate the same arrays so render tests can change just the card or clue they exercise.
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
    """Create two checkpoint files and their sidecar configuration.

    Args:
        tmp_path: Isolated directory supplied by pytest.

    Returns:
        Temporary repository root and checkpoint directory."""

    # Build the legacy output layout inside the temporary directory for command construction.
    repo_root = tmp_path / "repo"
    checkpoint_dir = repo_root / "artifacts" / "legacy-obl" / "obl_train" / "outputs" / "run"
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / "seed_0.safetensors").write_bytes(b"")
    (checkpoint_dir / "seed_1.safetensors").write_bytes(b"")
    (checkpoint_dir / "config.yaml").write_text("SEED: 10\n", encoding="utf-8")
    return repo_root, checkpoint_dir


def _single_call_with(calls, command_name: str, contained_text: str) -> list[str]:
    """Find the unique recorded command matching the requested text.

    Args:
        calls: List collecting arguments received by the fake dependency.
        command_name: Executable whose recorded call is selected.
        contained_text: Text required in one of the recorded command arguments.

    Returns:
        The unique recorded command matching both selectors."""

    # Filter the recorded calls before requiring exactly one matching command.
    matches = [
        command
        for command, _kwargs in calls
        if command[0] == command_name and any(contained_text in arg for arg in command)
    ]
    assert len(matches) == 1
    return matches[0]


def _patch_folder_inputs(monkeypatch, config):
    """Replace checkpoint loading and convention lookup for folder tests.

    Args:
        monkeypatch: Pytest fixture that restores patched objects and environment variables.
        config: Evaluation configuration returned by the test loader.
    """

    # Return the supplied configuration and filename-tagged parameters without reading model weights.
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


def _remote_config_fixture(tmp_path):
    """Create two checkpoints with a separately located configuration.

    Args:
        tmp_path: Isolated directory supplied by pytest.

    Returns:
        Repository root, checkpoint directory, both model paths, and config path."""

    # Keep the checkpoint and config destinations distinct so each copy command can be checked.
    repo_root = tmp_path / "repo"
    checkpoint_dir = repo_root / "artifacts" / "legacy-obl" / "obl_train" / "outputs" / "run"
    checkpoint_dir.mkdir(parents=True)
    seed_zero_path = checkpoint_dir / "seed_0.safetensors"
    seed_zero_path.write_bytes(b"")
    seed_one_path = checkpoint_dir / "seed_1.safetensors"
    seed_one_path.write_bytes(b"")
    config_path = repo_root / "configs" / "eval.yaml"
    config_path.parent.mkdir()
    config_path.write_text("SEED: 10\n", encoding="utf-8")
    return repo_root, checkpoint_dir, seed_zero_path, seed_one_path, config_path


def _record_default_policy_scores(monkeypatch, calls):
    """Record default evaluation arguments and return one self-play score.

    Args:
        monkeypatch: Pytest fixture that restores patched objects and environment variables.
        calls: List collecting arguments received by the fake dependency.
    """

    # Install the original fake scorer so the test can inspect seed and batch defaults.
    def fake_get_cross_play_scores(
        rng,
        params,
        conv_idx,
        cfg,
        *,
        joint_policy_batch_size=1,
    ):
        """Capture the scorer arguments and return the case’s fixed arrays.

        Args:
            rng: Random key accepted by the original interface.
            params: Checkpoint parameters supplied by the caller.
            conv_idx: Convention index supplied by the evaluation command.
            cfg: Configuration passed by the evaluation command.
            joint_policy_batch_size: Number of policies requested in one batch.

        Returns:
            The scenario’s fixed score arrays in the original return order."""

        # Record the requested seeds and batching before returning the unchanged score fixture.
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
        return np.array([20.0]), np.array([])

    monkeypatch.setattr(
        eval_folder,
        "get_cross_play_scores",
        fake_get_cross_play_scores,
    )


def _record_seed_policy_scores(monkeypatch, calls):
    """Record selected-seed arguments and return one self-play score.

    Args:
        monkeypatch: Pytest fixture that restores patched objects and environment variables.
        calls: List collecting arguments received by the fake dependency.
    """

    # Keep training and game seeds separate in the captured call for the selection assertions.
    def fake_get_cross_play_scores(
        rng,
        params,
        conv_idx,
        cfg,
        *,
        joint_policy_batch_size=1,
    ):
        """Capture the scorer arguments and return the case’s fixed arrays.

        Args:
            rng: Random key accepted by the original interface.
            params: Checkpoint parameters supplied by the caller.
            conv_idx: Convention index supplied by the evaluation command.
            cfg: Configuration passed by the evaluation command.
            joint_policy_batch_size: Number of policies requested in one batch.

        Returns:
            The scenario’s fixed score arrays in the original return order."""

        # Record the requested seeds and batching before returning the unchanged score fixture.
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


def _record_all_policy_scores(monkeypatch, calls):
    """Record all-model evaluation and return scores with raw samples.

    Args:
        monkeypatch: Pytest fixture that restores patched objects and environment variables.
        calls: List collecting arguments received by the fake dependency.
    """

    # Provide the original self-play and cross-play samples so the report’s means and SEMs can be checked.
    def fake_get_cross_play_scores(
        rng,
        params,
        conv_idx,
        cfg,
        *,
        joint_policy_batch_size=1,
    ):
        """Capture the scorer arguments and return the case’s fixed arrays.

        Args:
            rng: Random key accepted by the original interface.
            params: Checkpoint parameters supplied by the caller.
            conv_idx: Convention index supplied by the evaluation command.
            cfg: Configuration passed by the evaluation command.
            joint_policy_batch_size: Number of policies requested in one batch.

        Returns:
            The scenario’s fixed score arrays in the original return order."""

        # Record the requested seeds and batching before returning the unchanged score fixture.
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


def _record_render_score(monkeypatch, render_calls):
    """Record the single-game renderer and return its original test score.

    Args:
        monkeypatch: Pytest fixture that restores patched objects and environment variables.
        render_calls: List collecting calls to the single-game renderer.
    """

    # Capture checkpoint and game-seed selection before returning the fixture result.
    def fake_render_self_play_game(params, cfg, *, checkpoint_path, model_seed):
        """Capture the rendered checkpoint and game selection.

        Args:
            params: Checkpoint parameters supplied by the caller.
            cfg: Configuration passed by the evaluation command.
            checkpoint_path: Selected checkpoint file.
            model_seed: Training seed used to select the checkpoint.

        Returns:
            The scenario’s fixed game score."""

        # Store the caller’s parameters and seed coordinates before returning the fixed score.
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


def _record_subprocess_calls(monkeypatch):
    """Capture command invocations without starting subprocesses.

    Args:
        monkeypatch: Pytest fixture that restores patched objects and environment variables.

    Returns:
        List populated with the intercepted command arguments and options."""

    # Replace the subprocess runner with a recorder that reports successful completion.
    calls = []

    def fake_run(command, **kwargs):
        """Record one subprocess request and report success.

        Args:
            command: Subprocess argument list recorded without executing it.
            **kwargs: Keyword arguments recorded or accepted by the test double.

        Returns:
            Successful subprocess result accepted by the caller."""

        # Store the command and keyword arguments without contacting a remote host.
        calls.append((list(command), kwargs))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(eval_folder.subprocess, "run", fake_run)
    return calls


def _two_model_inputs(tmp_path):
    """Build the all-model folder and its original convention configuration.

    Args:
        tmp_path: Isolated directory supplied by pytest.

    Returns:
        Checkpoint directory, both model paths, and their evaluation configuration."""

    # Create both seed files before returning their paths and the loader’s configuration.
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
    return checkpoint_dir, seed_zero_path, seed_one_path, config

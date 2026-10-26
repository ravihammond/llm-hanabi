"""Checkpoint resolution and direct evaluation inference contracts."""

from __future__ import annotations

from pathlib import Path

import jax
import numpy as np

from tests.src.rl.models.checkpoint_test_support import (
    _agent_with_live_legal_actions,
    _write_rcpo_checkpoint_folder,
)


def test_rcpo_checkpoint_folder_runs_headless_greedy_inference(
    tmp_path: Path,
) -> None:
    """Check rcpo checkpoint folder runs headless greedy inference.

    Args:
        tmp_path: Isolated directory supplied by pytest.
    """

    # Write the original checkpoint fixture, load it, and check a legal greedy decision.
    checkpoint_dir = _write_rcpo_checkpoint_folder(tmp_path)

    from rl.evaluation.eval_inference import load_eval_inference_policy

    inference = load_eval_inference_policy(checkpoint_dir)
    obs, state = inference.env.reset(jax.random.PRNGKey(0))
    legal_moves = inference.env.get_legal_moves(state)
    agent_id = _agent_with_live_legal_actions(inference, legal_moves)

    hidden_state = inference.initial_hidden_state(batch_size=1)
    result = inference.greedy_action(
        observation=obs[agent_id],
        legal_actions=legal_moves[agent_id],
        hidden_state=hidden_state,
    )

    legal_indices = set(np.where(np.asarray(legal_moves[agent_id]) == 1)[0].tolist())
    assert result.action_index in legal_indices
    assert result.action_label == inference.encode_action(result.action_index)
    assert result.hidden_state is not None



def test_checkpoint_resolution_selects_requested_model_seed(tmp_path: Path) -> None:
    """Model Seed selects one exact checkpoint from the saved-eval folder.

    Args:
        tmp_path: Isolated directory supplied by pytest.
    """

    # Create the original checkpoint names and check the requested training-seed selection.
    from rl.evaluation.eval_inference import resolve_checkpoint_path

    seed_zero = tmp_path / "IPPO_2P_seed_0.safetensors"
    seed_one = tmp_path / "IPPO_2P_seed_1.safetensors"
    seed_zero.write_bytes(b"")
    seed_one.write_bytes(b"")

    assert resolve_checkpoint_path(tmp_path, model_seed=1) == seed_one

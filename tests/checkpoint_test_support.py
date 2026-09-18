"""Original checkpoint fixtures shared by evaluation and Live adapter tests."""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np
import yaml
from flax.traverse_util import flatten_dict
from safetensors.flax import save_file

ROOT = Path(__file__).resolve().parents[1]
OBL_TRAIN_DIR = ROOT / "src" / "obl" / "obl_train"
FIXTURE_CHECKPOINT_DIR = ROOT / "tests" / "fixtures" / "rcpo_eval_checkpoint"


def _agent_with_live_legal_actions(inference, legal_moves) -> str:
    """Find a player with a legal action other than noop.

    Args:
        inference: Loaded policy and environment used for the check.
        legal_moves: Per-player legal-action masks.

    Returns:
        The first agent with a legal action other than noop.
    """

    # Inspect each legal mask in roster order and fail if the fixture has no acting player.
    noop_index = inference.env.action_space(inference.env.agents[0]).n - 1
    for agent_id in inference.env.agents:
        legal_indices = np.where(np.asarray(legal_moves[agent_id]) == 1)[0]
        if any(index != noop_index for index in legal_indices):
            return agent_id
    raise AssertionError("expected at least one non-noop legal action")



def _write_rcpo_checkpoint_folder(
    tmp_path: Path,
    *,
    config_filename: str = "config.yaml",
) -> Path:
    """Write the original small RCPO policy fixture to disk.

    Args:
        tmp_path: Isolated directory supplied by pytest.
        config_filename: Sidecar filename to create beside the checkpoint.

    Returns:
        The directory containing the original checkpoint and sidecar configuration.
    """

    # Initialize the policy from the fixed key before saving comma-flattened parameter names.
    if str(OBL_TRAIN_DIR) not in sys.path:
        sys.path.insert(0, str(OBL_TRAIN_DIR))

    from agent import Agent

    checkpoint_dir = tmp_path / "rcpo-checkpoint"
    checkpoint_dir.mkdir()
    config = _minimal_rcpo_config(checkpoint_dir)
    (checkpoint_dir / config_filename).write_text(yaml.safe_dump(config))

    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    agent = Agent(config, env)
    obs_shape = env.observation_space(env.agents[0]).shape
    if not isinstance(obs_shape, tuple):
        obs_shape = (int(obs_shape),)
    init_x = (
        jnp.zeros((1, env.num_agents, *obs_shape)),
        jnp.zeros(
            (
                1,
                env.num_agents,
                env.hand_size * env.num_colors * env.num_ranks,
            )
        ),
        jnp.zeros((1, env.num_agents)),
        jnp.zeros((1, env.num_agents, env.action_space(env.agents[0]).n)),
    )
    hidden = Agent.initialize_hidden_state(
        config["RNN"],
        config["NUM_RNN_LAYERS"],
        env.num_agents,
        config["LAYER_WIDTH"],
    )
    params = agent.initialize_params(jax.random.PRNGKey(1), hidden, init_x)
    flat_params = {
        ",".join(path): value for path, value in flatten_dict(params).items()
    }
    save_file(flat_params, checkpoint_dir / "seed0.safetensors")
    return checkpoint_dir



def _minimal_rcpo_config(checkpoint_dir: Path) -> dict:
    """Return the bounded feedforward configuration used by inference tests.

    Args:
        checkpoint_dir: Directory containing the checkpoint fixture.

    Returns:
        The original bounded RCPO inference configuration.
    """

    # Disable unrelated training features while retaining the original RCPO and convention settings.
    return {
        "ENV_NAME": "hanabi",
        "ENV_KWARGS": {"num_agents": 2},
        "OBL": False,
        "ACTING_PLAYER_ONLY": False,
        "PUBLIC_RNN": False,
        "ACTOR_FF_STREAM": False,
        "CRITIC_FF_STREAM": False,
        "CRITIC_CENTRALIZED": False,
        "MULTIPLY_PUBLIC_PRIVATE": False,
        "RNN": False,
        "NUM_RNN_LAYERS": 1,
        "NUM_FF_LAYERS": 1,
        "LAYER_WIDTH": 16,
        "TRAIN_BELIEF_MODEL": False,
        "ACTOR_CRITIC_FOLDER": str(checkpoint_dir),
        "GREEDY_EVAL": True,
        "CONSTRAINT_CONTROLLER": "rcpo",
        "VERIFIER_TYPE": "legacy-h-group-flat",
        "CONVENTIONS": ["play"],
        "CONV_PI_INJECTION": False,
    }


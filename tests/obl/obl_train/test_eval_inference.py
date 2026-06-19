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

ROOT = Path(__file__).resolve().parents[3]
OBL_TRAIN_DIR = ROOT / "src" / "obl" / "obl_train"


def test_rcpo_checkpoint_folder_runs_headless_greedy_inference(
    tmp_path: Path,
) -> None:
    checkpoint_dir = _write_rcpo_checkpoint_folder(tmp_path)

    from obl.obl_train.eval_inference import load_eval_inference_policy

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


def test_live_obl_adapter_reuses_eval_inference_seam(tmp_path: Path) -> None:
    checkpoint_dir = _write_rcpo_checkpoint_folder(tmp_path)

    from hanabi_live.adapters.obl_model import load_model_adapter

    adapter = load_model_adapter(str(checkpoint_dir))
    start_game = {
        "game_seed": 400,
        "game_index": 0,
        "deck_order": [{"color": 0, "rank": 0}],
        "seat_order": [0, 1],
        "roster_player_to_seat_id": {"0": "seat_0", "1": "seat_1"},
        "roster_player_id": "roster_player_0",
        "current_seat_id": "seat_0",
    }
    adapter.start_game(start_game)

    inference = adapter.inference
    obs, state = inference.env.reset(jax.random.PRNGKey(0))
    legal_moves = inference.env.get_legal_moves(state)
    agent_id = _agent_with_live_legal_actions(inference, legal_moves)
    legal_labels = [
        inference.encode_action(index)
        for index in np.where(np.asarray(legal_moves[agent_id]) == 1)[0].tolist()
    ]

    action = adapter.choose_action(
        {
            "observation": np.asarray(obs[agent_id]).tolist(),
            "legal_action_mask": np.asarray(legal_moves[agent_id]).tolist(),
            "legal_actions": legal_labels,
        }
    )

    assert action in legal_labels


def test_live_obl_adapter_returns_canonical_live_action_label(tmp_path: Path) -> None:
    checkpoint_dir = _write_rcpo_checkpoint_folder(tmp_path)

    from hanabi_live.adapters.obl_model import load_model_adapter

    adapter = load_model_adapter(str(checkpoint_dir))
    adapter.start_game(_start_game_payload())

    inference = adapter.inference
    obs, state = inference.env.reset(jax.random.PRNGKey(0))
    legal_moves = inference.env.get_legal_moves(state)
    agent_id = _agent_with_live_legal_actions(inference, legal_moves)
    hidden_state = inference.initial_hidden_state(batch_size=1)
    result = inference.greedy_action(
        observation=obs[agent_id],
        legal_actions=legal_moves[agent_id],
        hidden_state=hidden_state,
    )
    legal_labels = [
        _canonical_action_label(inference, index)
        for index in np.where(np.asarray(legal_moves[agent_id]) == 1)[0].tolist()
    ]

    action = adapter.choose_action(
        {
            "observation": np.asarray(obs[agent_id]).tolist(),
            "legal_action_mask": np.asarray(legal_moves[agent_id]).tolist(),
            "legal_actions": legal_labels,
        }
    )

    assert action == _canonical_action_label(inference, result.action_index)


def test_live_obl_adapter_loads_file_model_path_with_sidecar_config(
    tmp_path: Path,
) -> None:
    checkpoint_dir = _write_rcpo_checkpoint_folder(
        tmp_path,
        config_filename="seed0.yaml",
    )

    from hanabi_live.adapters.obl_model import load_model_adapter

    adapter = load_model_adapter(str(checkpoint_dir / "seed0.safetensors"))

    assert adapter.config_path == checkpoint_dir / "seed0.yaml"
    assert adapter.inference.checkpoint_path == checkpoint_dir / "seed0.safetensors"


def _start_game_payload() -> dict:
    return {
        "game_seed": 400,
        "game_index": 0,
        "deck_order": [{"color": 0, "rank": 0}],
        "seat_order": [0, 1],
        "roster_player_to_seat_id": {"0": "seat_0", "1": "seat_1"},
        "roster_player_id": "roster_player_0",
        "current_seat_id": "seat_0",
    }


def _canonical_action_label(inference, action_index: int) -> str:
    hand_size = inference.env.hand_size
    if action_index == inference.env.action_space(inference.env.agents[0]).n - 1:
        return "noop"
    if action_index < hand_size:
        return f"discard_slot_{action_index}"
    if action_index < 2 * hand_size:
        return f"play_slot_{action_index - hand_size}"
    color_count = inference.env.num_colors
    clue_index = action_index - (2 * hand_size)
    if clue_index < color_count:
        return f"clue_color_{clue_index}"
    return f"clue_rank_{clue_index - color_count}"


def _agent_with_live_legal_actions(inference, legal_moves) -> str:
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
        "VERIFIER_TYPE": "h-group",
        "CONVENTIONS": ["play"],
        "CONV_PI_INJECTION": False,
    }

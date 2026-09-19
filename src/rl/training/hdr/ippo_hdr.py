"""Legacy HDR training command."""

import sys
import argparse
import yaml
import jax
import jax.numpy as jnp
import numpy as np
import optax
from typing import NamedTuple, Any
from flax.training.train_state import TrainState
import distrax
import jaxmarl
import wandb
from hydra import initialize, compose
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf, DictConfig
import os
import re
import time
from rl.models.networks import ActorCritic
from rl.envs.rollout import batchify, unbatchify
from rl.models.checkpoint_storage import save_model_checkpoint
from rl.evaluation.cross_play import get_cross_play_scores
from rl.evaluation.evaluation_plots import plot_xp_matrix, generate_action_plots
from rl.training.training_metrics import log_convention_metrics, log_global_metrics
from safetensors.flax import load_file
from flax.traverse_util import unflatten_dict
from rl.conventions.base import BaseConventionRewardWrapper
from rl.envs.wrappers import ConventionRewardLogWrapper
from rl.constraints.adaptive import (
    build_resolved_classifier_for_config,
    compute_training_cost_advantages,
    controller_rollout_lambda,
    init_controller_state,
    normalize_and_combine_actor_advantages,
    normalize_reward_mix,
    update_adaptive_constraints_from_rollout,
    reward_shaping_mode,
)
from rl.game.game_seed import (
    key_from_game_seed,
    keys_from_game_seed_range,
    runtime_key_from_game_seed_key,
)
from rl.conventions.utils import get_verifier
import copy
from functools import partial
from rl.training.hdr.ippo_hdr_setup import (
    build_initial_update_state,
    build_learning_rate_schedule,
    configure_training,
    load_training_parameters,
)
from rl.training.hdr.ippo_hdr_update import build_update_agents
from rl.training.hdr.ippo_hdr_logging import build_training_loop


# Shape suffixes: T=time, E=environments, B=actors, M=minibatch actors,
# L=recurrent layers, W=hidden width, O=observations, A=actions, Y=flattened hands.
class Transition(NamedTuple):
    """Original per-actor rollout fields, including the pre-action recurrent carry."""

    done: jnp.ndarray
    action: jnp.ndarray
    prev_action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    hand: jnp.ndarray
    info: jnp.ndarray
    avail_actions: jnp.ndarray
    env_state: Any
    hidden_state: Any
    conv_action_idxs: jnp.ndarray


def make_train(config, run_name, wandb_run_name):
    """Build the configured legacy HDR training operation.

    Args:
        config: Mutable training and network configuration.
        run_name: Checkpoint filename prefix.
        wandb_run_name: External run label used for checkpoint integration.

    Returns:
        The callable that executes training from one JAX PRNG key.
    """
    # Prepare the environment and checkpoints before binding the existing training phases.
    env, verifier = configure_training(config)
    actor_critic_params_stacked, bc_params = load_training_parameters(config)

    # Bind callbacks after setup so all shared configuration mutations are visible.
    linear_schedule = build_learning_rate_schedule(config)
    _get_init_update_state = build_initial_update_state(config, env, linear_schedule)
    update_agents = build_update_agents(Transition, bc_params, config, env, verifier)
    train = build_training_loop(
        _get_init_update_state,
        actor_critic_params_stacked,
        config,
        run_name,
        update_agents,
        wandb_run_name,
    )

    return train


def _get_run_name_and_tags(config):
    """Derive the established HDR run name and tracking tags.

    Args:
        config: Mutable training and network configuration.

    Returns:
        The run-name prefix and its tracking tags.
    """
    # Name the policy family and player count before appending reward-mixing tags.
    run_name = ""
    tags = []
    num_agents = str(config["ENV_KWARGS"]["num_agents"]) + "P"

    if config["CRITIC_CENTRALIZED"]:
        run_name += "MAPPO"
        tags += ["MAPPO"]
    else:
        run_name += "IPPO_HDR"
        tags += ["IPPO_HDR"]
    run_name += "_" + num_agents
    tags += [num_agents]
    r_mix = normalize_reward_mix(config["R_MIX"], len(config["CONVENTIONS"]))

    if any((any((float(v) != 0.0 for v in t)) for t in r_mix)):
        run_name += "_R_MIX"
        tags += ["R_MIX"]

    return (run_name, tags)


def single_run(config):
    """Configure tracking and execute one legacy HDR training run.

    Args:
        config: Mutable training and network configuration.

    Returns:
        None.
    """
    # Choose the run key before initializing tracking and the training factory.
    if config["SEED"] != False:
        seed = config["SEED"]
    else:
        seed = np.random.randint(10000)
    rng = jax.random.PRNGKey(seed)
    run_name, tags = _get_run_name_and_tags(config)
    wandb_run_name = run_name + config["SUFFIX"]
    run = wandb.init(
        project=config.get("WANDB_PROJECT") or None,
        name=wandb_run_name,
        tags=tags,
        config=config,
        mode=config["WANDB_MODE"],
    )

    with jax.disable_jit(False):
        train_jit = make_train(config, run_name, wandb_run_name)
        out = train_jit(rng)
        run.finish()


def parse_args() -> argparse.Namespace:
    """Parse the legacy experiment or frozen-configuration selection.

    Returns:
        The parsed command-line namespace.
    """
    # Keep the positional experiment and optional frozen YAML route available.
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "experiment",
        nargs="?",
        default="ippo",
        help="Experiment config name (e.g. ippo, ippo_maxent)",
    )
    parser.add_argument(
        "--config-file",
        default=None,
        help="Path to a pre-built config YAML (bypasses hydra composition). Used by pipeline_train.py to run frozen configs.",
    )

    return parser.parse_args()


def main():
    """Load the selected configuration and dispatch one training run.

    Returns:
        None.
    """
    # Prefer an explicitly supplied frozen file over Hydra composition.
    args = parse_args()

    if args.config_file is not None:
        with open(args.config_file) as f:
            cfg_dict = yaml.safe_load(f)
    else:
        with initialize(version_base=None, config_path="../../config"):
            cfg = compose(config_name=args.experiment)
            print(OmegaConf.to_yaml(cfg))
            cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    single_run(cfg_dict)


if __name__ == "__main__":
    main()

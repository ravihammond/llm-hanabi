"""Train an HDR policy against a frozen behavioral-cloning checkpoint."""

import argparse

import jax
import numpy as np
import wandb
import yaml
from hydra import compose, initialize
from omegaconf import OmegaConf

from rl.training.configuration import normalized_training_config
from rl.training.environment import build_environment
from rl.training.hdr.ippo_hdr_logging import build_training_loop
from rl.training.hdr.ippo_hdr_setup import (
    build_initial_update_state,
    build_learning_rate_schedule,
    load_training_parameters,
)
from rl.training.hdr.ippo_hdr_update import build_update_agents
from rl.training.training_setup import configure_training_flags


def make_train(config, run_name, wandb_run_name):
    """Build the HDR policy update and its host loop.

    Args:
        config: Mutable training and network configuration.
        run_name: Checkpoint filename prefix.
        wandb_run_name: External run label used for checkpoint integration.

    Returns:
        The callable that executes training from one JAX PRNG key.
    """
    # Select the same game and optional feedback as ordinary policy training.
    config = normalized_training_config(config)
    env, runtime = build_environment(config)
    configure_training_flags(config, env)
    actor_params, bc_params = load_training_parameters(config)

    # Bind the fixed partner and rollout settings once before compilation.
    initialize_state = build_initial_update_state(
        config, env, build_learning_rate_schedule(config), runtime
    )
    update_agents = build_update_agents(bc_params, config, env, runtime)
    return build_training_loop(
        initialize_state, actor_params, config, run_name, update_agents, wandb_run_name
    )


def _get_run_name_and_tags(config):
    """Derive the HDR run name and tracking tags.

    Args:
        config: Mutable training and network configuration.

    Returns:
        The run-name prefix and its tracking tags.
    """
    # Include the policy family and player count in every recorded run.
    family = "MAPPO" if config["CRITIC_CENTRALIZED"] else "IPPO_HDR"
    players = f"{config['ENV_KWARGS']['num_agents']}P"
    return f"{family}_{players}", [family, players]


def single_run(config):
    """Configure tracking and execute one HDR training run.

    Args:
        config: Mutable training and network configuration.

    Returns:
        None.
    """
    # Choose the run key before initializing tracking and the training factory.
    config = normalized_training_config(config)
    if config["SEED"] is not False:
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
        train_jit(rng)
        run.finish()


def parse_args() -> argparse.Namespace:
    """Parse the HDR experiment or frozen-configuration selection.

    Returns:
        The parsed command-line namespace.
    """
    # Keep the positional experiment and optional frozen YAML route available.
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "experiment",
        nargs="?",
        default="ippo_hdr",
        help="HDR experiment config name (default: ippo_hdr)",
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

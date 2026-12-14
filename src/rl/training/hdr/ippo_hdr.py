"""Train an HDR policy against a frozen behavioral-cloning checkpoint."""

import argparse

import jax
import jax.numpy as jnp
import numpy as np
import yaml
from hydra import compose, initialize
from omegaconf import OmegaConf

from rl.models.checkpoint_storage import checkpoint_directory
from rl.training.configuration import normalized_training_config
from rl.training.environment import build_environment
from rl.training.hdr.ippo_hdr_logging import build_training_loop
from rl.training.hdr.ippo_hdr_setup import (
    build_initial_update_state,
    build_learning_rate_schedule,
    load_training_parameters,
)
from rl.training.recovery import resume_config, training_session
from rl.training.training_setup import configure_training_flags


def make_train(config, run_name, wandb_run_name, *, session=None):
    """Build the HDR policy update and its host loop.

    Args:
        config: Mutable training and network configuration.
        run_name: Checkpoint filename prefix.
        wandb_run_name: External run label used for checkpoint integration.
        session: Recovery session for the current allocation, if requested.

    Returns:
        The callable that executes training from one JAX PRNG key.
    """
    # Select the same game and optional feedback as ordinary policy training.
    config = normalized_training_config(config)
    env, runtime = build_environment(config)
    configure_training_flags(config, env)

    # A restored actor only needs the optimizer and network template. Its parameters
    # and the exact frozen KL reference travel with the recovery checkpoint.
    initial = config
    if session is not None and session.resume:
        initial = dict(config, ACTOR_CRITIC_FOLDER=False)
        actor_params = jnp.zeros(config["NUM_GPUS"])
        bc_params = session.read_frozen()
    else:
        actor_params, bc_params = load_training_parameters(config)

    # Bind the fixed partner and rollout settings once before compilation.
    initialize_state = build_initial_update_state(
        initial, env, build_learning_rate_schedule(config), runtime
    )
    return build_training_loop(
        initialize_state,
        actor_params,
        config,
        run_name,
        wandb_run_name,
        env,
        runtime,
        bc_params,
        session,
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


def single_run(config, *, resume=None):
    """Configure tracking and execute one HDR training run.

    Args:
        config: Mutable training and network configuration.
        resume: Saved run directory replacing the fresh training configuration.

    Returns:
        Final per-device update states for this allocation.
    """
    # Choose the run key before initializing tracking and the training factory.
    if resume is not None:
        config = resume_config(resume, "hdr")
    config = normalized_training_config(config)
    if config["SEED"] is False:
        config["SEED"] = int(np.random.randint(10000))
    rng = jax.random.PRNGKey(config["SEED"])
    config["SAVE_PATH"] = str(checkpoint_directory(config))
    run_name, tags = _get_run_name_and_tags(config)
    wandb_run_name = run_name + config["SUFFIX"]
    with training_session(
        "hdr",
        config,
        config["SAVE_PATH"],
        resume=resume is not None,
        project=config.get("WANDB_PROJECT") or None,
        name=wandb_run_name,
        tags=tags,
        mode=config["WANDB_MODE"],
    ) as session:
        with jax.disable_jit(False):
            return make_train(config, run_name, wandb_run_name, session=session)(rng)


def parse_args() -> argparse.Namespace:
    """Parse the HDR experiment or frozen-configuration selection.

    Returns:
        The parsed command-line namespace.
    """
    # Keep the positional experiment and optional frozen YAML route available.
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "experiment",
        nargs="?",
        help="HDR experiment config name (default: ippo_hdr)",
    )
    source.add_argument("--resume", metavar="DIRECTORY", help="Continue an HDR run.")
    source.add_argument(
        "--config-file",
        default=None,
        help="Path to a pre-built config YAML (bypasses hydra composition). Used by pipeline_train.py to run frozen configs.",
    )

    return parser.parse_args()


def main():
    """Load the selected configuration and dispatch one training run.

    Returns:
        Final per-device update states for this allocation.
    """
    # Prefer an explicitly supplied frozen file over Hydra composition.
    args = parse_args()
    if args.resume:
        return single_run(None, resume=args.resume)
    if args.config_file is not None:
        with open(args.config_file, encoding="utf-8") as experiment:
            cfg_dict = yaml.safe_load(experiment)
    else:
        with initialize(version_base=None, config_path="../../config"):
            cfg = compose(config_name=args.experiment or "ippo_hdr")
            print(OmegaConf.to_yaml(cfg))
            cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    return single_run(cfg_dict)


if __name__ == "__main__":
    main()

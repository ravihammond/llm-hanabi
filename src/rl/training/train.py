"""Build and run OBL/PPO training with optional selected-action conventions."""

from __future__ import annotations

import argparse
from functools import partial
import os
import re
from typing import Any

import jax
import numpy as np
from hydra import compose, initialize
from omegaconf import OmegaConf
import wandb
import yaml

from rl.training.configuration import normalized_training_config
from rl.training.training_loop import run_training
from rl.training.training_setup import build_training_context


def make_train(config: Any, run_name: str, wandb_run_name: str):
    """Build the configured training callable.

    Args:
        config: Mutable resolved training configuration.
        run_name: Stable model and checkpoint run name.
        wandb_run_name: Weights & Biases run name.

    Returns:
        A callable accepting one JAX random key and running training.
    """

    # Build shared dependencies once and bind them to the existing training loop.

    context = build_training_context(config, run_name, wandb_run_name)
    return partial(run_training, context)


def _obl_run_name_and_tags(config: Any, num_agents: str) -> tuple[str, list[str]]:
    """Derive the existing OBL level, name, and ordered tags.

    Args:
        config: Resolved training configuration.
        num_agents: Existing player-count label used in filenames.

    Returns:
        The historical run name and its ordered tags.
    """
    # Read the existing checkpoint level before appending the OBL tags.
    tags: list[str] = []
    if config["BELIEF_MODEL_FOLDER"] is False:
        level = "1"
        tags += ["L1", "CountBM"]
    else:
        filenames = sorted(
            name
            for name in os.listdir(config["BELIEF_MODEL_FOLDER"])
            if name.endswith(".safetensors")
        )
        level = str(int(re.search(r"L(\d+)", filenames[0]).group(1)) + 1)
        tags.append(f"L{level}")
    run_name = f"OBL{level}_{num_agents}_L{level}"
    tags += ["OBL", num_agents, f"L{level}"]
    if config["CRITIC_CENTRALIZED"]:
        run_name += "_CENTRAL"
        tags.append("CENTRAL")
    else:
        run_name += "_LOCAL"
        tags.append("LOCAL")
    return run_name, tags


def _belief_run_name_and_tags(config: Any, num_agents: str) -> tuple[str, list[str]]:
    """Derive the existing belief-training name and ordered tags.

    Args:
        config: Resolved training configuration.
        num_agents: Existing player-count label used in filenames.

    Returns:
        The historical run name and its ordered tags.
    """
    # Keep the checkpoint-derived level in the belief model name.
    tags: list[str] = []
    run_name = f"BM_{num_agents}"
    tags += ["BM", num_agents]
    if config["ACTOR_CRITIC_FOLDER"] is False:
        run_name += "_L0"
        tags.append("L0")
    else:
        filenames = sorted(
            name
            for name in os.listdir(config["ACTOR_CRITIC_FOLDER"])
            if name.endswith(".safetensors")
        )
        level = str(int(re.search(r"L(\d+)", filenames[0]).group(1)))
        run_name += f"_L{level}"
        tags.append(f"L{level}")
    return run_name, tags


def _get_run_name_and_tags(config: Any) -> tuple[str, list[str]]:
    """Derive the historical run name and tags from a training config.

    Args:
        config: Resolved training configuration.

    Returns:
        Run name and ordered tags.
    """

    # Choose the workflow label from the policy and player settings.

    run_name = ""
    tags: list[str] = []
    num_agents = f"{config['ENV_KWARGS']['num_agents']}P"
    if config["TRAIN_POLICY"]:
        if config["OBL"]:
            run_name, tags = _obl_run_name_and_tags(config, num_agents)
        elif config["CRITIC_CENTRALIZED"]:
            run_name = f"MAPPO_{num_agents}"
            tags += ["MAPPO", num_agents]
        else:
            run_name = f"IPPO_{num_agents}"
            tags += [num_agents, "IPPO"]
    elif config["TRAIN_BELIEF_MODEL"]:
        run_name, tags = _belief_run_name_and_tags(config, num_agents)
    return run_name, tags


def single_run(config: Any) -> None:
    """Run one configured training experiment.

    Args:
        config: Resolved training configuration.
    """

    # Resolve one seed and run name before opening the tracking run and training.

    config = normalized_training_config(config)
    seed = config["SEED"] if config["SEED"] is not False else np.random.randint(10000)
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
        make_train(config, run_name, wandb_run_name)(rng)
        run.finish()


def parse_args() -> argparse.Namespace:
    """Parse the training configuration source.

    Returns:
        Parsed training configuration arguments.
    """

    # Accept the existing experiment name or a caller-supplied frozen configuration.

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "experiment",
        nargs="?",
        default="ippo",
        help="Experiment config name (e.g. ippo, ippo_maxent, ippo_maxent_hsm_rcpo)",
    )
    parser.add_argument(
        "--config-file",
        default=None,
        help=(
            "Path to a pre-built config YAML (bypasses hydra composition). "
            "Used by pipeline_train.py to run frozen configs."
        ),
    )
    return parser.parse_args()


def main() -> None:
    """Load a resolved configuration and start training."""

    # Read the selected configuration source before dispatching the existing run mode.

    args = parse_args()
    if args.config_file is not None:
        with open(args.config_file, encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file)
    else:
        with initialize(version_base=None, config_path="../config"):
            hydra_config = compose(config_name=args.experiment)
            print(OmegaConf.to_yaml(hydra_config))
            config = OmegaConf.to_container(hydra_config, resolve=True)
    single_run(config)


if __name__ == "__main__":
    main()

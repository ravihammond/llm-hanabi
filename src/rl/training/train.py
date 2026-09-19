"""Build and run OBL/PPO training with optional selected-action conventions."""

from __future__ import annotations

import argparse
import copy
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

from rl.constraints.adaptive import (
    normalize_reward_mix,
    update_adaptive_constraints_from_rollout,
)
from rl.training.training_evaluation import (
    log_eval_bm_metrics as _log_eval_bm_metrics,
    log_eval_policy_metrics as _log_eval_policy_metrics,
)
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


def log_eval_policy_metrics(context, rng, projection, document):
    """Run the policy-evaluation pathway used by the training host.

    Args:
        context: Shared training dependencies and configuration.
        rng: Evaluation random key from the host loop.
        projection: Host projection of the current training state.
        document: Metric document populated by policy evaluation.

    Returns:
        Random key after the configured policy evaluations.
    """

    # Preserve the public forwarding seam until evaluation ownership is migrated.

    return _log_eval_policy_metrics(context, rng, projection, document)


def log_eval_bm_metrics(context, rng, projection):
    """Run the belief-evaluation pathway used by the training host.

    Args:
        context: Shared training dependencies and configuration.
        rng: Evaluation random key from the host loop.
        projection: Host projection of the current training state.

    Returns:
        Random key after the configured belief evaluations.
    """

    # Keep the existing belief-evaluation forwarding call without changing its inputs.

    return _log_eval_bm_metrics(context, rng, projection)


def _obl_run_name_and_tags(config: Any, num_agents: str) -> tuple[str, list[str]]:
    """Derive the existing OBL level, name, and ordered tags.

    Args:
        config: Resolved training configuration.
        num_agents: Existing player-count label used in filenames.

    Returns:
        The historical run name and its ordered tags.
    """
    # Read the existing checkpoint level before appending the configured OBL tags.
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
    if config.get("CONV_AWARE_BELIEF_MODEL", False):
        run_name += "_CONV_AWARE_BM"
        tags.append("CONV_AWARE_BM_")
    if config["CRITIC_CENTRALIZED"]:
        run_name += "_CENTRAL"
        tags.append("CENTRAL")
    else:
        run_name += "_LOCAL"
        tags.append("LOCAL")
    if config.get("CONV_BELIEF_INJECTION", False):
        run_name += "_BELIEF_INJECTION"
        tags.append("_BELIEF_INJECTION")
    return run_name, tags


def _belief_run_name_and_tags(config: Any, num_agents: str) -> tuple[str, list[str]]:
    """Derive the existing belief-training name and ordered tags.

    Args:
        config: Resolved training configuration.
        num_agents: Existing player-count label used in filenames.

    Returns:
        The historical run name and its ordered tags.
    """
    # Keep checkpoint-derived levels and policy-injection labels in their original order.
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
    injection = config.get("CONV_PI_INJECTION", False)
    injection = [injection] if isinstance(injection, str) else injection
    active = {
        value for value in injection if value and str(value).strip().upper() != "NONE"
    }
    if len(active) == 1:
        (mask_type,) = active
        run_name += f"_{mask_type}_PI_INJECTION"
        tags.append(f"{mask_type}_PI_INJECTION")
    elif active:
        run_name += "_MIXED_PI_INJECTION"
        tags.append("MIXED_PI_INJECTION")
    return run_name, tags


def _get_run_name_and_tags(config: Any) -> tuple[str, list[str]]:
    """Derive the historical run name and tags from a training config.

    Args:
        config: Resolved training configuration.

    Returns:
        Run name and ordered tags.
    """

    # Choose the historical workflow label, then append reward-mixing tags in order.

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
        reward_mix = normalize_reward_mix(
            config.get("R_MIX", False),
            len(config.get("CONVENTIONS", config.get("CONVENTIONS_STR", ["HSM"]))),
        )
        if any(any(float(value) != 0.0 for value in row) for row in reward_mix):
            run_name += "_R_MIX"
            tags.append("R_MIX")
    elif config["TRAIN_BELIEF_MODEL"]:
        run_name, tags = _belief_run_name_and_tags(config, num_agents)
    return run_name, tags


def single_run(config: Any) -> None:
    """Run one configured training experiment.

    Args:
        config: Resolved training configuration.
    """

    # Resolve one seed and run name before opening the tracking run and training.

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


def tune(default_config: Any) -> None:
    """Run the historical action-masking coefficient sweep.

    Args:
        default_config: Base configuration copied for each sweep point.
    """

    # Retain the existing sweep configuration and copy it for every requested point.

    default_config["CHECKPOINTS"] = False
    default_config["TOTAL_TIMESTEPS"] = 1e9
    run_name, tags = _get_run_name_and_tags(default_config)
    wandb_run_name = run_name + default_config["SUFFIX"]
    print("Default Config:", default_config)
    default_seed = (
        default_config["SEED"]
        if default_config["SEED"] is not False
        else np.random.randint(10000)
    )

    def objective() -> None:
        """Run one sweep point supplied by Weights & Biases."""

        # Read the sweep point into an independent copy before starting its training.

        wandb.init(project="multi-sweeps")
        config = copy.deepcopy(default_config)
        config.update(dict(wandb.config))
        print("running experiment with params:", config)
        make_train(config, run_name, wandb_run_name)(jax.random.PRNGKey(default_seed))

    sweep_config = {
        "name": "conv_action_masking_coef_sweep",
        "method": "grid",
        "metric": {"name": "Avg SP", "goal": "maximize"},
        "parameters": {
            "CONV_ACTION_MASKING_COEF": {
                "values": [
                    0.000001,
                    0.000005,
                    0.00001,
                    0.00005,
                    0.0001,
                    0.0005,
                    0.001,
                    0.005,
                    0.01,
                    0.05,
                    0.1,
                    0.2,
                    0.5,
                ]
            }
        },
    }
    wandb.login()
    sweep_id = wandb.sweep(sweep_config, entity="shshnkreddy", project="multi-sweeps")
    wandb.agent(sweep_id, objective)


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
        help="Experiment config name (e.g. ippo, obl, oblpiconv, oblbeliefconv)",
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
    """Load a resolved configuration and start training or tuning."""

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
    if config.get("HYP_TUNE", False):
        tune(config)
    else:
        single_run(config)


if __name__ == "__main__":
    main()

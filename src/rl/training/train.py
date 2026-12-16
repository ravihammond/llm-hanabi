"""Run PPO, OBL, belief and standard HDR experiments on one training loop."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any

import jax
import numpy as np

from rl.training.configuration import (
    load_experiment,
    normalized_policy_config,
    parse_experiment_args,
)
from rl.training.recovery import resume_config, run_directory, training_session
from rl.training.training_loop import run_training
from rl.training.training_setup import build_training_context, checkpoint_level


def make_train(
    config: Any,
    run_name: str,
    wandb_run_name: str | None = None,
    *,
    session=None,
    trainer="train",
):
    """Build the configured training callable.

    Args:
        config: Mutable resolved training configuration.
        run_name: Stable model and checkpoint run name.
        wandb_run_name: Legacy argument. The host session now owns the label.
        session: Recovery owner for this allocation, if enabled.
        trainer: Entry point that selected the experiment.

    Returns:
        A callable accepting one JAX random key and running training.
    """

    # Both launchers restore the original frozen actor without reading its source.
    del wandb_run_name
    restoring = session is not None and session.resume
    frozen = session.read_frozen() if restoring and "KL_COEF" in config else None
    context = build_training_context(
        config,
        run_name,
        restoring=restoring,
        frozen_policy=frozen,
        require_hdr=trainer == "hdr",
    )
    return partial(run_training, context, session=session)


def _input_level(config, key):
    """Read the level of the first checkpoint that the trainer will load.

    Args:
        config: Resolved training settings.
        key: Setting naming the actor or belief checkpoint directory.

    Returns:
        The saved level, starting at zero for an unnumbered external actor.

    Raises:
        ValueError: There is no checkpoint or a belief model has no level.
    """
    # The first device receives the lexicographically first checkpoint.
    folder = Path(config[key])
    checkpoint = min(folder.glob("*.safetensors"), default=None)
    if checkpoint is None:
        raise ValueError(f"No .safetensors files in {key} {folder}.")

    # A policy from outside the OBL chain can seed the first belief model.
    level = checkpoint_level(checkpoint.name)
    if level is None and key == "BELIEF_MODEL_FOLDER":
        raise ValueError(f"Missing belief level in {key} checkpoint {checkpoint}.")
    return level or 0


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
        level = str(_input_level(config, "BELIEF_MODEL_FOLDER") + 1)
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
    level = 0
    if config["ACTOR_CRITIC_FOLDER"] is not False:
        level = _input_level(config, "ACTOR_CRITIC_FOLDER")
    return f"BM_{num_agents}_L{level}", ["BM", num_agents, f"L{level}"]


def run_name_and_tags(config: Any) -> tuple[str, list[str]]:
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
    if "KL_COEF" in config:
        family = "MAPPO" if config["CRITIC_CENTRALIZED"] else "IPPO_HDR"
        return f"{family}_{num_agents}", [family, num_agents]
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


def single_run(config: Any, *, resume=None, trainer="train") -> dict[str, Any]:
    """Train a new experiment or continue one from its saved directory.

    Args:
        config: Resolved settings for a new run, or None on resume.
        resume: Optional run directory with its own frozen settings.
        trainer: Recovery identity of the command that started this run.

    Returns:
        The allocation's final training state on each device.
    """
    # Freeze the actual seed and names, including those derived from previous levels.
    if resume:
        config = resume_config(resume, trainer)
    config = normalized_policy_config(config, require_hdr=trainer == "hdr")
    if config["SEED"] is False:
        config["SEED"] = int(np.random.randint(10000))
    if not resume:
        config["RUN_NAME"], config["RUN_TAGS"] = run_name_and_tags(config)
    run_directory(config, resume)
    name = config["RUN_NAME"]
    label = name + config["SUFFIX"]
    with training_session(
        trainer,
        config,
        config["SAVE_PATH"],
        resume=bool(resume),
        project=config.get("WANDB_PROJECT") or None,
        name=label,
        tags=config["RUN_TAGS"],
        mode=config["WANDB_MODE"],
    ) as session:
        # Rebuild the static functions once, then restore the live game and optimizer.
        with jax.disable_jit(False):
            train = make_train(config, name, session=session, trainer=trainer)
            return train(jax.random.PRNGKey(config["SEED"]))


parse_args = partial(parse_experiment_args, "train")


def run_from_cli(*, trainer="train"):
    """Load a resolved configuration and start training.

    Args:
        trainer: CLI selecting the default preset and recovery identity.

    Returns:
        The final state returned by the selected training run.
    """

    # Read the selected configuration source before dispatching the existing run mode.

    args = parse_args()
    if args.resume:
        return single_run(None, resume=args.resume, trainer=trainer)
    default = "ippo_hdr" if trainer == "hdr" else "ippo"
    config = load_experiment(args, default)
    return single_run(config, trainer=trainer)


def main() -> None:
    """Run the installed training command."""
    # The console script passes its return value to sys.exit.
    run_from_cli()


if __name__ == "__main__":
    main()

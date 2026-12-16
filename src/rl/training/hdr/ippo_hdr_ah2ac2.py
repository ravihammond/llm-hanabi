"""Recurrent HDR training against a frozen AH2AC2 policy."""

import argparse

import hydra
import jax
import ml_collections
from jaxmarl import make
from omegaconf import OmegaConf

from rl.game.game_seed import keys_from_game_seed_range
from rl.metrics.selection import evaluation_range
from rl.models.recurrent import ActorCriticRNN, ActorLstm
from rl.training.configuration import validate_training_config
from rl.training.hdr.ippo_hdr_recurrent_setup import build_training_loop
from rl.training.recovery import resume_config, run_directory, training_session

# Keep the original model imports available to saved training scripts.
__all__ = ["ActorCriticRNN", "ActorLstm", "main", "make_train", "single_run"]


def make_train(config, *, session=None):
    """Build the retained recurrent HDR training operation.

    Args:
        config: Mutable training and network configuration.
        session: Recovery session for the current allocation, if requested.

    Returns:
        A callable accepting the network key and training/evaluation game keys.
    """
    # Reject unavailable modes before constructing the recurrent trainer's games.
    validate_training_config(config, plain_only=True)
    env = make("hanabi", num_agents=config.num_players)
    config.num_actors = env.num_agents * config.num_envs
    config.num_updates = (
        int(config.total_timesteps) // config.num_steps // config.num_envs
    )
    config.minibatch_size = (
        config.num_actors * config.num_steps // config.num_minibatches
    )

    # The reporting loop and compiled evaluator must see the same choices even
    # if the launcher goes on to edit its next experiment.
    config = ml_collections.FrozenConfigDict(config)
    network = ActorCriticRNN.from_config(config.network)
    return build_training_loop(config, env, network, session)


def single_run(config, *, resume=None):
    """Start or recover a recurrent HDR experiment.

    Args:
        config: Original Hydra configuration for a fresh run.
        resume: Saved directory replacing the fresh configuration.

    Returns:
        Last completed runner state and greedy evaluation record.
    """
    # Resolve the BC architecture only once so recovery needs no external files.
    if resume is None:
        validate_training_config(config, plain_only=True)
        network = OmegaConf.load(config.network.config_checkpoint_path)
        # Hydra locks the preset before the BC model supplies its own fields.
        combined = OmegaConf.merge(OmegaConf.to_container(config), {"network": network})
        settings = OmegaConf.to_container(combined, resolve=True)
        # Inherit the cloning seed only when the run has no seed of its own.
        settings["seed"] = settings.get("SEED", settings.get("seed", network.seed))
    else:
        settings = resume_config(resume, "hdr-recurrent")
    validate_training_config(settings, plain_only=True)
    directory = run_directory(settings, resume, key="save_path")
    config = ml_collections.ConfigDict(settings)
    with training_session(
        "hdr-recurrent",
        settings,
        directory,
        resume=resume is not None,
        name=f"seed{config.seed}_{config.wandb_name}",
        project=config.wandb_project,
        mode=config.wandb_mode,
    ) as session:
        # Keep game identities as inputs to the compiled training and evaluation.
        train = make_train(config, session=session)
        games = keys_from_game_seed_range(config.seed, config.num_envs)
        evaluation = keys_from_game_seed_range(*evaluation_range(config))
        return train(jax.random.PRNGKey(config.seed), games, evaluation)


@hydra.main(
    version_base=None, config_path="../../config", config_name="ippo_hdr_ah2ac2"
)
def _hydra_run(config):
    """Run a fresh experiment with the original Hydra overrides.

    Args:
        config: Recurrent preset with the user's overrides.
    """
    # Preserve the original Hydra command when no saved directory is supplied.
    single_run(config)


def main(config=None):
    """Run an explicit experiment, a saved allocation or the Hydra command.

    Args:
        config: Recurrent settings supplied by a Python caller.

    Returns:
        Completed allocation state when invoked directly or with a saved run.
    """
    # Let Hydra own all command-line options except the frozen run selectors.
    if config is not None:
        return single_run(config)
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume", metavar="DIRECTORY")
    source.add_argument("--config-file", metavar="FILE")
    args, remaining = parser.parse_known_args()
    if not (args.resume or args.config_file):
        return _hydra_run()
    if remaining:
        parser.error("Cannot combine frozen settings with Hydra overrides.")
    if args.resume:
        return single_run(None, resume=args.resume)
    return single_run(OmegaConf.load(args.config_file))


if __name__ == "__main__":
    main()

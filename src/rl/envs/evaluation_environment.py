"""Evaluate current checkpoints on Hanabi and reproduce historical policies."""

import jaxmarl
from jaxmarl.wrappers.baselines import LogWrapper


def uses_raw_evaluation(config):
    """Return whether the policy should use ordinary Hanabi legality and scores.

    Args:
        config: Saved policy settings or a standalone evaluation configuration.

    Returns:
        True for plain and HSM checkpoints, including plain configs without a mode.
    """

    # Older unit checkpoints selected their verifier with a convention list alone.
    mode = config.get("VERIFIER_TYPE", "unit" if config.get("CONVENTIONS") else "none")
    return mode in ("none", "h-group")


def get_verifier(config):
    """Resolve the optional historical evaluator and checkpoint display labels.

    Args:
        config: Checkpoint or evaluation settings.

    Returns:
        A historical verifier or None, followed by the checkpoint labels.
    """

    # Only historical policies require imports from the legacy implementation.
    if uses_raw_evaluation(config):
        return None, ["HSM"] if config.get("VERIFIER_TYPE") == "h-group" else []

    from rl.conventions.utils import get_verifier as legacy_verifier

    return legacy_verifier(config)


def build_evaluation_environment(config, *, log_episodes=True):
    """Build the environment used for both scoring and rendered games.

    Args:
        config: Evaluation configuration selecting authority and convention route.
        log_episodes: Keep the logging record required by the game renderer.

    Returns:
        Game environment, optional historical verifier, and raw scoring flag.
    """

    # A rollout that stops on the final turn already has the physical score.
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    verifier, _ = get_verifier(config)
    if verifier is None:
        return LogWrapper(env) if log_episodes else env, None, True

    from rl.conventions.base import BaseConventionRewardWrapper

    return (
        BaseConventionRewardWrapper(env=env, verifier=verifier, r_mix=None),
        verifier,
        False,
    )

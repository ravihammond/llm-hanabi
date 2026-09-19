"""Construct the existing raw or legacy-convention evaluation environment."""

import jaxmarl
from jaxmarl.wrappers.baselines import LogWrapper

from rl.conventions.base import BaseConventionRewardWrapper
from rl.conventions.utils import get_verifier


def build_evaluation_environment(config):
    """Return the environment, legacy verifier, and raw HSM-route flag.

    Args:
        config: Evaluation configuration selecting authority and convention route.

    Returns:
        Wrapped environment, legacy verifier or None, and H-Group route flag.
    """

    # HSM checkpoints use raw scores; legacy configurations retain their wrapper.
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    h_group_route = config.get("VERIFIER_TYPE") == "h-group"
    if h_group_route:
        verifier = None
        env = LogWrapper(env)
    else:
        verifier, _ = get_verifier(config)
        env = BaseConventionRewardWrapper(env=env, verifier=verifier, r_mix=None)
    return env, verifier, h_group_route

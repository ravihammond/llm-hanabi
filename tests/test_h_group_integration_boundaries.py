"""Exercise the proxy evaluator's disconnected H-Group boundary."""

from __future__ import annotations

import jax
import jaxmarl
from jaxmarl.wrappers.baselines import LogWrapper

from obl.obl_train.proxy_eval import sample_crossplay


def test_proxy_evaluation_uses_raw_authority_inside_log_wrapper() -> None:
    """H-Group checkpoints evaluate without an HSM wrapper or metric route.

    Returns:
        None.
    """

    # Ask the public wrapper factory for H-Group evaluation, then inspect its reset state.
    authority = jaxmarl.make("hanabi", num_agents=2)
    wrapped, has_convention_wrapper, labels = (
        sample_crossplay.maybe_wrap_env_with_conventions(
            authority,
            {
                "VERIFIER_TYPE": "h-group",
                "HSM_ENABLE_MCVP": False,
                "ENV_KWARGS": {"num_agents": 2},
            },
        )
    )
    env = LogWrapper(wrapped)
    _, state = env.reset(jax.random.PRNGKey(7))

    assert wrapped is authority
    assert not has_convention_wrapper
    assert labels is None
    assert state.env_state.__class__ is authority.reset(jax.random.PRNGKey(7))[1].__class__
    assert not hasattr(state.env_state, "hsm_lane")

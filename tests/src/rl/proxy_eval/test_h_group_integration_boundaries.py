"""Exercise the proxy evaluator's disconnected H-Group boundary."""

from __future__ import annotations

import jax
import jaxmarl
import pytest
from jaxmarl.wrappers.baselines import LogWrapper

from rl.proxy_eval import sample_crossplay


@pytest.mark.parametrize("mode", ["none", "h-group"])
def test_proxy_evaluation_uses_raw_authority_inside_log_wrapper(mode: str) -> None:
    """Plain and HSM checkpoints both evaluate directly on game authority.

    Args:
        mode: Training mode selected by the checkpoint.
    """

    # Check the configured wrapper and the state it exposes after a real reset.
    authority = jaxmarl.make("hanabi", num_agents=2)
    wrapped, has_convention_wrapper, labels = (
        sample_crossplay.maybe_wrap_env_with_conventions(
            authority,
            {
                "VERIFIER_TYPE": mode,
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

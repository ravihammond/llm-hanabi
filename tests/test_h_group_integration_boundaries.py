"""Exercise the disconnected H-Group evaluation boundary.

The proxy evaluator is a script-style entry point whose sibling network module
is resolved from its own directory when the script is installed or executed.
The test mirrors that import environment before exercising its production
wrapper composition.
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jaxmarl
from jaxmarl.wrappers.baselines import LogWrapper

PROXY_EVAL_ROOT = (
    Path(__file__).resolve().parents[1] / "src" / "obl" / "obl_train" / "proxy_eval"
)
if str(PROXY_EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(PROXY_EVAL_ROOT))

from obl.obl_train.proxy_eval import sample_crossplay


def test_proxy_evaluation_uses_raw_authority_inside_log_wrapper() -> None:
    """H-Group checkpoints evaluate without an HSM wrapper or metric route."""

    authority = jaxmarl.make("hanabi", num_agents=2)
    wrapped, has_convention_wrapper, labels = (
        sample_crossplay.maybe_wrap_env_with_conventions(
            authority,
            {
                "VERIFIER_TYPE": "h-group",
                "HSM_SEMANTIC_PROFILE": "level-1",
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

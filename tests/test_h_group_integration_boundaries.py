"""Exercise the pre-disconnection H-Group evaluation boundary.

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

from obl.obl_train.conventions import h_group


PROXY_EVAL_ROOT = (
    Path(__file__).resolve().parents[1] / "src" / "obl" / "obl_train" / "proxy_eval"
)
if str(PROXY_EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(PROXY_EVAL_ROOT))

from obl.obl_train.proxy_eval import sample_crossplay


def test_proxy_evaluation_initializes_nested_hsm_wrapper_stack() -> None:
    """Verify HSM initialization through the production proxy composition."""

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

    assert has_convention_wrapper
    assert labels
    assert isinstance(state.env_state, h_group.HGroupWrapperState)
    assert int(state.env_state.hsm_lane.archive.transition_count) == 0

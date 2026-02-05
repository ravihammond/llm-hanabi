import jax.numpy as jnp
from jaxmarl.environments.multi_agent_env import MultiAgentEnv
from flax import struct
from typing import Any


@struct.dataclass
class DelegatingEnvStateMixin:
    """Mixin/base for wrapper env states that delegate unknown attrs down env_state chain."""
    env_state: Any  # the wrapped state's object

    def _state_chain(self):
        s = object.__getattribute__(self, "env_state")
        while True:
            yield s
            # walk down common wrapper field name
            if hasattr(s, "env_state"):
                s = getattr(s, "env_state")
            else:
                return

    def unwrap_base(self):
        """Return the deepest/base state (e.g., Hanabi State)."""
        last = None
        for last in self._state_chain():
            pass
        return last

    def __getattr__(self, name: str):
        """
        Delegate missing attributes to wrapped states.
        Called only if normal attribute lookup fails. :contentReference[oaicite:3]{index=3}
        """
        for s in self._state_chain():
            try:
                return getattr(s, name)
            except AttributeError:
                continue
        raise AttributeError(f"{type(self).__name__} (and wrapped states) have no attribute {name!r}")


class BaseEnvWrapper(object):
    """Base class for all jaxmarl wrappers."""

    def __init__(self, env: MultiAgentEnv):
        self._env = env

    def __getattr__(self, name: str):
        return getattr(self._env, name)

    def _batchify_floats(self, x: dict):
        return jnp.stack([x[a] for a in self._env.agents])


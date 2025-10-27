from functools import partial
from flax import struct
import chex
import jax
import jax.numpy as jnp

@struct.dataclass
class LogState:
    env_state: chex.ArrayTree
    ep_return: jnp.ndarray # scalar per env
    ep_length: jnp.ndarray # scalar per env

class LogWrapper:
    """
    Minimal, JIT-friendly episode logger for multi-agent JAX envs.
    Adds to `info`:
      - 'returned_episode_returns'  (float) : return of the episode that *just ended*
      - 'returned_episode_lengths'  (int)   : length of the episode that *just ended*
      - 'returned_episode'          (bool)  : True iff this step ended an episode
    Semantics mirror popular RL wrappers: values are 0 until an episode terminates.
    """

    def __init__(self, env):
        self.env = env

    def __getattr__(self, name):
        if name in ["env", "reset", "step"]:
            return object.__getattribute__(self, name)
        return getattr(self.env, name)

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key):
        # JaxMARL reset(key) -> (obs, env_state)
        obs, env_state = self.env.reset(key)
        state = LogState(
            env_state=env_state,
            ep_return=jnp.array(0.0, dtype=jnp.float32),
            ep_length=jnp.array(0, dtype=jnp.int32),
        )
        return obs, state

    @partial(jax.jit, static_argnums=(0,))
    def step(self, key, state: LogState, action):
        # JaxMARL step(key, state, action) -> (obs, env_state, rewards, dones, info)
        obs, env_state, rewards, dones, info = self.env.step(key, state.env_state, action)

        # coop team reward / termination
        r_all = rewards["__all__"]   # shape: ()
        d_all = dones["__all__"]     # shape: ()

        ep_return = state.ep_return + r_all
        ep_length = state.ep_length + 1

        # Emit episode stats only when an episode ends
        returned_episode = d_all
        returned_episode_returns = jnp.where(returned_episode, ep_return, jnp.zeros_like(ep_return))
        returned_episode_lengths = jnp.where(returned_episode, ep_length, jnp.zeros_like(ep_length))

        # Reset counters on terminal step
        new_ep_return = jnp.where(returned_episode, jnp.array(0.0, jnp.float32), ep_return)
        new_ep_length = jnp.where(returned_episode, jnp.array(0,   jnp.int32),   ep_length)

        new_state = state.replace(
            env_state=env_state,
            ep_return=new_ep_return,
            ep_length=new_ep_length,
        )

        # Merge with existing info (keys are static, so JAX is happy)
        info_out = dict(info) if isinstance(info, dict) else {}
        info_out.update({
            "returned_episode_returns": returned_episode_returns,
            "returned_episode_lengths": returned_episode_lengths,
            "returned_episode": returned_episode,
        })
        return obs, new_state, rewards, dones, info_out

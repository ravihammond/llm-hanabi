from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace
from typing import Any, Callable
from pprint import pprint
from gymnax.environments.spaces import Discrete
from jaxmarl.environments import MultiAgentEnv
from jaxmarl.environments import spaces as JMSpaces
import numpy as np
import inspect

import chex
import jaxmarl
import jax
from flax import struct
from jax import numpy as jnp

from rejax.evaluate import evaluate

INIT_REGISTRATION_KEY = "_rejax_registered_init"


def register_init(func):
    setattr(func, INIT_REGISTRATION_KEY, True)
    return func


class Algorithm(struct.PyTreeNode):
    env: MultiAgentEnv = struct.field(pytree_node=False)
    env_params: Any = struct.field(pytree_node=True)
    eval_callback: Callable = struct.field(pytree_node=False)
    eval_freq: int = struct.field(pytree_node=False, default=4_096)
    skip_initial_evaluation: bool = struct.field(pytree_node=False, default=False)

    obs_space: Any = struct.field(pytree_node=False, default=None)
    action_space: Any = struct.field(pytree_node=False, default=None)

    # Common parameters (excluding algorithm-specific ones)
    total_timesteps: int = struct.field(pytree_node=False, default=131_072)
    learning_rate: chex.Scalar = struct.field(pytree_node=True, default=0.0003)
    gamma: chex.Scalar = struct.field(pytree_node=True, default=0.99)
    max_grad_norm: chex.Scalar = struct.field(pytree_node=True, default=jnp.inf)

    @classmethod
    def create(cls, **config):
        config = deepcopy(config)
        env, env_params, obs_space_dict, action_space_dict = cls.create_env(config)
        max_episode_len = config.pop("max_steps_in_episode", None)
        agents = cls.create_agents(config, env, env_params)

        def eval_callback(algo, ts, rng):
            act = algo.make_act(ts)
            return evaluate(act, rng, env, env_params, 128, max_episode_len)

        return cls(
            env=env,
            env_params=env_params,
            obs_space=obs_space_dict,
            action_space=action_space_dict,
            eval_callback=eval_callback,
            **agents,
            **config,
        )

    def init_state(self, rng):
        state_values = {}
        for _, func in inspect.getmembers(self.__class__, predicate=callable):
            if getattr(func, INIT_REGISTRATION_KEY, False):
                rng, rng_init = jax.random.split(rng, 2)
                state_values.update(func(self, rng_init))

        fields = {k: struct.field(pytree_node=True) for k in state_values}
        annotations = {k: type(v) for k, v in state_values.items()}
        StateCls = type(f"{self.__class__.__name__}State",
                        (struct.PyTreeNode,),
                        {**fields, "__annotations__": annotations})
        return StateCls(**state_values)

    @register_init
    def init_base_state(self, rng: chex.PRNGKey):
        return {"rng": rng}

    
    @classmethod
    def create_env(cls, config):
        env_name = config.pop("env")
        env_params = config.pop("env_params", {})
        num_cards_of_rank = env_params.get("num_cards_of_rank")
        if isinstance(num_cards_of_rank, list):
            env_params["num_cards_of_rank"] = np.asarray(num_cards_of_rank, dtype=int)
        env = jaxmarl.make(env_name, **env_params)

        first = env.agents[0]
        obs_space_dict = env.observation_space(first)
        action_space_dict = env.action_space(first)

        print("\n[create_env() algorithm.py] env_name =", env_name)
        print("[create_env() algorithm.py] agents =", env.agents)
        print("[create_env() algorithm.py] obs_space (first agent):", _describe_space(obs_space_dict))
        print("[create_env() algorithm.py] action_space (first agent):", _describe_space(action_space_dict))

        return env, env_params, obs_space_dict, action_space_dict

    @classmethod
    def create_agents(cls, config, env, env_params):
        raise NotImplementedError

    @property
    def discrete(self):
        return isinstance(self.action_space, jaxmarl.environments.spaces.Discrete)

    @property
    def action_dim(self):
        space = self.action_space
        if self.discrete:
            return space.n
        return int(jnp.prod(jnp.asarray(space.shape)))

    @property
    def config(self):
        return asdict(self)

def _describe_space(space):
    if isinstance(space, JMSpaces.Box):
        # shape can be a scalar (e.g., 663) or a tuple
        raw_shape = space.shape
        shape = (int(raw_shape),) if np.isscalar(raw_shape) else tuple(raw_shape)

        low  = np.asarray(space.low)
        high = np.asarray(space.high)
        low_min  = float(low.min())  # summarize; bounds arrays can be large
        high_max = float(high.max())

        return (f"Box(shape={shape}, dtype={space.dtype}, "
                f"low.min={low_min:.3g}, high.max={high_max:.3g})")

    if isinstance(space, JMSpaces.Discrete):
        return f"Discrete(n={int(space.n)}, dtype={space.dtype})"

    return f"{type(space).__name__}"


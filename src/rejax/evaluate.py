from functools import partial
from typing import Any, Callable, NamedTuple, Optional, Tuple

import chex
import jax
import jax.numpy as jnp
from jaxmarl.environments.multi_agent_env import MultiAgentEnv


class EvalState(NamedTuple):
    rng: chex.PRNGKey
    env_state: Any
    last_obs: dict
    done: bool
    return_: jnp.ndarray
    length: jnp.ndarray


@partial(jax.jit, static_argnames=("act", "env"))
def evaluate_single(
    act: Callable[[dict, chex.PRNGKey], dict],   # act(obs_dict, rng) -> action_dict
    env,
    env_params,
    rng: chex.PRNGKey,
    max_steps: int,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """One fully-JIT-compiled rollout of a multi-agent episode."""

    def body(state: EvalState) -> EvalState:
        rng, rng_act, rng_step = jax.random.split(state.rng, 3)

        # Forward pass through the (shared-param) policy
        legal = env.get_legal_moves(state.env_state.env_state)  # CHANGED
        actions = act(state.last_obs, rng_act, legal)

        # Environment step
        obs, env_state, rewards, dones, info = env.step(
            rng_step, state.env_state, actions
        )

        ep_ret_inc = info.get("returned_episode_returns", jnp.array(0.0, jnp.float32))
        return EvalState(
            rng=rng,
            env_state=env_state,
            last_obs=obs,
            done=dones["__all__"],                         # cooperative termination flag
            return_=state.return_ + rewards["__all__"],    # cooperative reward
            length=state.length + 1,
        )

    rng_reset, rng_loop = jax.random.split(rng)
    obs0, env_state0 = env.reset(rng_reset)

    init_state = EvalState(
        rng=rng_loop,
        env_state=env_state0,
        last_obs=obs0,
        done=False,
        return_=jnp.array(0.0, dtype=jnp.float32),
        length=jnp.array(0, dtype=jnp.int32),
    )

    def cond(s: EvalState) -> bool:
        return (s.length < max_steps) & jnp.logical_not(s.done)

    final_state = jax.lax.while_loop(cond, body, init_state)
    return final_state.length, final_state.return_


@partial(jax.jit, static_argnames=("act", "env", "num_seeds"))
def evaluate(
    act: Callable[[chex.Array, chex.PRNGKey], chex.Array],
    rng: chex.PRNGKey,
    env: MultiAgentEnv,
    env_params: Any,
    num_seeds: int = 128,
    max_steps_in_episode: Optional[int] = None,
) -> Tuple[chex.Array, chex.Array]:
    """Evaluate a policy given by `act` on `num_seeds` environments.

    Args:
        act (Callable[[chex.Array, chex.PRNGKey], chex.Array]): A policy represented as
        a function of type (obs, rng) -> action.
        rng (chex.PRNGKey): Initial seed, will be split into `num_seeds` seeds for
        parallel evaluation.
        env (environment.Environment): The environment to evaluate on.
        env_params (Any): The parameters of the environment.
        num_seeds (int): Number of initializations of the environment.

    Returns:
        Tuple[chex.Array, chex.Array]: Tuple of episode length and cumultative reward
        for each seed.
    """
    if max_steps_in_episode is None:
        max_steps_in_episode = env_params.max_steps_in_episode

    seeds = jax.random.split(rng, num_seeds)
    vmap_collect = jax.vmap(evaluate_single, in_axes=(None, None, None, 0, None))
    return vmap_collect(act, env, env_params, seeds, max_steps_in_episode)

def debug_rewards_once(env, env_params, seed: int = 0, steps: int = 5):
    """
    Non-JIT probe: reset env and print a few reward dicts to verify keys and values.
    Uses random actions; goal is only to confirm reward dict structure (__all__ etc).
    """
    key = jax.random.PRNGKey(seed)
    key, k_reset = jax.random.split(key)
    obs, state = env.reset(k_reset)

    print("[debug] agents:", env.agents)

    for t in range(steps):
        # sample random actions per-agent (not necessarily legal; this is just a probe)
        key, k_act, k_step = jax.random.split(key, 3)
        subkeys = jax.random.split(k_act, len(env.agents))
        actions = {a: env.action_space(a).sample(subkeys[i]) for i, a in enumerate(env.agents)}

        obs, state, rewards, dones, info = env.step(k_step, state, actions)

        has_all = "__all__" in rewards
        all_val = float(rewards["__all__"]) if has_all else None
        print(f"[debug] t={t} reward_keys={list(rewards.keys())} has__all__={has_all}  __all__={all_val}")

        # stop early on team termination if available
        if "__all__" in dones and bool(dones["__all__"]):
            print("[debug] episode ended at t=", t)
            break

    print("[debug] done.")

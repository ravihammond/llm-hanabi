"""Legacy recurrent HDR rollout collection and advantage targets."""

import jax
import jax.numpy as jnp
import numpy as np
from rl.game.game_seed import (
    key_from_game_seed,
    keys_from_game_seed_range,
    runtime_key_from_game_seed_key,
)


def build_environment_step(Transition, batchify, config, env, network, unbatchify):
    """Bind the sampled-action environment scan body.

    Args:
        Transition: The original rollout record class.
        batchify: The original agent-dictionary stacking function.
        config: Mutable training and network configuration.
        env: Wrapped batched-training environment.
        network: The initialized actor-critic module.
        unbatchify: The original actor-array unpacking function.

    Returns:
        The runner-state-to-transition scan callback.
    """

    # Keep sampling and environment stepping inside the same scan boundary.
    def _env_step(runner_state, _):
        """Sample an action and record the resulting recurrent transition.

        Args:
            runner_state: Original train, environment, observations, done, carry, and key tuple.
            _: Unused scan input retained in the callback signature.

        Returns:
            The next runner state and original transition record.
        """
        # Split action and environment keys in their original order.
        train_state, env_state, last_obs, last_done, hstate, rng = runner_state
        rng, _rng = jax.random.split(rng)
        legal_actions = jax.vmap(env.get_legal_moves)(env_state.env_state)
        legal_actions = jax.lax.stop_gradient(
            batchify(legal_actions, env.agents, config.num_actors)
        )
        obs_batch = batchify(last_obs, env.agents, config.num_actors)
        ac_in = (obs_batch[np.newaxis, :], last_done[np.newaxis, :], legal_actions[np.newaxis, :])
        hstate, pi, value = network.apply(train_state.params, hstate, ac_in)
        action = pi.sample(seed=_rng)
        log_prob = pi.log_prob(action)
        env_act = unbatchify(action, env.agents, config.num_envs, env.num_agents)
        env_act = jax.tree_util.tree_map(lambda x: x.squeeze(), env_act)

        # Advance the environment with the subsequent split, after choosing the action.
        rng, _rng = jax.random.split(rng)
        rng_step = jax.random.split(_rng, config.num_envs)
        obsv, env_state, reward, done, info = jax.vmap(env.step, in_axes=0)(
            rng_step, env_state, env_act
        )
        info = jax.tree_util.tree_map(lambda x: x.reshape(config.num_actors), info)
        done_batch = batchify(done, env.agents, config.num_actors).squeeze()

        # Store the previous done flag and the new global terminal flag separately.
        transition = Transition(
            global_done=jnp.tile(done["__all__"], env.num_agents),
            done=last_done,
            action=action.squeeze(),
            value=value.squeeze(),
            reward=batchify(reward, env.agents, config.num_actors).squeeze(),
            log_prob=log_prob.squeeze(),
            obs=obs_batch,
            info=info,
            avail_actions=legal_actions,
        )
        runner_state = (train_state, env_state, obsv, done_batch, hstate, rng)

        return (runner_state, transition)

    return _env_step


def build_advantage_calculation(config):
    """Bind discount settings for the reverse advantage scan.

    Args:
        config: Mutable training and network configuration.

    Returns:
        The trajectory-to-advantages callback.
    """

    # Keep the reverse scan and its unroll factor on the existing time axis.
    def _calculate_gae(traj_batch, last_val):
        """Calculate generalized advantages and critic targets.

        Args:
            traj_batch: Time-major recurrent rollout fields.
            last_val: Bootstrapped final critic value.

        Returns:
            Advantages and advantages plus recorded values.
        """

        # Start the reverse scan with zero advantages and the bootstrapped final value.
        def _get_advantages(gae_and_next_value, transition):
            """Advance one reverse generalized-advantage step.

            Args:
                gae_and_next_value: Reverse-scan advantage and following-value carry.
                transition: One time slice of the original rollout record.

            Returns:
                The next advantage/value carry and this transition advantage.
            """
            # Use the global done flag in both discount terms.
            gae, next_value = gae_and_next_value
            done, value, reward = (transition.global_done, transition.value, transition.reward)
            delta = reward + config.gamma * next_value * (1 - done) - value
            gae = delta + config.gamma * config.gae_lambda * (1 - done) * gae

            return ((gae, value), gae)

        _, advantages = jax.lax.scan(
            _get_advantages,
            (jnp.zeros_like(last_val), last_val),
            traj_batch,
            reverse=True,
            unroll=16,
        )

        return (advantages, advantages + traj_batch.value)

    return _calculate_gae


def build_greedy_environment_step(batchify, config, env, network, unbatchify):
    """Bind the greedy-action environment scan body.

    Args:
        batchify: The original agent-dictionary stacking function.
        config: Mutable training and network configuration.
        env: Wrapped batched-training environment.
        network: The initialized actor-critic module.
        unbatchify: The original actor-array unpacking function.

    Returns:
        The original greedy runner-state callback.
    """

    # Retain the action-key split even though greedy selection uses argmax.
    def _greedy_env_step(runner_state, _):
        """Choose the greedy action and advance the test environments.

        Args:
            runner_state: Original train, environment, observations, done, carry, and key tuple.
            _: Unused scan input retained in the callback signature.

        Returns:
            The next test runner state and info, reward, and done arrays.
        """
        # Preserve the two key splits and the original legal-action mask.
        train_state, env_state, last_obs, last_done, hstate, rng = runner_state
        rng, _rng = jax.random.split(rng)
        legal_actions = jax.vmap(env.get_legal_moves)(env_state.env_state)
        legal_actions = jax.lax.stop_gradient(
            batchify(legal_actions, env.agents, config.num_test_actors)
        )
        obs_batch = batchify(last_obs, env.agents, config.num_test_actors)
        ac_in = (obs_batch[np.newaxis, :], last_done[np.newaxis, :], legal_actions[np.newaxis, :])
        hstate, pi, value = network.apply(train_state.params, hstate, ac_in)
        action = jnp.argmax(pi.probs, axis=-1)
        env_act = unbatchify(action, env.agents, config.num_test_envs, env.num_agents)
        env_act = jax.tree_util.tree_map(lambda x: x.squeeze(), env_act)

        # Advance the environment with the subsequent split, after choosing the action.
        rng, _rng = jax.random.split(rng)
        rng_step = jax.random.split(_rng, config.num_test_envs)
        obsv, env_state, step_rewards, step_dones, step_infos = jax.vmap(env.step, in_axes=0)(
            rng_step, env_state, env_act
        )
        done_batch = batchify(step_dones, env.agents, config.num_test_actors).squeeze()
        runner_state = (train_state, env_state, obsv, done_batch, hstate, rng)

        return (runner_state, (step_infos, step_rewards, step_dones))

    return _greedy_env_step


def collect_greedy_returns(_rng, batchify, config, env, network, rng, train_state, unbatchify):
    """Reset test games and collect their first-episode returns.

    Args:
        _rng: The enclosing training key read at the current call boundary.
        batchify: The original agent-dictionary stacking function.
        config: Mutable training and network configuration.
        env: Wrapped batched-training environment.
        network: The initialized actor-critic module.
        rng: JAX random key at the current phase boundary.
        train_state: Current parameters, optimizer state, and apply function.
        unbatchify: The original actor-array unpacking function.

    Returns:
        One first-episode return per test environment.
    """
    # Keep the supplied enclosing key in the test runner despite deriving a runtime key.
    _greedy_env_step = build_greedy_environment_step(batchify, config, env, network, unbatchify)
    test_seed_key = key_from_game_seed(config.seed)
    rng = runtime_key_from_game_seed_key(test_seed_key)
    test_reset_rng = keys_from_game_seed_range(config.seed, config.num_test_envs)
    test_obsv, test_env_state = jax.vmap(env.reset, in_axes=0)(test_reset_rng)
    test_init_hstate = network.initialize_carry(config.num_test_actors)
    test_runner_state = (
        train_state,
        test_env_state,
        test_obsv,
        jnp.zeros(config.num_test_actors, dtype=bool),
        test_init_hstate,
        _rng,
    )
    test_runner_state, (final_infos, final_rewards, final_dones) = jax.lax.scan(
        _greedy_env_step, test_runner_state, None, 89
    )

    def first_episode_returns(rewards, dones):
        """Sum rewards using the original terminal-index fallback.

        Args:
            rewards: Per-step rewards for one test game.
            dones: Per-step terminal flags for one test game.

        Returns:
            The return selected by the original terminal-index mask.
        """
        # Keep the zero-index fallback for both a first-step terminal and no detected terminal.
        first_done = jax.lax.select(jnp.argmax(dones) == 0.0, dones.size, jnp.argmax(dones))
        first_episode_mask = jnp.where(jnp.arange(dones.size) <= first_done, True, False)
        first_episode_rewards = jnp.where(first_episode_mask, rewards, 0.0)

        return first_episode_rewards.sum()

    first_returns = jax.vmap(first_episode_returns, in_axes=1)(
        final_rewards["__all__"], final_dones["__all__"]
    )

    return first_returns


def bootstrap_advantages(batchify, config, env, network, runner_state, traj_batch):
    """Evaluate the final state and calculate rollout advantages.

    Args:
        batchify: The original agent-dictionary stacking function.
        config: Mutable training and network configuration.
        env: Wrapped batched-training environment.
        network: The initialized actor-critic module.
        runner_state: Original train, environment, observations, done, carry, and key tuple.
        traj_batch: Time-major recurrent rollout fields.

    Returns:
        Unpacked runner fields followed by advantages and critic targets.
    """
    # Bootstrap using the original all-ones legal mask and recurrent carry.
    train_state, env_state, last_obs, last_done, hstate, rng = runner_state
    last_obs_batch = batchify(last_obs, env.agents, config.num_actors)
    legal_actions = jnp.ones((config.num_actors, env.action_space(env.agents[0]).n))
    ac_in = (last_obs_batch[np.newaxis, :], last_done[np.newaxis, :], legal_actions)
    _, _, last_val = network.apply(train_state.params, hstate, ac_in)
    last_val = last_val.squeeze()
    _calculate_gae = build_advantage_calculation(config)
    advantages, targets = _calculate_gae(traj_batch, last_val)

    return (train_state, env_state, last_obs, last_done, hstate, rng, advantages, targets)

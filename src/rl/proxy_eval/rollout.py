"""Run proxy games and aggregate self-play and cross-play scores."""
from functools import partial
import jax
import jax.numpy as jnp
from rl.game.game_seed import runtime_key_from_game_seed_key
from rl.proxy_eval.policy_config import unwrap_state
from rl.proxy_eval.policy_builders import get_agents
from rl.proxy_eval.convention_policy import RLConvPolicy


def _convention_metric_rows(infos):
    """Project legacy wrapper info into canonical aggregate metric columns.

    Args:
        infos: Information returned by the environment step.

    Returns:
        Float32 metric array with applies, played, broken, and taken columns.
    """

    # Arrange the convention metrics into their established reporting rows.

    all_info = infos["all_info"]
    return jnp.stack(
        [
            all_info["convention_applies"][0],
            all_info["convention_played"][0],
            all_info["convention_broken"][0],
            all_info["convention_action_taken"][0],
        ],
        axis=-1,
    ).astype(jnp.float32)


def play_game(rng, args, env):
    """Play one proxy-evaluation game and return score plus legacy metrics.

    Args:
        rng: JAX random key for this operation.
        args: Parsed command options and derived evaluation settings.
        env: Raw or wrapped Hanabi environment.

    Returns:
        Raw cumulative score and per-verifier convention rates.
    """

    agents = get_agents(args, env, action_dim=args.action_dim)
    hidden_states = []
    for agent in agents:
        if hasattr(agent, "initialize_hidden_state"):
            try:
                hidden_states.append(agent.initialize_hidden_state())
                continue
            except TypeError:
                # RLConvPolicy requires num_agents.
                pass
        hidden_states.append(agent.initialize_hidden_state(len(env.agents)))

    use_jit = bool(args.use_jit)
    with jax.disable_jit(not use_jit):
        game_seed_key = rng
        rng = runtime_key_from_game_seed_key(game_seed_key)
        obs, env_state = env.reset(game_seed_key)
        legal_moves = env.get_legal_moves(unwrap_state(env_state))
        _step_env = _make_step_env(env)

        body_fn = partial(_game_step, args=args, env=env, agents=agents, step_env=_step_env)

        num_verifiers = getattr(args, "num_verifiers", 0)
        init_val = _initial_loop_state(num_verifiers, rng, env_state, obs, legal_moves, hidden_states)
        loop_result = jax.lax.while_loop(_game_continues, body_fn, init_val)
        cum_rew, conv_sums, steps = loop_result[:3]

        return _game_result(args, num_verifiers, cum_rew, conv_sums, steps)


def play_games(rng_keys, args, env):
    """Evaluate seeded games and aggregate scores and convention rates.

    Args:
        rng_keys: Authoritative Game Seed keys for the evaluated games.
        args: Parsed command options and derived evaluation settings.
        env: Raw or wrapped Hanabi environment.

    Returns:
        Mean score, standard error, bomb-out rate, and optional metrics.
    """

    play_game_vec = jax.vmap(lambda r: play_game(r, args, env), in_axes=(0,))
    results = play_game_vec(rng_keys)
    returns = results[0]
    conv_fracs = results[1]

    mean = jnp.mean(returns)
    sem = jnp.std(returns) / jnp.sqrt(returns.shape[0])
    bomb_out_rate = jnp.mean((returns == 0).astype(jnp.float32))

    if getattr(args, "collect_convention_metrics", False):
        # conv_fracs: (num_rollouts, num_verifiers, 4) — applies_rate, play_rate, broken_rate, action_taken_rate
        conv_mean = jnp.mean(conv_fracs, axis=0)
        conv_sem = jnp.std(conv_fracs, axis=0) / jnp.sqrt(conv_fracs.shape[0])
        metrics = {
            "conv_mean": conv_mean,
            "conv_sem": conv_sem,
            "convention_strs": getattr(args, "convention_strs", []),
        }
        return mean, sem, bomb_out_rate, metrics
    return mean, sem, bomb_out_rate, None


def play_game_parameterized(rng, pol1_params, pol2_params, pol1_skeleton, pol2_skeleton, env, eval_mode, num_verifiers):
    """Play one vmap-friendly game with explicit policy parameters.

    Args:
        rng: JAX random key for this operation.
        pol1_params: First policy parameter tree.
        pol2_params: Second policy parameter tree.
        pol1_skeleton: First policy architecture and masking configuration.
        pol2_skeleton: Second policy architecture and masking configuration.
        env: Raw or wrapped Hanabi environment.
        eval_mode: Greedy or sampled policy execution mode.
        num_verifiers: Number of legacy convention metric rows.

    Returns:
        Raw cumulative game score.
    """
    # Keep one recurrent state per policy while swapping only parameter trees.
    agents = [pol1_skeleton, pol2_skeleton]
    agent_params = [pol1_params, pol2_params]

    hidden_states = []
    for agent in agents:
        if hasattr(agent, "initialize_hidden_state"):
            try:
                hidden_states.append(agent.initialize_hidden_state())
            except TypeError:
                hidden_states.append(agent.initialize_hidden_state(len(env.agents)))
        else:
            hidden_states.append(agent.initialize_hidden_state(len(env.agents)))

    game_seed_key = rng
    rng = runtime_key_from_game_seed_key(game_seed_key)
    obs, env_state = env.reset(game_seed_key)
    legal_moves = env.get_legal_moves(unwrap_state(env_state))

    _step_env = _make_step_env(env)

    body_fn = partial(_game_step_parameterized, env=env, agents=agents, agent_params=agent_params, eval_mode=eval_mode, num_verifiers=num_verifiers, step_env=_step_env)

    init_val = _initial_loop_state(num_verifiers, rng, env_state, obs, legal_moves, hidden_states)
    cum_rew, conv_sums, steps, *_ = jax.lax.while_loop(_game_continues, body_fn, init_val)
    return cum_rew


def evaluate_joint_policies_batched(
    rng,
    joint_params_list,
    pol1_skeleton,
    pol2_skeleton,
    env,
    eval_mode,
    num_verifiers,
    num_rollouts,
):
    """Evaluate a list of (pol1_params, pol2_params) joint policies.
    Each joint policy is evaluated over num_rollouts games.

    Args:
        rng: JAX random key for this operation.
        joint_params_list: List of parameter pairs, one per joint policy.
        pol1_skeleton: First policy architecture and masking configuration.
        pol2_skeleton: Second policy architecture and masking configuration.
        env: Raw or wrapped Hanabi environment.
        eval_mode: Greedy or sampled policy execution mode.
        num_verifiers: Number of legacy convention metric rows.
        num_rollouts: Games evaluated for each joint policy.

    Returns:
        Mean scores and bomb-out rates in joint-policy order.
    """
    n_jp = len(joint_params_list)
    rng_keys = jax.random.split(rng, n_jp * num_rollouts).reshape(n_jp, num_rollouts, 2)

    def _play_one(rng_key, p1_params, p2_params):
        """Evaluate one game with explicit joint-policy parameters.

        Args:
            rng_key: Random key for one game.
            p1_params: First policy parameter tree.
            p2_params: Second policy parameter tree.

        Returns:
            Cumulative raw game score.
        """

        # Run one key through the existing game rollout with its bound policies.

        return play_game_parameterized(
            rng_key, p1_params, p2_params,
            pol1_skeleton, pol2_skeleton, env, eval_mode, num_verifiers,
        )

    def _eval_one_jp(rngs_rollouts, p1_params, p2_params):
        """Aggregate the rollout scores for one joint policy.

        Args:
            rngs_rollouts: Random keys for one joint policy.
            p1_params: First policy parameter tree.
            p2_params: Second policy parameter tree.

        Returns:
            Mean score and bomb-out rate for one joint policy.
        """

        # Evaluate one joint-policy selection with the supplied rollout keys.

        returns = jax.vmap(lambda r: _play_one(r, p1_params, p2_params))(rngs_rollouts)
        mean_score = jnp.mean(returns)
        bor = jnp.mean((returns == 0).astype(jnp.float32))
        return mean_score, bor

    # Stack params for all joint policies so we can vmap over them
    p1_stack = jax.tree.map(lambda *xs: jnp.stack(xs), *[jp[0] for jp in joint_params_list])
    p2_stack = jax.tree.map(lambda *xs: jnp.stack(xs), *[jp[1] for jp in joint_params_list])

    @jax.jit
    def _eval_all(rngs, p1s, p2s):
        """Evaluate all joint policies with the established vmap axes.

        Args:
            rngs: Random keys grouped by joint policy and rollout.
            p1s: Stacked first-policy parameter trees.
            p2s: Stacked second-policy parameter trees.

        Returns:
            Mean scores and bomb-out rates for every joint policy.
        """

        # Apply the same evaluation over all requested joint-policy selections.

        return jax.vmap(_eval_one_jp)(rngs, p1s, p2s)

    scores, bors = _eval_all(rng_keys, p1_stack, p2_stack)
    return scores, bors


def evaluate_seeds_vs_bot(
    rng,
    seed_params_list,
    bot_agent,
    pol1_skeleton,
    env,
    eval_mode,
    num_verifiers,
    num_rollouts,
):
    """Evaluate multiple model seeds against a single bot, vmapped over seeds.

    Args:
        rng: JAX random key for this operation.
        seed_params_list: Parameter trees in model seed order.
        bot_agent: Fixed reference policy and its variables.
        pol1_skeleton: First policy architecture and masking configuration.
        env: Raw or wrapped Hanabi environment.
        eval_mode: Greedy or sampled policy execution mode.
        num_verifiers: Number of legacy convention metric rows.
        num_rollouts: Games evaluated for each joint policy.

    Returns:
        Mean scores and bomb-out rates in model seed order.
    """
    # Build joint params: each seed paired with the fixed bot
    joint_params_list = [(sp, bot_agent.vars) for sp in seed_params_list]
    return evaluate_joint_policies_batched(
        rng, joint_params_list, pol1_skeleton, bot_agent, env, eval_mode, num_verifiers, num_rollouts,
    )


def evaluate_inter_seed_xp(
    rng,
    seed_params_list,
    pol_skeleton,
    env,
    eval_mode,
    num_verifiers,
    num_rollouts,
):
    """Evaluate all off-diagonal (seed_i, seed_j) pairs, vmapped.

    Args:
        rng: JAX random key for this operation.
        seed_params_list: Parameter trees in model seed order.
        pol_skeleton: Shared policy architecture and masking configuration.
        env: Raw or wrapped Hanabi environment.
        eval_mode: Greedy or sampled policy execution mode.
        num_verifiers: Number of legacy convention metric rows.
        num_rollouts: Games evaluated for each joint policy.

    Returns:
        Scores, bomb-out rates, and off-diagonal seed pairs.
    """

    # Evaluate the configured seed pairings before summarizing their cross-play results.
    n = len(seed_params_list)
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    joint_params_list = [(seed_params_list[i], seed_params_list[j]) for i, j in pairs]
    scores, bors = evaluate_joint_policies_batched(
        rng, joint_params_list, pol_skeleton, pol_skeleton, env, eval_mode, num_verifiers, num_rollouts,
    )
    return scores, bors, pairs


def _make_step_env(env):
    """Bind the environment inside the original JIT step boundary.

    Args:
        env: Raw or wrapped Hanabi environment.

    Returns:
        JIT-compiled environment advancement closure.
    """

    # Keep environment advancement compiled independently from policy selection.
    @jax.jit
    def _step_env(rng, env_state, actions):
        """Advance Hanabi and refresh legal moves after splitting the key.

        Args:
            rng: JAX random key for this operation.
            env_state: Current raw or wrapped environment state.
            actions: Action dictionary indexed by environment agent.

        Returns:
            Next RNG, state, observations, reward, dones, legal moves, and info.
        """

        # Advance the environment using the current policy actions and the next step key.

        rng, _rng = jax.random.split(rng)
        new_obs, new_env_state, reward, dones, infos = env.step(_rng, env_state, actions)
        new_legal_moves = env.get_legal_moves(unwrap_state(new_env_state))
        return rng, new_env_state, new_obs, reward, dones, new_legal_moves, infos
    return _step_env


def _policy_actions(env, agents, obs, done, legal_moves, agent_rngs, hidden_states, env_state, args):
    """Run each policy with its own recurrent state and random key.

    Args:
        env: Raw or wrapped Hanabi environment.
        agents: Policies in player order.
        obs: Current observations indexed by environment agent.
        done: Episode completion flag.
        legal_moves: Legal-action masks indexed by environment agent.
        agent_rngs: Per-policy random keys for the current turn.
        hidden_states: Recurrent states in policy order.
        env_state: Current raw or wrapped environment state.
        args: Parsed command options and derived evaluation settings.

    Returns:
        Action vectors and updated carries in policy order.
    """

    actions_all = []
    updated_hidden_states = list(hidden_states)

    for i in range(len(env.agents)):
        agent = agents[i]
        old_carry = hidden_states[i]
        # Apply convention masking if this policy supports it.
        if hasattr(agent, "mask_legal_moves"):
            legal_moves_for_agent = agent.mask_legal_moves(env, env_state, legal_moves)
        else:
            legal_moves_for_agent = legal_moves
        if isinstance(agent, RLConvPolicy):
            action_vec, new_carry = agent.act(
                obs,
                done,
                legal_moves_for_agent,
                agent_rngs[i],
                old_carry,
                env_state=env_state,
                eval_mode=args.eval_mode,
            )
        else:
            action_vec, new_carry = agent.act(
                obs, done, legal_moves_for_agent, agent_rngs[i], old_carry, eval_mode=args.eval_mode
            )
        actions_all.append(action_vec)
        updated_hidden_states[i] = new_carry

    return actions_all, updated_hidden_states


def _game_step(val, args, env, agents, step_env):
    """Advance all policies and execute the acting player proposal.

    Args:
        val: Rollout carry containing score, metrics, RNG, and policy state.
        args: Parsed command options and derived evaluation settings.
        env: Raw or wrapped Hanabi environment.
        agents: Policies in player order.
        step_env: Compiled environment advancement closure.

    Returns:
        Updated rollout carry in the original field order.
    """

    cum_rew, conv_sums, steps, done, rng, env_state, obs, legal_moves, hidden_states = val

    rng, _rng = jax.random.split(rng)
    curr_player = jnp.argmax(unwrap_state(env_state).cur_player_idx)  # 0..B-1
    agent_rngs = jax.random.split(_rng, len(env.agents))

    actions_all, updated_hidden_states = _policy_actions(env, agents, obs, done, legal_moves, agent_rngs, hidden_states, env_state, args)

    def take_from_pol(pidx):
        """Select the controlling policy proposal for every environment agent.

        Args:
            pidx: Index of the policy controlling the acting player.

        Returns:
            Action dictionary from the selected policy proposal.
        """

        # Select the acting agent result from the corresponding policy output.

        return {agent_name: jnp.array(actions_all[pidx][k]) for k, agent_name in enumerate(env.agents)}

    # Choose which policy controls the acting player.
    # For 2P this matches the old behavior; for >2P we alternate by parity.
    pidx = (curr_player % 2).astype(jnp.int32)
    actions = jax.lax.cond(
        pidx == 1,
        lambda _: take_from_pol(1),
        lambda _: take_from_pol(0),
        operand=None,
    )

    rng, env_state, obs, reward, dones, legal_moves, infos = step_env(rng, env_state, actions)
    done = dones["__all__"]

    if getattr(args, "collect_convention_metrics", False):
        # If the convention wrapper is enabled, use the true env reward for the score.
        # (The wrapper may shape rewards via R_MIX; metrics do not require shaping.)
        cum_rew = cum_rew + infos["env_reward"][0].astype(jnp.float32)
        conv_sums = conv_sums + _convention_metric_rows(infos)
        steps = steps + 1.0
    else:
        cum_rew = cum_rew + reward["__all__"]

    return (cum_rew, conv_sums, steps, done, rng, env_state, obs, legal_moves, tuple(updated_hidden_states))


def _initial_loop_state(num_verifiers, rng, env_state, obs, legal_moves, hidden_states):
    """Create the original fixed-shape rollout carry.

    Args:
        num_verifiers: Number of legacy convention metric rows.
        rng: JAX random key for this operation.
        env_state: Current raw or wrapped environment state.
        obs: Current observations indexed by environment agent.
        legal_moves: Legal-action masks indexed by environment agent.
        hidden_states: Recurrent states in policy order.

    Returns:
        Initial score, metrics, completion, RNG, environment, and policy state.
    """

    init_val = (
        jnp.array(0.0, dtype=jnp.float32),          # cum_rew
        jnp.zeros((num_verifiers, 4), dtype=jnp.float32),  # conv_sums: per verifier (applies, played, broken, taken)
        jnp.array(0.0, dtype=jnp.float32),          # steps
        jnp.array(False),                           # done
        rng,
        env_state,
        obs,
        legal_moves,
        tuple(hidden_states),
    )
    return init_val


def _game_result(args, num_verifiers, cum_rew, conv_sums, steps):
    """Convert accumulated convention counts to reported rates.

    Args:
        args: Parsed command options and derived evaluation settings.
        num_verifiers: Number of legacy convention metric rows.
        cum_rew: Cumulative raw environment reward.
        conv_sums: Accumulated applies, played, broken, and taken metric columns.
        steps: Number of accumulated convention steps.

    Returns:
        Raw score and reported convention rates.
    """

    if getattr(args, "collect_convention_metrics", False) and num_verifiers > 0:
        # Match `utils.py` convention metric semantics per verifier:
        # - applies_rate: fraction of steps where convention applies
        # - action_taken_rate: fraction of steps where a convention action was taken
        # - play_rate / broken_rate: conditional on a convention action being taken
        denom_steps = jnp.maximum(steps, 1.0)
        denom_taken = jnp.maximum(conv_sums[:, 3], 1e-10)
        applies_rate = conv_sums[:, 0] / denom_steps
        action_taken_rate = conv_sums[:, 3] / denom_steps
        play_rate = conv_sums[:, 1] / denom_taken
        broken_rate = conv_sums[:, 2] / denom_taken
        conv_rates = jnp.stack(
            [applies_rate, play_rate, broken_rate, action_taken_rate], axis=-1
        )
        result = (cum_rew, conv_rates)
    else:
        result = (cum_rew, jnp.zeros((4,), dtype=jnp.float32))
    return result


def _policy_actions_parameterized(env, agents, obs, done, legal_moves, agent_rngs, hidden_states, env_state, agent_params, eval_mode):
    """Run each explicit parameter tree with its policy skeleton.

    Args:
        env: Raw or wrapped Hanabi environment.
        agents: Policies in player order.
        obs: Current observations indexed by environment agent.
        done: Episode completion flag.
        legal_moves: Legal-action masks indexed by environment agent.
        agent_rngs: Per-policy random keys for the current turn.
        hidden_states: Recurrent states in policy order.
        env_state: Current raw or wrapped environment state.
        agent_params: Explicit parameters in policy order.
        eval_mode: Greedy or sampled policy execution mode.

    Returns:
        Action vectors and updated carries in policy order.
    """

    actions_all = []
    updated_hidden_states = list(hidden_states)

    # Advance all carries even though only the acting player selects the proposal.
    for i in range(len(env.agents)):
        agent = agents[i]
        params = agent_params[i]
        old_carry = hidden_states[i]

        if hasattr(agent, "mask_legal_moves"):
            legal_moves_for_agent = agent.mask_legal_moves(env, env_state, legal_moves)
        else:
            legal_moves_for_agent = legal_moves

        if isinstance(agent, RLConvPolicy):
            action_vec, new_carry = agent.act_with_params(
                params, obs, done, legal_moves_for_agent,
                agent_rngs[i], old_carry, env_state=env_state, eval_mode=eval_mode,
            )
        else:
            action_vec, new_carry = agent.act_with_params(
                params, obs, done, legal_moves_for_agent,
                agent_rngs[i], old_carry, eval_mode=eval_mode,
            )
        actions_all.append(action_vec)
        updated_hidden_states[i] = new_carry

    return actions_all, updated_hidden_states


def _game_step_parameterized(val, env, agents, agent_params, eval_mode, num_verifiers, step_env):
    """Advance explicit policy parameters through one game turn.

    Args:
        val: Rollout carry containing score, metrics, RNG, and policy state.
        env: Raw or wrapped Hanabi environment.
        agents: Policies in player order.
        agent_params: Explicit parameters in policy order.
        eval_mode: Greedy or sampled policy execution mode.
        num_verifiers: Number of legacy convention metric rows.
        step_env: Compiled environment advancement closure.

    Returns:
        Updated rollout carry in the original field order.
    """

    cum_rew, conv_sums, steps, done, rng, env_state, obs, legal_moves, hidden_states = val

    rng, _rng = jax.random.split(rng)
    curr_player = jnp.argmax(unwrap_state(env_state).cur_player_idx)
    agent_rngs = jax.random.split(_rng, len(env.agents))

    actions_all, updated_hidden_states = _policy_actions_parameterized(env, agents, obs, done, legal_moves, agent_rngs, hidden_states, env_state, agent_params, eval_mode)

    def take_from_pol(pidx):
        """Select the controlling policy proposal for every environment agent.

        Args:
            pidx: Index of the policy controlling the acting player.

        Returns:
            Action dictionary from the selected policy proposal.
        """

        # Select the acting agent result from the corresponding policy output.

        return {agent_name: jnp.array(actions_all[pidx][k]) for k, agent_name in enumerate(env.agents)}

    pidx = (curr_player % 2).astype(jnp.int32)
    actions = jax.lax.cond(
        pidx == 1,
        lambda _: take_from_pol(1),
        lambda _: take_from_pol(0),
        operand=None,
    )

    rng, env_state, obs, reward, dones, legal_moves, infos = step_env(rng, env_state, actions)
    done = dones["__all__"]

    # Report authority reward separately from any legacy convention shaping.
    if num_verifiers > 0:
        cum_rew = cum_rew + infos["env_reward"][0].astype(jnp.float32)
        conv_sums = conv_sums + _convention_metric_rows(infos)
        steps = steps + 1.0
    else:
        cum_rew = cum_rew + reward["__all__"]

    return (cum_rew, conv_sums, steps, done, rng, env_state, obs, legal_moves, tuple(updated_hidden_states))


def _game_continues(val):
    """Check whether the rollout carry represents an unfinished game.

    Args:
        val: Rollout carry containing score, metrics, RNG, and policy state.

    Returns:
        Whether the game is unfinished.
    """

    # Continue only while the environment is unfinished and the turn limit is not reached.

    done = val[3]
    return jnp.logical_not(done)

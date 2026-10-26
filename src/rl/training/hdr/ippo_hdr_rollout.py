"""Legacy HDR rollout collection and advantage targets."""

import jax
import jax.numpy as jnp
import distrax
from rl.envs.rollout import batchify, unbatchify
from rl.constraints.adaptive import controller_rollout_lambda
from functools import partial


def select_policy_action(
    config, done_B, env, env_state_E_, hidden_state_LBW_, obs_EO_, rng, train_state, verifier
):
    """Prepare actor inputs and its action-sampling distribution.

    Args:
        config: Mutable training and network configuration.
        done_B: Current per-actor episode-reset flags.
        env: Wrapped batched-training environment.
        env_state_E_: Current batched wrapper and authority state.
        hidden_state_LBW_: Current recurrent carry for all rollout actor lanes.
        obs_EO_: Current per-environment observations keyed by agent.
        rng: JAX random key at the current phase boundary.
        train_state: Current actor parameters, optimizer state, and apply function.
        verifier: Convention verifier used for action masks.

    Returns:
        Legal masks, observations, hands, next carry, distribution, value, and split keys.
    """
    # Apply convention injection before evaluating the recurrent actor and splitting its key.
    avail_actions_EA_ = jax.vmap(env.get_legal_moves)(env_state_E_.env_state.env_state)
    get_available_actions_fn = partial(
        verifier.get_available_actions, env.agents, masks=config["CONV_PI_INJECTION"]
    )
    avail_actions_EA_ = jax.vmap(get_available_actions_fn, (0, 0))(
        env_state_E_.env_state.env_state, avail_actions_EA_
    )
    avail_actions_BA = jax.lax.stop_gradient(
        batchify(avail_actions_EA_, env.agents, config["NUM_ACTORS"])
    )
    obs_BO = batchify(obs_EO_, env.agents, config["NUM_ACTORS"])
    hand_EPHCR = env_state_E_.env_state.env_state.player_hands
    hand_BHX = hand_EPHCR.swapaxes(0, 1).reshape((config["NUM_ACTORS"], hand_EPHCR.shape[2], -1))
    hand_BY = hand_BHX.reshape((config["NUM_ACTORS"], -1))
    ac_in_1B_ = (obs_BO[None], hand_BY[None], done_B[None], avail_actions_BA[None])
    next_hidden_state_LBW_, action_logits_1BA, value_1B = train_state.apply_fn(
        train_state.params, hidden_state_LBW_, ac_in_1B_
    )
    action_logits_BA = action_logits_1BA.squeeze()
    value_B = value_1B.squeeze()
    pi_BA_ = distrax.Categorical(action_logits_BA)
    rng, _rng = jax.random.split(rng)

    return (avail_actions_BA, obs_BO, hand_BY, next_hidden_state_LBW_, pi_BA_, value_B, rng, _rng)


def step_environment(config, controller_state, env, env_act_E_, env_state_E_, rng, verifier):
    """Advance batched games and collect convention-loss action masks.

    Args:
        config: Mutable training and network configuration.
        controller_state: Current adaptive-constraint controller state.
        env: Wrapped batched-training environment.
        env_act_E_: Authority actions keyed by agent and batched by environment.
        env_state_E_: Current batched wrapper and authority state.
        rng: JAX random key at the current phase boundary.
        verifier: Convention verifier used for action masks.

    Returns:
        Next key, observations, environment state, rewards, done flags, info, and convention
        masks.
    """
    # Advance the authority with the current multiplier, then query masks on the original state.
    rng, _rng = jax.random.split(rng)
    rng_E_ = jax.random.split(_rng, config["NUM_ENVS"])
    next_obs_EO_, next_env_state_E_, reward_E_, next_done_E_, info_EP_ = jax.vmap(
        env.step, in_axes=(0, 0, 0, None)
    )(rng_E_, env_state_E_, env_act_E_, controller_rollout_lambda(controller_state, config))
    reward_B = batchify(reward_E_, env.agents, config["NUM_ACTORS"]).squeeze()
    next_done_B = batchify(next_done_E_, env.agents, config["NUM_ACTORS"]).squeeze()
    info_all_EPJ = info_EP_["all_info"]
    info_B_ = {
        **jax.tree.map(
            lambda x: x.swapaxes(0, 1).reshape((config["NUM_ACTORS"],) + x.shape[2:]),
            {k: v for k, v in info_EP_.items() if k != "all_info"},
        ),
        "all_info": jax.tree.map(
            lambda x: x.swapaxes(0, 1).reshape((config["NUM_ACTORS"], x.shape[-1])), info_all_EPJ
        ),
    }
    avail_actions_EA_ = jax.vmap(env.get_legal_moves)(env_state_E_.env_state.env_state)
    get_available_actions_fn = partial(
        verifier.get_available_actions, env.agents, masks=config["CONV_ACTION_LOSS_MASKS"]
    )
    conv_actions_EA_ = jax.vmap(get_available_actions_fn, (0, 0))(
        env_state_E_.env_state.env_state, avail_actions_EA_
    )
    conv_actions_B = batchify(conv_actions_EA_, env.agents, config["NUM_ACTORS"]).squeeze()

    return (rng, next_obs_EO_, next_env_state_E_, reward_B, next_done_B, info_B_, conv_actions_B)


def build_environment_step(Transition, config, env, verifier):
    """Bind rollout dependencies for the environment scan body.

    Args:
        Transition: The unchanged rollout NamedTuple class.
        config: Mutable training and network configuration.
        env: Wrapped batched-training environment.
        verifier: Convention verifier used for action masks.

    Returns:
        The original runner-state-to-transition scan body.
    """
    # Keep action selection and authority advancement inside the same scan callback.
    def _env_step(runner_state, predetermined_action_B):
        """Choose an action and record the resulting rollout transition.

        Args:
            runner_state: Original actor, environment, observation, carry, controller, and key tuple.
            predetermined_action_B: Per-actor action override, or minus one to sample.

        Returns:
            The next runner-state tuple and the original transition record.
        """
        # Unpack the current runner state before sampling and applying its action.
        (
            train_state,
            env_state_E_,
            prev_action_B,
            obs_EO_,
            done_B,
            hidden_state_LBW_,
            controller_state,
            rng,
        ) = runner_state
        avail_actions_BA, obs_BO, hand_BY, next_hidden_state_LBW_, pi_BA_, value_B, rng, _rng = (
            select_policy_action(
                config,
                done_B,
                env,
                env_state_E_,
                hidden_state_LBW_,
                obs_EO_,
                rng,
                train_state,
                verifier,
            )
        )

        # Sample with the already-split key, then apply any predetermined override.
        sampled_action_B = pi_BA_.sample(seed=_rng)
        action_B = sampled_action_B * (predetermined_action_B == -1) + predetermined_action_B * (
            predetermined_action_B != -1
        )
        log_prob_B = pi_BA_.log_prob(action_B)
        env_act_E1_ = unbatchify(action_B, env.agents, config["NUM_ENVS"], env.num_agents)
        env_act_E_ = jax.tree.map(lambda x: x.squeeze(-1), env_act_E1_)

        # Advance the games and retain the old-state convention masks.
        rng, next_obs_EO_, next_env_state_E_, reward_B, next_done_B, info_B_, conv_actions_B = (
            step_environment(config, controller_state, env, env_act_E_, env_state_E_, rng, verifier)
        )

        # Record the old inputs beside the resulting reward and next runner state.
        transition_B_ = Transition(
            done_B, action_B, prev_action_B, value_B, reward_B, log_prob_B,
            obs_BO, hand_BY, info_B_, avail_actions_BA,
            env_state_E_, hidden_state_LBW_, conv_actions_B,
        )
        runner_state = (
            train_state, next_env_state_E_, action_B, next_obs_EO_, next_done_B,
            next_hidden_state_LBW_, controller_state, rng,
        )

        return (runner_state, transition_B_)

    return _env_step


def build_target_calculation(config, env, train_state):
    """Bind the actor and environment for rollout value targets.

    Args:
        config: Mutable training and network configuration.
        env: Wrapped batched-training environment.
        train_state: Current actor parameters, optimizer state, and apply function.

    Returns:
        A callable producing bootstrapped time-major value targets.
    """
    # Evaluate final observations before the existing reverse advantage scan.
    def _compute_targets(
        last_env_state_E_, last_obs_EO_, last_done_B, last_hidden_state_LBW_, traj_batch_TB_
    ):
        """Bootstrap the final value and scan generalized advantages.

        Args:
            last_env_state_E_: Batched environment state after the collected rollout.
            last_obs_EO_: Observations after the last collected transition.
            last_done_B: Episode-reset flags after the last collected transition.
            last_hidden_state_LBW_: Recurrent carry after the collected rollout.
            traj_batch_TB_: Time-major rollout fields for all actors.

        Returns:
            Time-major value targets for every rollout actor.
        """
        # Build the final actor inputs with the same legal masks and recurrent carry.
        last_obs_BO = batchify(last_obs_EO_, env.agents, config["NUM_ACTORS"])
        last_hand_EPHCR = last_env_state_E_.env_state.env_state.player_hands
        last_hand_BY = last_hand_EPHCR.swapaxes(0, 1).reshape((config["NUM_ACTORS"], -1))
        avail_actions_EA_ = jax.vmap(env.get_legal_moves)(last_env_state_E_.env_state.env_state)
        avail_actions_BA = jax.lax.stop_gradient(
            batchify(avail_actions_EA_, env.agents, config["NUM_ACTORS"])
        )
        ac_in_1B_ = (
            last_obs_BO[None],
            last_hand_BY[None],
            last_done_B[None],
            avail_actions_BA[None],
        )
        _, _, last_value_1B = train_state.apply_fn(
            train_state.params, last_hidden_state_LBW_, ac_in_1B_
        )
        last_value_B = last_value_1B.squeeze()

        def _get_gae(gae_and_next_value_B_, transition_B_):
            """Advance one reverse generalized-advantage scan step.

            Args:
                gae_and_next_value_B_: Running advantage, following value, and following done flags.
                transition_B_: One time slice of the original rollout transition record.

            Returns:
                The next advantage/value/done carry and this step advantage.
            """
            # Use the following step done flag in both discount terms before shifting the carry.
            gae_B, next_value_B, next_done_B = gae_and_next_value_B_
            done_B, value_B, reward_B = (
                transition_B_.done,
                transition_B_.value,
                transition_B_.reward,
            )
            delta_B = reward_B + config["GAMMA"] * next_value_B * (1 - next_done_B) - value_B
            gae_B = delta_B + config["GAMMA"] * config["GAE_LAMBDA"] * (1 - next_done_B) * gae_B

            return ((gae_B, value_B, done_B), gae_B)


        # Run the existing reverse scan from the final bootstrap value and done flags.
        init_B_ = (jnp.zeros_like(last_value_B), last_value_B, last_done_B)
        _, gae_TB = jax.lax.scan(_get_gae, init_B_, traj_batch_TB_, reverse=True, unroll=16)

        return gae_TB + traj_batch_TB_.value

    return _compute_targets

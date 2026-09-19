"""Run the existing compiled cross-play game loop without changing its carry."""

from functools import partial
from typing import Any, NamedTuple
import jax
import jax.numpy as jnp
from rl.game.game_seed import runtime_key_from_game_seed_key


class CrossPlayContext(NamedTuple):
    """Static environment, policy, and convention dependencies captured by JIT."""

    env: Any
    agent: Any
    verifier: Any
    config: Any
    h_group_route: bool
    conv_idx: int
    play_action_range: Any


def _record_card_knowledge(env, env_state, actions, agent_id, i):
    """Measure the existing color and rank knowledge for a played card.

    Args:
        env: Existing evaluation environment with its action and hand dimensions.
        env_state: Wrapped authority state before the current action.
        actions: Actions already selected in environment agent order.
        agent_id: Environment agent name whose selected action is inspected.
        i: Original agent/hand index used by the card-knowledge calculation.

    Returns:
        Boolean colour-known and rank-known flags for the played card.
    """

    # Intersect literal card knowledge with remaining copies before checking each identity component.
    card_position = actions[agent_id] - env.hand_size
    color, rank = jnp.nonzero(
        env_state.env_state.player_hands[i][card_position], size=1
    )
    color, rank = color[0], rank[0]

    cards_with_same_color_CR = (jnp.arange(env.num_colors)[:, None] == color).astype(
        jnp.int32
    )
    cards_with_same_rank_CR = (jnp.arange(env.num_ranks)[None, :] == rank).astype(
        jnp.int32
    )

    card_knowledge_CR = env_state.env_state.card_knowledge[i][card_position].reshape(
        (env.num_colors, env.num_ranks)
    )
    hand_plus_deck_CR = env_state.env_state.player_hands[i].sum(
        axis=0
    ) + env_state.env_state.deck.sum(axis=0)
    possible_cards_CR = card_knowledge_CR * (0 < hand_plus_deck_CR)
    color_known = 1.0 * jnp.sum(
        possible_cards_CR * cards_with_same_color_CR
    ) == jnp.sum(possible_cards_CR)
    rank_known = 1.0 * jnp.sum(possible_cards_CR * cards_with_same_rank_CR) == jnp.sum(
        possible_cards_CR
    )

    return color_known, rank_known


def _no_card_knowledge():
    """Return the original knowledge flags for a non-play action.

    Returns:
        Two false knowledge flags.
    """

    # Keep both flags false when no played card needs to be inspected.
    return False, False


def _update_play_counts(counts, is_play, color_known, rank_known):
    """Accumulate the original five play and knowledge counters.

    Args:
        counts: Play, unknown, color-only, rank-only, and fully-known counters.
        is_play: Original numeric flag indicating a play action.
        color_known: Whether the played card’s color is known.
        rank_known: Whether the played card’s rank is known.

    Returns:
        Updated play count and the four knowledge-category counts.
    """

    # Add the play flag before accumulating each knowledge category in its existing order.
    num_plays, num_neither_known, num_color_known, num_rank_known, num_both_known = (
        counts
    )
    num_plays += is_play
    num_neither_known += is_play * (1 - color_known) * (1 - rank_known)
    num_color_known += is_play * color_known * (1 - rank_known)
    num_rank_known += is_play * (1 - color_known) * rank_known
    num_both_known += is_play * color_known * rank_known

    return num_plays, num_neither_known, num_color_known, num_rank_known, num_both_known


def _available_actions(context, env_state, ep_step, done):
    """Read the existing legal masks and optional convention restrictions.

    Args:
        context: Static policy, environment, convention, and configuration dependencies.
        env_state: Wrapped authority state before the current action.
        ep_step: Current episode step counter.
        done: Whether the current rollout has ended.

    Returns:
        Available-action masks indexed by agent.
    """

    # Keep raw HSM-route legality while applying legacy restrictions only on the legacy route.
    env, agent, verifier, config, h_group_route, conv_idx, play_action_range = context
    environment_legal_A_ = env.get_legal_moves(env_state.env_state)
    if h_group_route:
        avail_actions_A_ = environment_legal_A_
    else:
        avail_actions_A_ = verifier.get_available_actions(
            env.agents,
            env_state.env_state,
            environment_legal_A_,
            config["CONV_PI_INJECTION"],
        )

    # Debug: very small, throttled prints (only first few steps of an episode).
    if config.get("DEBUG_EVAL", False):
        jax.debug.print(
            "[eval][debug] ep_step={} done={} cur_player={} avail_sum_acting={} conv_idx={}",
            ep_step,
            done,
            jnp.nonzero(env_state.env_state.cur_player_idx, size=1)[0][0],
            avail_actions_A_[env.agents[0]].sum(),
            conv_idx,
        )

    return avail_actions_A_


def _policy_actions(context, agents_params, val, avail_actions_A_):
    """Select actions and advance recurrent state in original agent order.

    Args:
        context: Static policy, environment, convention, and configuration dependencies.
        agents_params: Policy parameters in environment agent order.
        val: Original 23-field rollout carry, preserving its field order and types.
        avail_actions_A_: Existing legal or convention-filtered action masks.

    Returns:
        Next random key, action mapping and array, recurrent carries, and play counters.
    """

    # Split each actor key before recording its action and updating the play counters.
    env, agent, verifier, config, h_group_route, conv_idx, play_action_range = context
    rng, done, env_state, obs_O_, hidden_states_L1W_ = val[6:11]
    counts = val[11:16]
    actions = {}
    actions_array = jnp.zeros((env.num_agents,), dtype=jnp.int32)

    for i, agent_id in enumerate(env.agents):
        rng, _rng = jax.random.split(rng)
        hidden_states_L1W_[i], actions[agent_id] = agent.act(
            agents_params[i],
            obs_O_[agent_id][None],
            jnp.array([done]),
            avail_actions_A_[agent_id][None],
            hidden_states_L1W_[i],
            _rng,
        )
        actions[agent_id] = actions[agent_id][0]
        actions_array = actions_array.at[i].set(actions[agent_id])
        is_play = 1.0 * jnp.logical_and(
            play_action_range[0] <= actions[agent_id],
            play_action_range[-1] >= actions[agent_id],
        )

        record_card_knowledge = partial(
            _record_card_knowledge, env, env_state, actions, agent_id, i
        )
        do_nothing = _no_card_knowledge
        color_known, rank_known = jax.lax.cond(
            is_play, record_card_knowledge, do_nothing
        )

        counts = _update_play_counts(counts, is_play, color_known, rank_known)
    return rng, actions, actions_array, hidden_states_L1W_, counts


def _convention_totals(context, totals, reward, info):
    """Accumulate the existing reward and convention counters.

    Args:
        context: Static policy, environment, convention, and configuration dependencies.
        totals: Step, reward, and four convention counters from the carry prefix.
        reward: Environment reward dictionary from the completed action.
        info: Convention diagnostics from the completed environment step.

    Returns:
        Updated step count, reward, and convention counters.
    """

    # Add environment reward before convention diagnostics and the completed-step count.
    env, agent, verifier, config, h_group_route, conv_idx, play_action_range = context
    (
        ep_step,
        cum_reward,
        cum_convention_applies,
        cum_convention_played,
        cum_convention_broken,
        cum_convention_action_taken,
    ) = totals
    cum_reward += reward["__all__"]
    if not h_group_route:
        if conv_idx > -1:
            info = jax.tree_util.tree_map(lambda x: x[:, conv_idx], info["all_info"])
        cum_convention_applies += info["convention_applies"].mean()
        cum_convention_played += info["convention_played"].mean()
        cum_convention_broken += info["convention_broken"].mean()
        cum_convention_action_taken += info["convention_action_taken"].mean()
    ep_step += 1
    return (
        ep_step,
        cum_reward,
        cum_convention_applies,
        cum_convention_played,
        cum_convention_broken,
        cum_convention_action_taken,
    )


def _rollout_step(context, agents_params, val):
    """Advance one evaluation step with the original carry layout.

    Args:
        context: Static policy, environment, convention, and configuration dependencies.
        agents_params: Policy parameters in environment agent order.
        val: Original 23-field rollout carry, preserving its field order and types.

    Returns:
        The complete updated evaluation carry in its existing field order.
    """

    # Choose actions, update the action-pair matrix, then step authority and rebuild the same carry.
    env = context.env
    env_state = val[8]
    avail_actions_A_ = _available_actions(context, env_state, val[0], val[7])
    rng, actions, actions_array, hidden_states_L1W_, counts = _policy_actions(
        context, agents_params, val, avail_actions_A_
    )
    prev_action, action_matrix = val[-2:]
    cur_player_idx = jnp.nonzero(env_state.env_state.cur_player_idx, size=1)[0][0]
    cur_action = actions_array.at[cur_player_idx].get()

    action_matrix = jax.lax.cond(
        prev_action > -1,
        lambda am: am.at[prev_action, cur_action].add(1),
        lambda am: am,
        action_matrix,
    )

    rng, _rng = jax.random.split(rng)
    obs_O_, env_state, reward, dones, info = env.step(_rng, env_state, actions)

    totals = _convention_totals(context, val[:6], reward, info)
    return (
        *totals,
        rng,
        dones["__all__"],
        env_state,
        obs_O_,
        hidden_states_L1W_,
        *counts,
        *val[16:21],
        cur_action,
        action_matrix,
    )


def _rollout_active(val):
    """Check the original rollout completion flag.

    Args:
        val: Original 23-field rollout carry, preserving its field order and types.

    Returns:
        Whether the rollout is still active.
    """

    # Read the eighth carry field before applying the existing logical termination check.
    done = val[7]
    return jnp.logical_not(done)


def _initial_carry(env, rng, env_state, obs_O_, hidden_states_L1W_):
    """Construct the original 23-field evaluation carry.

    Args:
        env: Existing evaluation environment with its action and hand dimensions.
        rng: Game Seed or runtime key at this boundary of the original rollout.
        env_state: Wrapped authority state before the current action.
        obs_O_: Current observations indexed by environment agent name.
        hidden_states_L1W_: Mutable recurrent carries in environment agent order.

    Returns:
        Initial evaluation carry containing the existing 23 fields.
    """

    # Allocate the original action-pair matrix and retain every counter’s initial value.
    action_matrix = jnp.zeros(
        (env.action_space(env.agents[0]).n, env.action_space(env.agents[0]).n),
        dtype=jnp.int32,
    )
    # Preserve the original 23 fields, including the unused legacy slot counters.
    return (
        1e-10,  # ep_step
        0.0,  # cum_reward
        0,  # cum_convention_applies
        0,  # cum_convention_played
        0,  # cum_convention_broken
        1e-10,  # cum_convention_action_taken
        rng,
        False,  # done
        env_state,
        obs_O_,
        hidden_states_L1W_,
        1e-10,  # num_plays
        0,  # num_neither_known
        0,  # num_color_known
        0,  # num_rank_known
        0,  # num_both_known
        1e-10,  # cum_conv_slot_action_taken
        0,  # cum_conv_slot_neither_known
        0,  # cum_conv_slot_color_known
        0,  # cum_conv_slot_rank_known
        0,  # cum_conv_slot_both_known
        -1,  # prev_action
        action_matrix,
    )


def _knowledge_metrics(val):
    """Compute the original play and convention-slot knowledge fractions.

    Args:
        val: Original 23-field rollout carry, preserving its field order and types.

    Returns:
        Knowledge fractions for played cards and convention-selected slots.
    """

    # Read the two counter groups before dividing and restoring their public metric order.
    num_plays, num_neither_known, num_color_known, num_rank_known, num_both_known = val[
        11:16
    ]
    (
        cum_conv_slot_action_taken,
        cum_conv_slot_neither_known,
        cum_conv_slot_color_known,
        cum_conv_slot_rank_known,
        cum_conv_slot_both_known,
    ) = val[16:21]
    percent_neither_known = num_neither_known / num_plays
    percent_color_known = num_color_known / num_plays
    percent_rank_known = num_rank_known / num_plays
    percent_both_known = num_both_known / num_plays

    percent_conv_slot_rank_known = cum_conv_slot_rank_known / (
        cum_conv_slot_action_taken
    )
    percent_conv_slot_color_known = cum_conv_slot_color_known / (
        cum_conv_slot_action_taken
    )
    percent_conv_slot_both_known = cum_conv_slot_both_known / (
        cum_conv_slot_action_taken
    )
    percent_conv_slot_neither_known = cum_conv_slot_neither_known / (
        cum_conv_slot_action_taken
    )

    return (
        percent_neither_known,
        percent_color_known,
        percent_rank_known,
        percent_both_known,
        percent_conv_slot_neither_known,
        percent_conv_slot_color_known,
        percent_conv_slot_rank_known,
        percent_conv_slot_both_known,
    )


def _game_metrics(val):
    """Return the completed game score and its original metric tuple.

    Args:
        val: Original 23-field rollout carry, preserving its field order and types.

    Returns:
        The completed game score and its original metric tuple.
    """

    # Compute knowledge fractions before normalizing convention counters with their original denominators.
    (
        ep_step,
        cum_reward,
        cum_convention_applies,
        cum_convention_played,
        cum_convention_broken,
        cum_convention_action_taken,
    ) = val[:6]
    knowledge = _knowledge_metrics(val)
    action_matrix = val[-1]
    percent_convention_applies = cum_convention_applies / (ep_step)
    percent_convention_played = cum_convention_played / (cum_convention_action_taken)
    percent_convention_broken = cum_convention_broken / (cum_convention_action_taken)

    return (
        cum_reward,
        (
            *knowledge,
            action_matrix,
            percent_convention_applies,
            percent_convention_played,
            percent_convention_broken,
            cum_convention_action_taken,
        ),
    )


def _play_game(context, rng, agents_params):
    """Run one seeded game through the original bounded-by-done loop.

    Args:
        context: Static policy, environment, convention, and configuration dependencies.
        rng: Game Seed or runtime key at this boundary of the original rollout.
        agents_params: Policy parameters in environment agent order.

    Returns:
        Completed game reward and its evaluation metrics.
    """

    # Reset authority and recurrent state before running the same while-loop carry to completion.
    env, agent, verifier, config, h_group_route, conv_idx, play_action_range = context
    game_seed_key = rng
    rng = runtime_key_from_game_seed_key(game_seed_key)
    obs_O_, env_state = env.reset(game_seed_key)
    hidden_states_L1W_ = [
        agent.initialize_hidden_state(
            config["RNN"], config["NUM_RNN_LAYERS"], 1, config["LAYER_WIDTH"]
        )
        for _ in agents_params
    ]
    init_val = _initial_carry(env, rng, env_state, obs_O_, hidden_states_L1W_)
    body_fn = partial(_rollout_step, context, agents_params)
    loop_result = jax.lax.while_loop(_rollout_active, body_fn, init_val)
    return _game_metrics(loop_result)


def make_joint_policy_evaluator(context):
    """Build the existing nested vmap and JIT evaluation boundary.

    Args:
        context: Static policy, environment, convention, and configuration dependencies.

    Returns:
        Compiled callable mapping game keys and parameter batches to rollout metrics.
    """

    # Bind static rollout dependencies before vectorizing games and then joint policies.
    play_game = partial(_play_game, context)

    def evaluate_joint_policy(rngs, agents_params):
        """Evaluate all game keys for one joint policy.

        Args:
            rngs: Game keys indexed by joint policy and rollout.
            agents_params: Policy parameters in environment agent order.

        Returns:
            Rollout metric tuple with one leading lane for each supplied game key.
        """

        # Map only game keys while sharing the selected policy parameters.
        return jax.vmap(play_game, (0, None))(rngs, agents_params)

    @jax.jit
    def evaluate_joint_policies_batch(rngs, joint_policies):
        """Evaluate a batch of joint policies through the existing JIT.

        Args:
            rngs: Game keys indexed by joint policy and rollout.
            joint_policies: Batched parameter pytrees indexed by joint policy and player.

        Returns:
            Rollout metrics batched by joint policy and then by game.
        """

        # Map game-key batches and policy parameters together with the original axes.
        return jax.vmap(evaluate_joint_policy, (0, 0))(rngs, joint_policies)

    return evaluate_joint_policies_batch

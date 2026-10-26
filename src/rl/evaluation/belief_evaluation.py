"""Retain the legacy belief-evaluation calculation for structural migration."""

from functools import partial
import os
import optax
from flax.training.train_state import TrainState
from rl.models.checkpoint_storage import load_model_parameters
from typing import Any, NamedTuple
from flax import struct
import jax
import jax.numpy as jnp
import jaxmarl
from jaxmarl.wrappers.baselines import LogWrapper
from rl.models.agent import Agent
from rl.conventions.base import BaseConventionRewardWrapper
from rl.conventions.utils import get_verifier
from rl.models.networks import LSTMEncoder, BeliefModel, sample_hand_from_belief_learned
from rl.game.game_seed import (
    keys_from_game_seed_range,
    runtime_key_from_game_seed_key,
)
from rl.envs.rollout import batchify, unbatchify


@struct.dataclass
class BMEvalTransition:
    env_state: jaxmarl.environments.hanabi.hanabi_game.State
    actions: jnp.ndarray
    encoded_state: jnp.ndarray
    hidden_state: jnp.ndarray
    bm_hidden_state: jnp.ndarray
    info: jnp.ndarray


class _BeliefEvalContext(NamedTuple):
    """Static dependencies retained by the existing belief-evaluation scans."""

    env: Any
    agent: Any
    verifier: Any
    bm_train_state: Any
    conv_idx: int
    config: Any


def _belief_policy_inputs(context, carry):
    """Prepare the existing masks, observations, and recurrent layout.

    Args:
        context: Existing environment, policy, verifier, belief state, and configuration.
        carry: Original RNG, done, authority, observation, actor-carry, and belief-carry tuple.

    Returns:
        Available-action masks, observations, and recurrent states in policy layout.
    """

    # Apply the legacy action filter before flattening actors and reshaping their carries.
    env, agent, verifier, bm_train_state, conv_idx, config = context
    rng, done_B, env_state_E_, obs_EO_, hidden_state_LBW_, bm_hidden_state_LBW_ = carry
    avail_actions_EA_ = jax.vmap(env.get_legal_moves)(env_state_E_.env_state.env_state)
    # `get_available_actions(agents, state, avail_actions, mask_type, ...)` expects `agents`
    # as the *first positional* arg. Since `vmap` will pass `(state, avail_actions)`
    # positionally, we must bind `agents` positionally too (not as a keyword), otherwise
    # `state` gets routed into the `agents` slot and Python raises:
    # "got multiple values for argument 'agents'".
    get_available_actions_fn = partial(
        verifier.get_available_actions,
        env.agents,
        masks=config["CONV_PI_INJECTION"],
    )
    avail_actions_EA_ = jax.vmap(get_available_actions_fn, (0, 0))(
        env_state_E_.env_state.env_state, avail_actions_EA_
    )

    avail_actions_BA = jax.lax.stop_gradient(
        batchify(avail_actions_EA_, env.agents, config["NUM_ACTORS"])
    )
    # Batchify observations from E×P dict to B×O array.
    obs_BO = batchify(obs_EO_, env.agents, config["NUM_ACTORS"])

    # Reshape hidden states from (L, B, W) to (B, L, 1, W) for actor-critic input
    # transpose(1, 0, 2) converts (L, B, W) -> (B, L, W), then add dimension to get (B, L, 1, W)
    hidden_state_BL1W_ = jax.tree.map(
        lambda x: x.transpose(1, 0, 2)[:, :, None, :], hidden_state_LBW_
    )
    return avail_actions_BA, obs_BO, hidden_state_BL1W_


def _belief_policy_step(context, belief_model_params, agent_params, carry):
    """Run the existing policy and belief encoding for one scan step.

    Args:
        context: Existing environment, policy, verifier, belief state, and configuration.
        belief_model_params: Belief parameters selected by the existing outer vmap.
        agent_params: Policy parameters selected by the existing outer vmap.
        carry: Original RNG, done, authority, observation, actor-carry, and belief-carry tuple.

    Returns:
        Next random key, chosen actions, and updated policy and belief carries.
    """

    # Split actor keys before selecting actions and advancing the belief encoder.
    env, agent, verifier, bm_train_state, conv_idx, config = context
    rng, done_B, env_state_E_, obs_EO_, hidden_state_LBW_, bm_hidden_state_LBW_ = carry
    avail_actions_BA, obs_BO, hidden_state_BL1W_ = _belief_policy_inputs(context, carry)
    _act = partial(agent.act, agent_params)
    rng, _rng = jax.random.split(rng)
    rng_B_ = jax.random.split(_rng, config["NUM_ACTORS"])

    next_hidden_state_BL1W_, actions_B = jax.vmap(_act, (0, 0, 0, 0, 0))(
        obs_BO, done_B, avail_actions_BA, hidden_state_BL1W_, rng_B_
    )

    # Reshape back from (B, L, 1, W) to (L, B, W)
    next_hidden_state_LBW_ = jax.tree.map(
        lambda x: x.squeeze(axis=2).transpose(1, 0, 2), next_hidden_state_BL1W_
    )

    next_bm_hidden_state_LBW_, encoded_state_BW = bm_train_state.apply_fn(
        belief_model_params,
        bm_hidden_state_LBW_,
        obs_BO,
        done_B,
        method=BeliefModel.encode,
    )

    return rng, actions_B, next_hidden_state_LBW_, next_bm_hidden_state_LBW_


def _belief_authority_step(context, rng, env_state_E_, actions_B):
    """Advance authority with the original action and metric layouts.

    Args:
        context: Existing environment, policy, verifier, belief state, and configuration.
        rng: Runtime key advanced in the original policy and authority order.
        env_state_E_: Wrapped pre-action authority states with the environment batch axis.
        actions_B: Policy actions in the original flattened actor layout.

    Returns:
        Next random key, observations, authority state, done flags, and environment
        actions.
    """

    # Split environment keys before stepping authority and preserving the existing reshapes.
    env, agent, verifier, bm_train_state, conv_idx, config = context
    rng, _rng = jax.random.split(rng)
    rng_E_ = jax.random.split(_rng, config["NUM_ENVS"])
    # Unbatch actions back into env dict form (E×P), then squeeze extra dimension
    env_act_E1_ = unbatchify(actions_B, env.agents, config["NUM_ENVS"], env.num_agents)
    env_act_E_ = jax.tree.map(lambda x: x.squeeze(), env_act_E1_)
    # Step all environments in parallel.
    next_obs_EO_, next_env_state_E_, reward_E_, next_done_E_, info_EP_ = jax.vmap(
        env.step, in_axes=(0, 0, 0)
    )(rng_E_, env_state_E_, env_act_E_)
    # Batchify rewards and dones.
    reward_B = batchify(reward_E_, env.agents, config["NUM_ACTORS"]).squeeze()
    next_done_B = batchify(next_done_E_, env.agents, config["NUM_ACTORS"]).squeeze()
    # Re-shape info dict to B dimension.
    # Preserve verifier axis `J` inside `all_info` (shape (E,P,J) -> (B,J)).
    info_all_EPJ = info_EP_["all_info"]
    info_B_ = {
        **jax.tree.map(
            lambda x: x.swapaxes(0, 1).reshape((config["NUM_ACTORS"])),
            {k: v for k, v in info_EP_.items() if k != "all_info"},
        ),
        "all_info": jax.tree.map(
            lambda x: x.swapaxes(0, 1).reshape((config["NUM_ACTORS"], x.shape[-1])),
            info_all_EPJ,
        ),
    }

    return rng, next_obs_EO_, next_env_state_E_, next_done_B, env_act_E_


def _resample_belief_hand(
    context,
    belief_model_params,
    rng,
    next_obs_EO_,
    next_env_state_E_,
    next_done_B,
    next_bm_hidden_state_LBW_,
):
    """Retain the existing next-observation encoding and hand sampling.

    Args:
        context: Existing environment, policy, verifier, belief state, and configuration.
        belief_model_params: Belief parameters selected by the existing outer vmap.
        rng: Runtime key advanced in the original policy and authority order.
        next_obs_EO_: Post-action observations indexed by agent with an environment batch axis.
        next_env_state_E_: Wrapped post-action authority states.
        next_done_B: Post-action completion flags in flattened actor order.
        next_bm_hidden_state_LBW_: Belief recurrent carry after encoding the pre-action observations.

    Returns:
        Resampled environment state and belief-player indices.
    """

    # Encode the new observations before selecting the belief player and sampling its hand.
    env, agent, verifier, bm_train_state, conv_idx, config = context
    next_obs_BO = batchify(next_obs_EO_, env.agents, config["NUM_ACTORS"])
    # sample hand of new state
    _, next_encoded_state_BW = bm_train_state.apply_fn(
        belief_model_params,
        next_bm_hidden_state_LBW_,
        next_obs_BO,
        next_done_B,
        method=BeliefModel.encode,
    )

    # Convert cur_player_idx (one-hot) to index array, same as in train.py
    # acting_player_idx_E = jax.vmap(
    #     lambda x: jnp.nonzero(x, size=1)[0][0]
    # )(env_state_E_.env_state.env_state.cur_player_idx)
    belief_player_idx_E = jax.vmap(lambda x: jnp.nonzero(x, size=1)[0][0])(
        next_env_state_E_.env_state.env_state.cur_player_idx
    )

    # Create a TrainState with the correct params for this batch (belief_model_params from vmap)
    temp_bm_train_state = bm_train_state.replace(params=belief_model_params)

    fict_env_state_E_, bm_metrics_E_ = sample_hand_from_belief_learned(
        temp_bm_train_state,
        rng,
        next_env_state_E_.env_state.env_state,
        next_encoded_state_BW,
        next_obs_BO,
        belief_player_idx_E,
    )

    return fict_env_state_E_, belief_player_idx_E


def _belief_metrics(
    context, env_act_E_, env_state_E_, fict_env_state_E_, belief_player_idx_E
):
    """Retain the existing convention checks on sampled belief hands.

    Args:
        context: Existing environment, policy, verifier, belief state, and configuration.
        env_act_E_: Actions mapped back into environment-agent dictionaries.
        env_state_E_: Wrapped pre-action authority states with the environment batch axis.
        fict_env_state_E_: Authority states containing the existing sampled belief hands.
        belief_player_idx_E: Original post-action acting-player indices used by belief sampling.

    Returns:
        Belief correctness, convention-taken flags, and mean player-zero convention
        action rate.
    """

    # Replace the selected hand before comparing original convention actions with sampled applicability.
    env, agent, verifier, bm_train_state, conv_idx, config = context
    actions_EP = jnp.stack([env_act_E_[agent] for agent in env.agents], axis=1)
    fict_player_hands_EPHCR = fict_env_state_E_.player_hands
    # move all hands one step back, so that the receiving player is the belief player
    player_hands_EPHCR = env_state_E_.env_state.env_state.player_hands
    re_sampled_player_hands_EPHCR = player_hands_EPHCR.at[:, belief_player_idx_E].set(
        fict_player_hands_EPHCR.at[:, belief_player_idx_E].get()
    )
    resampled_env_state_E_ = env_state_E_.env_state.env_state.replace(
        player_hands=re_sampled_player_hands_EPHCR
    )  # replace the receiving player's hand with the resampled hand

    p0_convention_action_taken_EJ = jax.vmap(
        verifier.convention_action_taken, in_axes=(0, 0)
    )(env_state_E_.env_state.env_state, actions_EP)
    # p1_hand_sampled_correctly_EJ = jax.vmap(verifier.check_own_hand_sampled_correctly)(fict_env_state_E_)
    p1_hand_sampled_correctly_EJ = jax.vmap(verifier.check_convention_applies_all)(
        resampled_env_state_E_
    )

    if conv_idx > -1:
        p0_convention_action_taken_E = p0_convention_action_taken_EJ.at[
            :, conv_idx
        ].get()
        p1_hand_sampled_correctly_E = p1_hand_sampled_correctly_EJ.at[:, conv_idx].get()
    else:
        p0_convention_action_taken_E = p0_convention_action_taken_EJ.any(axis=1)
        p1_hand_sampled_correctly_E = p1_hand_sampled_correctly_EJ.any(axis=1)

    correct = (p1_hand_sampled_correctly_E * p0_convention_action_taken_E).sum()
    taken = p0_convention_action_taken_E.sum()

    return correct, taken, p0_convention_action_taken_E.mean()


def _belief_env_step(context, belief_model_params, agent_params, carry, unused):
    """Orchestrate one legacy belief step with the original carry fields.

    Args:
        context: Existing environment, policy, verifier, belief state, and configuration.
        belief_model_params: Belief parameters selected by the existing outer vmap.
        agent_params: Policy parameters selected by the existing outer vmap.
        carry: Original RNG, done, authority, observation, actor-carry, and belief-carry tuple.
        unused: Unused scan input retained by the existing transformed signature.

    Returns:
        Updated belief-rollout carry and per-step metrics.
    """

    # Advance policy and authority before sampling the hand and returning the existing metrics.
    env_state_E_ = carry[2]
    rng, actions_B, next_hidden_state_LBW_, next_bm_hidden_state_LBW_ = (
        _belief_policy_step(context, belief_model_params, agent_params, carry)
    )
    rng, next_obs_EO_, next_env_state_E_, next_done_B, env_act_E_ = (
        _belief_authority_step(context, rng, env_state_E_, actions_B)
    )
    fict_env_state_E_, belief_player_idx_E = _resample_belief_hand(
        context,
        belief_model_params,
        rng,
        next_obs_EO_,
        next_env_state_E_,
        next_done_B,
        next_bm_hidden_state_LBW_,
    )
    metrics = _belief_metrics(
        context, env_act_E_, env_state_E_, fict_env_state_E_, belief_player_idx_E
    )
    return (
        rng,
        next_done_B,
        next_env_state_E_,
        next_obs_EO_,
        next_hidden_state_LBW_,
        next_bm_hidden_state_LBW_,
    ), metrics


def _belief_rollout(context, belief_model_params, agent_params, game_seed_keys):
    """Run the fixed-length belief rollout with game identities supplied as inputs.

    Args:
        context: Existing environment, policy, verifier, belief state, and configuration.
        belief_model_params: Belief parameters selected by the existing outer vmap.
        agent_params: Policy parameters selected by the existing outer vmap.
        game_seed_keys: Dynamic reset keys shared by the evaluated model pairs.

    Returns:
        Final belief accuracy and mean convention-played metric.
    """

    # Initialize the same keys and carries before scanning 240 steps and averaging the results.
    env, agent, verifier, bm_train_state, conv_idx, config = context

    rng = runtime_key_from_game_seed_key(game_seed_keys[0])
    obs_EO_, env_state_E_ = jax.vmap(env.reset)(game_seed_keys)
    hidden_state_LBW_ = agent.initialize_hidden_state(
        config["RNN"],
        config["NUM_RNN_LAYERS"],
        config["NUM_ACTORS"],
        config["LAYER_WIDTH"],
    )
    bm_hidden_state_LBW_ = LSTMEncoder.initialize_hidden_state(
        config["NUM_RNN_LAYERS"], config["NUM_ACTORS"], config["LAYER_WIDTH"]
    )

    _env_step = partial(_belief_env_step, context, belief_model_params, agent_params)
    init_carry = (
        rng,
        jnp.zeros((config["NUM_ACTORS"],), dtype=jnp.bool_),
        env_state_E_,
        obs_EO_,
        hidden_state_LBW_,
        bm_hidden_state_LBW_,
    )
    _, (correct, taken, conv_played) = jax.lax.scan(_env_step, init_carry, length=240)

    total_correct = correct.sum()
    total_taken = taken.sum()
    final_bm_acc = jnp.where(total_taken > 0, total_correct / total_taken, 0.0)
    final_conv_played_mean = conv_played.mean()
    return final_bm_acc, final_conv_played_mean


def evaluate_belief_models(
    bm_train_state, agent_params, conv_idx, config, *, game_seed_keys=None
):
    """Retain the legacy batched belief-evaluation interface.

    Args:
        bm_train_state: Belief parameters, application function, and existing training state.
        agent_params: Policy parameters selected by the existing outer vmap.
        conv_idx: Selected legacy convention index, or -1 for aggregate convention checks.
        config: Existing legacy belief-evaluation and policy configuration.
        game_seed_keys: Optional runtime game keys. The host defaults to the
            established seed-42 batch without specializing the compiled rollout.

    Returns:
        Legacy belief-evaluation metrics with the existing model batch axes.
    """

    # Construct the original wrappers before binding the unchanged scan and vmap boundaries.
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    verifier, _ = get_verifier(config)
    env = BaseConventionRewardWrapper(env=env, verifier=verifier, r_mix=None)
    env = LogWrapper(env)
    agent = Agent(config, env)

    context = _BeliefEvalContext(env, agent, verifier, bm_train_state, conv_idx, config)
    rollout = partial(_belief_rollout, context)
    if game_seed_keys is None:
        game_seed_keys = keys_from_game_seed_range(42, config["NUM_ENVS"])

    @jax.jit
    def evaluate_belief_models_batch(belief_model_params, agent_params, reset_keys):
        """Retain the existing compiled belief/model batch mapping.

        Args:
            belief_model_params: Belief parameters selected by the existing outer vmap.
            agent_params: Policy parameters selected by the existing outer vmap.
            reset_keys: Dynamic game-key batch shared across model pairs.

        Returns:
            Rollout metrics batched over matching belief and actor parameters.
        """

        # Map matching belief and actor parameter batches with the original axes.
        return jax.vmap(rollout, (0, 0, None))(
            belief_model_params, agent_params, reset_keys
        )

    bm_eval_results = evaluate_belief_models_batch(
        bm_train_state.params, agent_params, game_seed_keys
    )

    return bm_eval_results


def build_belief_evaluation_state(config, env):
    """Retain the existing belief-model loading and optimizer-state setup.

    Args:
        config: Existing model architecture, checkpoint, and optimizer settings.
        env: Authority supplying the configured hand and card dimensions.

    Returns:
        TrainState holding the belief application function, parameters, and optimizer state.
    """

    # Build the saved architecture before loading and stacking its existing parameters.
    belief_model = BeliefModel(
        hidden_size=config["LAYER_WIDTH"],
        num_colors=env.num_colors,
        num_ranks=env.num_ranks,
        hand_size=env.hand_size,
        num_rnn_layers=config["NUM_RNN_LAYERS"],
        num_ff_layers_encoder=config["NUM_FF_LAYERS_ENCODER"],
        num_ff_layers_decoder=config["NUM_FF_LAYERS_DECODER"],
    )

    if config["BELIEF_MODEL_FOLDER"] is not False:
        belief_model_filenames = sorted(
            [
                f
                for f in os.listdir(config["BELIEF_MODEL_FOLDER"])
                if f.endswith(".safetensors")
            ]
        )
        belief_model_params_list = [
            load_model_parameters(os.path.join(config["BELIEF_MODEL_FOLDER"], f))
            for f in belief_model_filenames
        ]
        belief_model_params_stacked = jax.tree.map(
            lambda *xs: jnp.stack(xs), *belief_model_params_list[: config["NUM_GPUS"]]
        )

    else:
        belief_model_params_stacked = jnp.zeros(config["NUM_GPUS"])

    bm_train_state = TrainState.create(
        apply_fn=belief_model.apply,
        params=belief_model_params_stacked,
        tx=optax.adam(learning_rate=config["BM_LR"]),
    )

    return bm_train_state

import sys
import argparse
import yaml
import jax
import jax.numpy as jnp
import numpy as np
import optax
from typing import NamedTuple, Any
from flax.training.train_state import TrainState
import distrax
import jaxmarl
import wandb
from hydra import initialize, compose
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf, DictConfig
import os
import re
import time
from networks import ActorCritic
from utils import batchify, unbatchify, save_model_checkpoint, get_cross_play_scores, plot_xp_matrix, generate_action_plots, log_convention_metrics, log_global_metrics
from safetensors.flax import load_file
from flax.traverse_util import unflatten_dict
from conventions.base import BaseConventionRewardWrapper
from wrappers import ConventionRewardLogWrapper
from conventions.adaptive import (
    adaptive_constraint_config,
    build_resolved_classifier_for_config,
    combine_reward_cost_advantages,
    compute_cost_returns_and_advantages,
    compute_decision_constraint_metrics,
    controller_rollout_lambda,
    init_controller_state,
    update_controller_state,
    ADAPTIVE_CONSTRAINT_MODE,
    reward_shaping_mode,
)
from conventions.utils import get_verifier
import copy
from functools import partial
# ABC_ means either pytree with all leaves having shape ABC, or a jnp.ndarray whose shape begins with ABC
# T = NUM_STEPS
# E = NUM_ENVS
# P = NUM_PLAYERS
# B = BATCH_SIZE = NUM_ACTORS = E * P
# O = OBSERVATION_SPACE_SIZE
# A = ACTION_SPACE_SIZE
# H = HAND_SIZE
# C = NUM_COLORS
# R = NUM_RANKS
# X = C * R
# Y = H * C * R
# M = MINIBATCH_SIZE
# W = LAYER_WIDTH
# L = NUM_RNN_LAYERS
# J = NUM_VERIFIERS


class Transition(NamedTuple):
    done: jnp.ndarray
    action: jnp.ndarray
    prev_action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    hand: jnp.ndarray
    info: jnp.ndarray
    avail_actions: jnp.ndarray
    env_state: Any
    hidden_state: Any
    conv_action_idxs: jnp.ndarray


def make_train(config, run_name, wandb_run_name):
    # Configure R_MIX
    num_convs = len(config["CONVENTIONS"])
    if config["R_MIX"] is False:
        config["R_MIX"] = [(0.0, 0.0, 0.0)] * num_convs
    elif isinstance(config["R_MIX"], list) and len(config["R_MIX"]) == 1 and num_convs > 1:
        config["R_MIX"] = config["R_MIX"] * num_convs

    if config["CONV_ACTION_LOSS_MASKS"] is False:
        config["CONV_ACTION_LOSS_MASKS"] = ["None"] * num_convs
    elif isinstance(config["CONV_ACTION_LOSS_MASKS"], list) and len(config["CONV_ACTION_LOSS_MASKS"]) == 1 and num_convs > 1:
        config["CONV_ACTION_LOSS_MASKS"] = config["CONV_ACTION_LOSS_MASKS"] * num_convs

    if config["CONV_PI_INJECTION"] is False:
        config["CONV_PI_INJECTION"] = ["None"] * num_convs
    elif isinstance(config["CONV_PI_INJECTION"], list) and len(config["CONV_PI_INJECTION"]) == 1 and num_convs > 1:
        config["CONV_PI_INJECTION"] = config["CONV_PI_INJECTION"] * num_convs
    adaptive_config = adaptive_constraint_config(config)
    shaping_mode = reward_shaping_mode(config)
    resolved_classifier = build_resolved_classifier_for_config(config)

    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    verifier, convention_strs = get_verifier(config)
    config["CONVENTIONS_STR"] = convention_strs
    env = BaseConventionRewardWrapper(
        env=env,
        verifier=verifier,
        r_mix=config["R_MIX"],
        reward_shaping_mode=shaping_mode,
        resolved_classifier=resolved_classifier,
    )
    env = ConventionRewardLogWrapper(env)

    config["ACTING_PLAYER_ONLY"] = False
    config["NUM_ACTORS"] = env.num_agents * config["NUM_ENVS"]
    config["NUM_UPDATES"] = int(float(config["TOTAL_TIMESTEPS"])) // config["NUM_STEPS"] // config["NUM_ENVS"]
    config["MINIBATCH_SIZE"] = config["NUM_ACTORS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"]
    config["NUM_OUTER_UPDATES"] = config["NUM_UPDATES"] // config["LOG_INTERVAL"]
    config["NUM_UPDATES_PER_INNER_LOOP"] = config["NUM_UPDATES"] // config["NUM_OUTER_UPDATES"]
    config["NUM_GPUS"] = jax.device_count()

    # Load (or initialise dummy) actor-critic params for each device.
    if config["ACTOR_CRITIC_FOLDER"] == False:
        actor_critic_params_stacked = jnp.zeros(config["NUM_GPUS"])
    else:
        actor_critic_filenames = sorted([f for f in os.listdir(config["ACTOR_CRITIC_FOLDER"]) if f.endswith(".safetensors")])
        def _load_ac_params(path):
            raw = unflatten_dict(load_file(path), sep=",")
            if "params" not in raw:
                return {"params": raw}
            return raw
        actor_critic_params_list = [_load_ac_params(os.path.join(config["ACTOR_CRITIC_FOLDER"], f)) for f in actor_critic_filenames]
        actor_critic_params_stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *actor_critic_params_list[:config["NUM_GPUS"]])
        print("Loaded ActorCritic Weights from: ")
        for f in actor_critic_filenames:
            print(f)

    assert config.get("BEHAVIORAL_CLONING_FOLDER", False), "BEHAVIORAL_CLONING_FOLDER must be set"
    bc_filenames = sorted([f for f in os.listdir(config["BEHAVIORAL_CLONING_FOLDER"]) if f.endswith(".safetensors")])
    bc_params = _load_ac_params(os.path.join(config["BEHAVIORAL_CLONING_FOLDER"], bc_filenames[0]))
    print("Loaded BC weights from:", bc_filenames[0])

    def linear_schedule(count):
        frac = 1.0 - (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"])) / config["NUM_UPDATES"]
        return config["LR"] * frac

    def _get_init_update_state(rng, actor_critic_params):
        ac_network = ActorCritic(env.action_space(env.agents[0]).n, config=config)

        obs_shape = env.observation_space(env.agents[0]).shape
        if not isinstance(obs_shape, tuple):
            obs_shape = (int(obs_shape),)
        print('Obs shape:', obs_shape)

        if config["ACTOR_CRITIC_FOLDER"] == False:
            rng, _rng = jax.random.split(rng)
            init_x = (
                jnp.zeros((1, config["NUM_ACTORS"], *obs_shape)),
                jnp.zeros((1, config["NUM_ACTORS"], env.hand_size * env.num_colors * env.num_ranks)),
                jnp.zeros((1, config["NUM_ACTORS"])),
                jnp.zeros((1, config["NUM_ACTORS"], env.action_space(env.agents[0]).n)),
            )
            init_hidden_state = ActorCritic.initialize_hidden_state(
                config["RNN"], config["NUM_RNN_LAYERS"], config["NUM_ACTORS"], config["LAYER_WIDTH"]
            )
            ac_network_params = ac_network.init(_rng, init_hidden_state, init_x)
        else:
            ac_network_params = actor_critic_params

        if config["ANNEAL_LR"]:
            ac_tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(learning_rate=linear_schedule, eps=1e-5),
            )
        else:
            ac_tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(config["LR"], eps=1e-5),
            )

        train_state = TrainState.create(
            apply_fn=ac_network.apply,
            params=ac_network_params,
            tx=ac_tx,
        )

        rng, _rng = jax.random.split(rng)
        rng_E_ = jax.random.split(_rng, config["NUM_ENVS"])
        obs_EO_, env_state_E_ = jax.vmap(env.reset)(rng_E_)
        done_B = jnp.ones((config["NUM_ACTORS"]), dtype=bool)
        init_hidden_state_LBW_ = ActorCritic.initialize_hidden_state(
            config["RNN"], config["NUM_RNN_LAYERS"], config["NUM_ACTORS"], config["LAYER_WIDTH"]
        )
        prev_action_B = jnp.full((config["NUM_ACTORS"],), 20, dtype=int)
        controller_state = init_controller_state(config)

        runner_state = (
            train_state,
            env_state_E_,
            prev_action_B,
            obs_EO_,
            done_B,
            init_hidden_state_LBW_,
            controller_state,
            rng,
        )
        return (runner_state, 0)

    @jax.jit
    def update_agents(update_state, process_id):

        def _update_step(update_runner_state, unused):
            runner_state, update_steps = update_runner_state
            init_hidden_state_LBW_ = runner_state[-3]

            def _env_step(runner_state, predetermined_action_B):
                train_state, env_state_E_, prev_action_B, obs_EO_, done_B, hidden_state_LBW_, controller_state, rng = runner_state

                # SELECT ACTION
                avail_actions_EA_ = jax.vmap(env.get_legal_moves)(env_state_E_.env_state.env_state)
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
                obs_BO = batchify(obs_EO_, env.agents, config["NUM_ACTORS"])
                hand_EPHCR = env_state_E_.env_state.env_state.player_hands
                hand_BHX = hand_EPHCR.swapaxes(0, 1).reshape(
                    (config["NUM_ACTORS"], hand_EPHCR.shape[2], -1)
                )
                hand_BY = hand_BHX.reshape((config["NUM_ACTORS"], -1))

                ac_in_1B_ = (obs_BO[None], hand_BY[None], done_B[None], avail_actions_BA[None])
                next_hidden_state_LBW_, action_logits_1BA, value_1B = train_state.apply_fn(
                    train_state.params, hidden_state_LBW_, ac_in_1B_
                )
                action_logits_BA = action_logits_1BA.squeeze()
                value_B = value_1B.squeeze()
                pi_BA_ = distrax.Categorical(action_logits_BA)
                rng, _rng = jax.random.split(rng)
                sampled_action_B = pi_BA_.sample(seed=_rng)
                action_B = sampled_action_B * (predetermined_action_B == -1) + predetermined_action_B * (
                    predetermined_action_B != -1
                )
                log_prob_B = pi_BA_.log_prob(action_B)
                env_act_E1_ = unbatchify(action_B, env.agents, config["NUM_ENVS"], env.num_agents)
                env_act_E_ = jax.tree.map(lambda x: x.squeeze(), env_act_E1_)

                # STEP ENV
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
                        lambda x: x.swapaxes(0, 1).reshape((config["NUM_ACTORS"], x.shape[-1])),
                        info_all_EPJ,
                    ),
                }
                avail_actions_EA_ = jax.vmap(env.get_legal_moves)(env_state_E_.env_state.env_state)
                get_available_actions_fn = partial(
                    verifier.get_available_actions,
                    env.agents,
                    masks=config["CONV_ACTION_LOSS_MASKS"],
                )
                conv_actions_EA_ = jax.vmap(get_available_actions_fn, (0, 0))(
                    env_state_E_.env_state.env_state, avail_actions_EA_
                )
                conv_actions_B = batchify(conv_actions_EA_, env.agents, config["NUM_ACTORS"]).squeeze()

                transition_B_ = Transition(
                    done_B,
                    action_B,
                    prev_action_B,
                    value_B,
                    reward_B,
                    log_prob_B,
                    obs_BO,
                    hand_BY,
                    info_B_,
                    avail_actions_BA,
                    env_state_E_,
                    hidden_state_LBW_,
                    conv_actions_B,
                )
                runner_state = (
                    train_state,
                    next_env_state_E_,
                    action_B,
                    next_obs_EO_,
                    next_done_B,
                    next_hidden_state_LBW_,
                    controller_state,
                    rng,
                )
                return runner_state, transition_B_

            predetermined_actions_TB = -jnp.ones(
                (config["NUM_STEPS"], config["NUM_ACTORS"]), dtype=int
            )
            runner_state, traj_batch_TB_ = jax.lax.scan(
                _env_step, runner_state, predetermined_actions_TB, config["NUM_STEPS"]
            )

            (
                train_state,
                last_env_state_E_,
                prev_action_B,
                last_obs_EO_,
                last_done_B,
                last_hidden_state_LBW_,
                controller_state,
                rng,
            ) = runner_state

            jax.experimental.io_callback(log_convention_metrics, None, traj_batch_TB_.info, process_id, jnp.arange(len(config["CONVENTIONS"])))
            env_reward = traj_batch_TB_.info["env_reward"].mean()
            convention_reward = traj_batch_TB_.info["convention_reward"].mean()
            constraint_metrics = {}
            if shaping_mode == ADAPTIVE_CONSTRAINT_MODE:
                constraint_metrics = compute_decision_constraint_metrics(
                    traj_batch_TB_.info,
                    traj_batch_TB_.done,
                    adaptive_lambda=controller_state.lagrange_multiplier,
                    objective=adaptive_config.objective,
                    alpha_global=adaptive_config.alpha_global,
                    alpha_cond=adaptive_config.alpha_cond,
                    eps=adaptive_config.eps,
                )
                controller_state, controller_logs = update_controller_state(
                    controller_state,
                    constraint_metrics,
                    config,
                )
                constraint_metrics.update(
                    {
                        key: value
                        for key, value in controller_logs.items()
                        if key != "controller_method"
                    }
                )

            # COMPUTE GAE TARGETS
            def _compute_targets(last_env_state_E_, last_obs_EO_, last_done_B, last_hidden_state_LBW_, traj_batch_TB_):
                last_obs_BO = batchify(last_obs_EO_, env.agents, config["NUM_ACTORS"])
                last_hand_EPHCR = last_env_state_E_.env_state.env_state.player_hands
                last_hand_BY = last_hand_EPHCR.swapaxes(0, 1).reshape((config["NUM_ACTORS"], -1))
                avail_actions_EA_ = jax.vmap(env.get_legal_moves)(last_env_state_E_.env_state.env_state)
                avail_actions_BA = jax.lax.stop_gradient(
                    batchify(avail_actions_EA_, env.agents, config["NUM_ACTORS"])
                )
                ac_in_1B_ = (last_obs_BO[None], last_hand_BY[None], last_done_B[None], avail_actions_BA[None])
                _, _, last_value_1B = train_state.apply_fn(
                    train_state.params, last_hidden_state_LBW_, ac_in_1B_
                )
                last_value_B = last_value_1B.squeeze()

                def _get_gae(gae_and_next_value_B_, transition_B_):
                    gae_B, next_value_B, next_done_B = gae_and_next_value_B_
                    done_B, value_B, reward_B = (
                        transition_B_.done, transition_B_.value, transition_B_.reward,
                    )
                    delta_B = reward_B + config["GAMMA"] * next_value_B * (1 - next_done_B) - value_B
                    gae_B = delta_B + config["GAMMA"] * config["GAE_LAMBDA"] * (1 - next_done_B) * gae_B
                    return (gae_B, value_B, done_B), gae_B

                init_B_ = (jnp.zeros_like(last_value_B), last_value_B, last_done_B)
                _, gae_TB = jax.lax.scan(_get_gae, init_B_, traj_batch_TB_, reverse=True, unroll=16)
                return gae_TB + traj_batch_TB_.value

            targets_TB = _compute_targets(
                last_env_state_E_, last_obs_EO_, last_done_B, last_hidden_state_LBW_, traj_batch_TB_
            )
            gae_TB = targets_TB - traj_batch_TB_.value
            if shaping_mode == ADAPTIVE_CONSTRAINT_MODE:
                _, cost_advantages_TB = compute_cost_returns_and_advantages(
                    traj_batch_TB_.info["raw_explicit_violation_cost"],
                    traj_batch_TB_.done,
                    gamma=config["GAMMA"],
                    gae_lambda=config["GAE_LAMBDA"],
                )
            else:
                cost_advantages_TB = jnp.zeros_like(gae_TB)

            # UPDATE NETWORK
            def _update_epoch(update_state, unused):
                def _update_minbatch(train_state, batch_info):
                    (
                        init_hidden_state_LMW_,
                        traj_batch_TM_,
                        gae_TM,
                        cost_advantages_TM,
                        targets_TM,
                    ) = batch_info

                    def _loss_fn(params):
                        actor_mask_TM = (1 < traj_batch_TM_.avail_actions.sum(axis=-1))
                        critic_mask_TM = 1 + jnp.zeros_like(actor_mask_TM)

                        # main AC network
                        _, action_logits_TMA, value_TM = train_state.apply_fn(
                            params,
                            init_hidden_state_LMW_,
                            (
                                traj_batch_TM_.obs,
                                traj_batch_TM_.hand,
                                traj_batch_TM_.done,
                                traj_batch_TM_.avail_actions,
                            ),
                        )
                        pi_TMA_ = distrax.Categorical(action_logits_TMA)
                        log_prob_TM = pi_TMA_.log_prob(traj_batch_TM_.action)

                        # BC network forward pass (frozen params, no gradient flows through bc_params)
                        _, action_logits_bc_TMA, _ = train_state.apply_fn(jax.lax.stop_gradient(bc_params), init_hidden_state_LMW_, (
                            traj_batch_TM_.obs,
                            traj_batch_TM_.hand,
                            traj_batch_TM_.done,
                            traj_batch_TM_.avail_actions,
                        ))
                        pi_bc_TMA_ = distrax.Categorical(action_logits_bc_TMA)
                        bc_kl_loss_TM = pi_bc_TMA_.kl_divergence(pi_TMA_)

                        value_pred_clipped_TM = traj_batch_TM_.value + (
                            value_TM - traj_batch_TM_.value
                        ).clip(-config["CLIP_EPS"], config["CLIP_EPS"])
                        value_losses_TM = jnp.square(value_TM - targets_TM)
                        value_losses_clipped_TM = jnp.square(value_pred_clipped_TM - targets_TM)
                        value_losses_TM = jnp.maximum(value_losses_TM, value_losses_clipped_TM)
                        value_loss = 0.5 * (critic_mask_TM * value_losses_TM).sum() / critic_mask_TM.sum()

                        logratio_TM = log_prob_TM - traj_batch_TM_.log_prob
                        ratio_TM = jnp.exp(logratio_TM)
                        gae_mean = jnp.sum(actor_mask_TM * gae_TM) / actor_mask_TM.sum()
                        gae_std = jnp.sqrt(
                            jnp.sum(actor_mask_TM * (gae_TM - gae_mean) ** 2) / actor_mask_TM.sum()
                        )
                        gae_normalized_TM = (gae_TM - gae_mean) / (gae_std + 1e-10)
                        actor_advantages_TM = combine_reward_cost_advantages(
                            gae_normalized_TM,
                            cost_advantages_TM,
                            controller_state.lagrange_multiplier,
                            config,
                        )
                        actor_losses_TM = ratio_TM * actor_advantages_TM
                        actor_losses_clipped_TM = (
                            jnp.clip(ratio_TM, 1.0 - config["CLIP_EPS"], 1.0 + config["CLIP_EPS"])
                            * actor_advantages_TM
                        )
                        actor_losses_TM = -jnp.minimum(actor_losses_TM, actor_losses_clipped_TM)
                        actor_loss = (actor_mask_TM * actor_losses_TM).sum() / actor_mask_TM.sum()

                        conv_action_idxs_TMA = traj_batch_TM_.conv_action_idxs
                        not_conv_action_idxs_TMA = 1.0 - conv_action_idxs_TMA
                        prob_TMA = jax.nn.softmax(action_logits_TMA, axis=-1)
                        prob_not_conv_action_TM = (prob_TMA * not_conv_action_idxs_TMA).sum(axis=-1)
                        conv_action_masking_loss = (
                            (actor_mask_TM * prob_not_conv_action_TM).sum()
                            / (actor_mask_TM.sum() + 1e-8)
                        )

                        entropy = (actor_mask_TM * pi_TMA_.entropy()).sum() / actor_mask_TM.sum()

                        bc_kl_loss = (actor_mask_TM * bc_kl_loss_TM).sum() / actor_mask_TM.sum()
                        
                        ippo_loss = (
                            actor_loss
                            + config["VF_COEF"] * value_loss
                            - config["ENT_COEF"] * entropy
                            + config["CONV_ACTION_MASKING_COEF"] * conv_action_masking_loss
                        )

                        total_loss = config["KL_COEF"] * bc_kl_loss + (1 - config["KL_COEF"]) * ippo_loss

                        clip_frac = (
                            actor_mask_TM * (jnp.abs(ratio_TM - 1) > config["CLIP_EPS"])
                        ).sum() / actor_mask_TM.sum()
                        ratio = ratio_TM.mean()

                        return total_loss, (value_loss, actor_loss, entropy, clip_frac, ratio, conv_action_masking_loss, bc_kl_loss)

                    grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
                    total_loss, grads = grad_fn(train_state.params)
                    train_state = train_state.apply_gradients(grads=grads)
                    return train_state, total_loss

                (
                    train_state,
                    init_hidden_state_LBW_,
                    traj_batch_TB_,
                    gae_TB,
                    cost_advantages_TB,
                    targets_TB,
                    rng,
                ) = update_state
                rng, _rng = jax.random.split(rng)
                batch = (init_hidden_state_LBW_, traj_batch_TB_, gae_TB, cost_advantages_TB, targets_TB)

                permutation = jax.random.permutation(_rng, config["NUM_ACTORS"])
                shuffled_batch = jax.tree.map(lambda x: jnp.take(x, permutation, axis=1), batch)
                minibatches = jax.tree.map(
                    lambda x: jnp.swapaxes(
                        jnp.reshape(x, [x.shape[0], config["NUM_MINIBATCHES"], -1] + list(x.shape[2:])),
                        1, 0,
                    ),
                    shuffled_batch,
                )

                train_state, total_loss = jax.lax.scan(_update_minbatch, train_state, minibatches)
                update_state = (train_state, init_hidden_state_LBW_, traj_batch_TB_, gae_TB, cost_advantages_TB, targets_TB, rng)
                return update_state, total_loss

            update_state = (train_state, init_hidden_state_LBW_, traj_batch_TB_, gae_TB, cost_advantages_TB, targets_TB, rng)
            update_state, loss_info = jax.lax.scan(_update_epoch, update_state, None, config["UPDATE_EPOCHS"])
            train_state = update_state[0]
            metric_TB_ = traj_batch_TB_.info
            metric = jax.tree.map(lambda x: x[-1].mean(), metric_TB_)
            metric.update(constraint_metrics)

            loss_info = jax.tree.map(lambda x: x.mean(), loss_info)
            metric["loss"] = {
                "total_loss": loss_info[0],
                "value_loss": loss_info[1][0],
                "loss_actor": loss_info[1][1],
                "entropy": loss_info[1][2],
                "clip_frac": loss_info[1][3],
                "ratio": loss_info[1][4],
                "conv_action_masking_loss": loss_info[1][5],
                "bc_kl_loss": loss_info[1][6],
            }

            jax.experimental.io_callback(log_global_metrics, None, metric, update_steps, env_reward, convention_reward, process_id)
            rng = update_state[-1]
            update_steps = update_steps + 1

            runner_state = (train_state, last_env_state_E_, prev_action_B, last_obs_EO_, last_done_B, last_hidden_state_LBW_, controller_state, rng)
            return (runner_state, update_steps), None

        update_state, _ = jax.lax.scan(_update_step, update_state, None, config["NUM_UPDATES_PER_INNER_LOOP"])
        return update_state

    def train(rng):
        rng, _rng = jax.random.split(rng)
        _rng = jax.random.split(_rng, config["NUM_GPUS"])
        update_states = jax.pmap(_get_init_update_state, axis_name="devices")(_rng, actor_critic_params_stacked)

        pmapped_update = jax.pmap(update_agents, axis_name="devices")

        wandb.log({"Avg SP": 0, "Min SP": 0, "Max SP": 0, "Avg XP": 0, "UpdateStep": 0})
        last_call_time = time.time()

        print("Number of GPUs: ", config["NUM_GPUS"])
        print("Visible CUDA devices:", jax.devices())
        print("Number of outer updates: ", config["NUM_OUTER_UPDATES"])

        for i in range(config["NUM_OUTER_UPDATES"]):
            print('\n')
            print("Outer Update Step:", i + 1)

            before_update = time.time()
            if not config["DEBUG"]:
                update_states = pmapped_update(update_states, jnp.arange(config["NUM_GPUS"]))
            jax.block_until_ready(update_states)
            now = time.time()
            print("Time for Update:", now - before_update)

            update_states_one_gpu = jax.tree.map(lambda x: jax.device_put(x, jax.devices()[0]), update_states)
            train_states = update_states_one_gpu[0][0]
            actor_critic_params = [jax.tree.map(lambda x: x[j], train_states).params for j in range(config["NUM_GPUS"])]
            update_steps = update_states_one_gpu[1][0]

            dict_to_log = {}

            if config["XP_LOGGING"]:
                def log_eval_policy_metrics(rng, conv_idx, conv_str_repr):
                    before_xp = time.time()
                    sp_scores, xp_scores, sp_play_card_knowledge, xp_play_card_knowledge, sp_action_matrices, xp_action_matrices, sp_convention_metrics, xp_convention_metrics, _ = get_cross_play_scores(rng, actor_critic_params, conv_idx, config)
                    avg_sp_score, avg_xp_score = sp_scores.mean(), xp_scores.mean()
                    min_sp_score, max_sp_score = sp_scores.min(), sp_scores.max()
                    print(f"{conv_str_repr} Time for XP:", time.time() - before_xp)

                    if conv_idx == -1:
                        dict_to_log["Avg SP"] = avg_sp_score
                        dict_to_log["Min SP"] = min_sp_score
                        dict_to_log["Max SP"] = max_sp_score
                        dict_to_log["Avg XP"] = avg_xp_score
                        dict_to_log["UpdateStep"] = update_steps

                        play_card_knowledge_names = ["Neither", "OnlyColor", "OnlyRank", "Both"]
                        sp_play_card_knowledge = list(sp_play_card_knowledge)
                        for j in range(len(play_card_knowledge_names)):
                            for process_id in range(config["NUM_GPUS"]):
                                dict_to_log[f"{process_id}_eval/{play_card_knowledge_names[j]}"] = sp_play_card_knowledge[j][process_id]

                        for process_id in range(config["NUM_GPUS"]):
                            fig = generate_action_plots(sp_action_matrices[process_id], process_id)
                            wandb.log({f"{process_id}_eval/ActionMatrix/SP_{process_id}": fig})

                        fig = plot_xp_matrix(sp_scores, xp_scores)
                        wandb.log({f"{conv_str_repr}/XP_Matrix": fig})
                    else:
                        for process_id in range(config["NUM_GPUS"]):
                            dict_to_log[f"{conv_str_repr}/{process_id}_eval/FracConventionApplies"] = sp_convention_metrics[0][process_id]
                            dict_to_log[f"{conv_str_repr}/{process_id}_eval/FracConventionPlayed"] = sp_convention_metrics[1][process_id]
                            dict_to_log[f"{conv_str_repr}/{process_id}_eval/FracConventionBroken"] = sp_convention_metrics[2][process_id]
                            dict_to_log[f"{conv_str_repr}/{process_id}_eval/CumConventionActionTaken"] = sp_convention_metrics[3][process_id]

                for conv_idx, conv_str_repr in enumerate(config["CONVENTIONS_STR"]):
                    rng, _rng = jax.random.split(rng)
                    log_eval_policy_metrics(_rng, conv_idx, conv_str_repr)

                rng, _rng = jax.random.split(rng)
                log_eval_policy_metrics(_rng, -1, "All")

            # SAVE CHECKPOINT
            if config["CHECKPOINTS"] == False and i != config["NUM_OUTER_UPDATES"] - 1:
                pass
            else:
                print("Save ActorCritic Weights")
                list_train_states = [jax.tree.map(lambda x: x[j], train_states) for j in range(config["NUM_GPUS"])]
                for process_id, train_state in enumerate(list_train_states):
                    save_model_checkpoint(train_state, run_name, wandb_run_name, process_id, config)

            elapsed = now - last_call_time
            if i >= 2:
                remaining = elapsed * (config["NUM_OUTER_UPDATES"] - i + 1) / 3600
            else:
                remaining = 0
            dict_to_log["Time remaining in hours"] = remaining
            last_call_time = time.time()

            wandb.log(dict_to_log)

        return {"update_states": update_states}

    return train


def _get_run_name_and_tags(config):
    run_name = ""
    tags = []
    num_agents = str(config["ENV_KWARGS"]["num_agents"]) + "P"

    if config["CRITIC_CENTRALIZED"]:
        run_name += "MAPPO"
        tags += ["MAPPO"]
    else:
        run_name += "IPPO_HDR"
        tags += ["IPPO_HDR"]
    run_name += "_" + num_agents
    tags += [num_agents]

    if config["R_MIX"] is not False and any(
        any(float(v) != 0.0 for v in t) for t in config["R_MIX"]
    ):
        run_name += "_R_MIX"
        tags += ["R_MIX"]

    return run_name, tags


def single_run(config):
    if config["SEED"] != False:
        seed = config["SEED"]
    else:
        seed = np.random.randint(10000)
    rng = jax.random.PRNGKey(seed)

    run_name, tags = _get_run_name_and_tags(config)
    wandb_run_name = run_name + config["SUFFIX"]

    run = wandb.init(
        project=config.get("WANDB_PROJECT") or None,
        name=wandb_run_name,
        tags=tags,
        config=config,
        mode=config["WANDB_MODE"],
    )
    with jax.disable_jit(False):
        train_jit = make_train(config, run_name, wandb_run_name)
        out = train_jit(rng)
        run.finish()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "experiment",
        nargs="?",
        default="ippo",
        help="Experiment config name (e.g. ippo, ippo_maxent)",
    )
    parser.add_argument(
        "--config-file",
        default=None,
        help="Path to a pre-built config YAML (bypasses hydra composition). "
             "Used by pipeline_train.py to run frozen configs.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.config_file is not None:
        with open(args.config_file) as f:
            cfg_dict = yaml.safe_load(f)
    else:
        with initialize(version_base=None, config_path="config"):
            cfg = compose(config_name=args.experiment)
            print(OmegaConf.to_yaml(cfg))
            cfg_dict = OmegaConf.to_container(cfg, resolve=True)

    single_run(cfg_dict)


if __name__ == "__main__":
    main()

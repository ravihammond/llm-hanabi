"""HDR PPO and frozen-policy update phases."""

import distrax
import jax
import jax.numpy as jnp

from rl.constraints.adaptive import (
    compute_training_cost_advantages,
    normalize_and_combine_actor_advantages,
    update_adaptive_constraints_from_rollout,
)
from rl.training.hdr.ippo_hdr_rollout import build_environment_step
from rl.training.training_metrics import log_global_metrics
from rl.training.training_update import compute_targets


def compute_value_loss(config, critic_mask_TM, targets_TM, traj_batch_TM_, value_TM):
    """Compute the clipped critic loss for one minibatch.

    Args:
        config: Mutable training and network configuration.
        critic_mask_TM: Time-major critic weighting mask.
        targets_TM: Time-major critic targets for one minibatch.
        traj_batch_TM_: Time-major rollout fields selected for one minibatch.
        value_TM: Time-major current critic estimates.

    Returns:
        The masked scalar value loss.
    """
    # Compare unclipped and clipped predictions before averaging the larger error.
    value_pred_clipped_TM = traj_batch_TM_.value + (
        value_TM - traj_batch_TM_.value
    ).clip(-config["CLIP_EPS"], config["CLIP_EPS"])
    value_losses_TM = jnp.square(value_TM - targets_TM)
    value_losses_clipped_TM = jnp.square(value_pred_clipped_TM - targets_TM)
    value_losses_TM = jnp.maximum(value_losses_TM, value_losses_clipped_TM)
    value_loss = 0.5 * (critic_mask_TM * value_losses_TM).sum() / critic_mask_TM.sum()

    return value_loss


def compute_actor_loss(
    actor_mask_TM,
    config,
    controller_state,
    cost_advantages_TM,
    gae_TM,
    log_prob_TM,
    traj_batch_TM_,
):
    """Compute the clipped actor objective with constraint advantages.

    Args:
        actor_mask_TM: Time-major mask of minibatch actors with genuine action choices.
        config: Mutable training and network configuration.
        controller_state: Current adaptive-constraint controller state.
        cost_advantages_TM: Time-major constraint-cost advantages for one minibatch.
        gae_TM: Time-major reward advantages for one minibatch.
        log_prob_TM: Log probabilities assigned to sampled minibatch actions.
        traj_batch_TM_: Time-major rollout fields selected for one minibatch.

    Returns:
        Probability ratios and the masked actor loss.
    """
    # Normalize and combine advantages before applying the original PPO clipping.
    logratio_TM = log_prob_TM - traj_batch_TM_.log_prob
    ratio_TM = jnp.exp(logratio_TM)
    actor_advantages_TM = normalize_and_combine_actor_advantages(
        gae_TM,
        actor_mask_TM,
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

    return (ratio_TM, actor_loss)


def compute_frozen_policy_kl(
    bc_params, init_hidden_state_LMW_, pi_TMA_, train_state, traj_batch_TM_
):
    """Compare the frozen cloning policy with the current actor.

    Args:
        bc_params: Frozen behavioral-cloning parameter tree.
        init_hidden_state_LMW_: Initial recurrent carry for the minibatch actor lanes.
        pi_TMA_: Time-major categorical policy over minibatch actions.
        train_state: Current actor parameters, optimizer state, and apply function.
        traj_batch_TM_: Time-major rollout fields selected for one minibatch.

    Returns:
        Time-major KL divergence for every minibatch actor.
    """
    # Stop gradients through the cloning parameters while reusing the actor network.
    _, action_logits_bc_TMA, _ = train_state.apply_fn(
        jax.lax.stop_gradient(bc_params),
        init_hidden_state_LMW_,
        (
            traj_batch_TM_.obs,
            traj_batch_TM_.hand,
            traj_batch_TM_.done,
            traj_batch_TM_.avail_actions,
        ),
    )
    pi_bc_TMA_ = distrax.Categorical(action_logits_bc_TMA)
    bc_kl_loss_TM = pi_bc_TMA_.kl_divergence(pi_TMA_)

    return bc_kl_loss_TM


def combine_policy_losses(
    actor_loss, actor_mask_TM, bc_kl_loss_TM, config, pi_TMA_, value_loss
):
    """Combine actor, critic, entropy, and cloning losses.

    Args:
        actor_loss: Masked clipped actor objective.
        actor_mask_TM: Time-major mask of minibatch actors with genuine action choices.
        bc_kl_loss_TM: Time-major KL divergence from the frozen cloning policy.
        config: Mutable training and network configuration.
        pi_TMA_: Time-major categorical policy over minibatch actions.
        value_loss: Masked clipped critic objective.

    Returns:
        Mean entropy, mean cloning KL, and the weighted total loss.
    """
    # Average entropy and cloning divergence before applying the configured weights.
    entropy = (actor_mask_TM * pi_TMA_.entropy()).sum() / actor_mask_TM.sum()
    bc_kl_loss = (actor_mask_TM * bc_kl_loss_TM).sum() / actor_mask_TM.sum()
    ippo_loss = (
        actor_loss + config["VF_COEF"] * value_loss - config["ENT_COEF"] * entropy
    )
    total_loss = config["KL_COEF"] * bc_kl_loss + (1 - config["KL_COEF"]) * ippo_loss

    return (entropy, bc_kl_loss, total_loss)


def evaluate_actor_policy(init_hidden_state_LMW_, params, train_state, traj_batch_TM_):
    """Evaluate actor logits and values for the original minibatch inputs.

    Args:
        init_hidden_state_LMW_: Initial recurrent carry for the minibatch actor lanes.
        params: Actor parameter tree being differentiated.
        train_state: Current actor parameters, optimizer state, and apply function.
        traj_batch_TM_: Time-major rollout fields selected for one minibatch.

    Returns:
        Actor and critic masks, values, distribution, and action log probabilities.
    """
    # Mark genuine action choices, then replay the actor from its saved recurrent carry.
    actor_mask_TM = 1 < traj_batch_TM_.avail_actions.sum(axis=-1)
    critic_mask_TM = 1 + jnp.zeros_like(actor_mask_TM)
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

    return (actor_mask_TM, critic_mask_TM, value_TM, pi_TMA_, log_prob_TM)


def build_loss_function(
    bc_params,
    config,
    controller_state,
    cost_advantages_TM,
    gae_TM,
    init_hidden_state_LMW_,
    targets_TM,
    train_state,
    traj_batch_TM_,
):
    """Bind the minibatch and controller state for differentiation.

    Args:
        bc_params: Frozen behavioral-cloning parameter tree.
        config: Mutable training and network configuration.
        controller_state: Current adaptive-constraint controller state.
        cost_advantages_TM: Time-major constraint-cost advantages for one minibatch.
        gae_TM: Time-major reward advantages for one minibatch.
        init_hidden_state_LMW_: Initial recurrent carry for the minibatch actor lanes.
        targets_TM: Time-major critic targets for one minibatch.
        train_state: Current actor parameters, optimizer state, and apply function.
        traj_batch_TM_: Time-major rollout fields selected for one minibatch.

    Returns:
        A parameter-only loss function with the existing auxiliary metrics.
    """

    # Capture the rollout arrays without adding a JAX transformation.
    def _loss_fn(params):
        """Evaluate the differentiable HDR objective for one parameter tree.

        Args:
            params: Actor parameter tree being differentiated.

        Returns:
            Total loss and the six auxiliary loss metrics.
        """
        # Replay the actor and frozen partner before combining their loss terms.
        actor_mask_TM, critic_mask_TM, value_TM, pi_TMA_, log_prob_TM = (
            evaluate_actor_policy(
                init_hidden_state_LMW_, params, train_state, traj_batch_TM_
            )
        )
        bc_kl_loss_TM = compute_frozen_policy_kl(
            bc_params, init_hidden_state_LMW_, pi_TMA_, train_state, traj_batch_TM_
        )

        # Compute the PPO terms from the policy and the rollout advantages.
        value_loss = compute_value_loss(
            config, critic_mask_TM, targets_TM, traj_batch_TM_, value_TM
        )
        ratio_TM, actor_loss = compute_actor_loss(
            actor_mask_TM,
            config,
            controller_state,
            cost_advantages_TM,
            gae_TM,
            log_prob_TM,
            traj_batch_TM_,
        )

        # Mix the objective terms before collecting the existing diagnostic tuple.
        entropy, bc_kl_loss, total_loss = combine_policy_losses(
            actor_loss,
            actor_mask_TM,
            bc_kl_loss_TM,
            config,
            pi_TMA_,
            value_loss,
        )
        clip_frac = (
            actor_mask_TM * (jnp.abs(ratio_TM - 1) > config["CLIP_EPS"])
        ).sum() / actor_mask_TM.sum()
        ratio = ratio_TM.mean()

        return (
            total_loss,
            (value_loss, actor_loss, entropy, clip_frac, ratio, bc_kl_loss),
        )

    return _loss_fn


def build_minibatch_update(bc_params, config, controller_state):
    """Bind the frozen policy and controller for minibatch updates.

    Args:
        bc_params: Frozen behavioral-cloning parameter tree.
        config: Mutable training and network configuration.
        controller_state: Current adaptive-constraint controller state.

    Returns:
        The existing train-state and loss scan body.
    """

    # Keep the gradient calculation inside the minibatch scan body.
    def _update_minbatch(train_state, batch_info):
        """Apply one minibatch gradient update.

        Args:
            train_state: Current actor parameters, optimizer state, and apply function.
            batch_info: Initial carry, trajectory, reward/cost advantages, and value targets.

        Returns:
            Updated train state and the loss with its auxiliary values.
        """
        # Unpack the shuffled batch before differentiating the bound objective.
        (
            init_hidden_state_LMW_,
            traj_batch_TM_,
            gae_TM,
            cost_advantages_TM,
            targets_TM,
        ) = batch_info
        _loss_fn = build_loss_function(
            bc_params,
            config,
            controller_state,
            cost_advantages_TM,
            gae_TM,
            init_hidden_state_LMW_,
            targets_TM,
            train_state,
            traj_batch_TM_,
        )
        grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
        total_loss, grads = grad_fn(train_state.params)
        train_state = train_state.apply_gradients(grads=grads)

        return (train_state, total_loss)

    return _update_minbatch


def build_epoch_update(bc_params, config, controller_state):
    """Bind the configuration and controller for each optimization epoch.

    Args:
        bc_params: Frozen behavioral-cloning parameter tree.
        config: Mutable training and network configuration.
        controller_state: Current adaptive-constraint controller state.

    Returns:
        An epoch scan body returning the updated epoch state and losses.
    """

    # Build each minibatch callback within the original epoch boundary.
    def _update_epoch(update_state, unused):
        """Shuffle actor lanes and scan the configured minibatches.

        Args:
            update_state: Original optimization or inner-loop carry tuple.
            unused: Unused scan input retained in the callback signature.

        Returns:
            Updated epoch state and stacked minibatch losses.
        """
        # Split the epoch key once before permuting the existing actor axis.
        _update_minbatch = build_minibatch_update(bc_params, config, controller_state)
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
        batch = (
            init_hidden_state_LBW_,
            traj_batch_TB_,
            gae_TB,
            cost_advantages_TB,
            targets_TB,
        )
        permutation = jax.random.permutation(_rng, config["NUM_ACTORS"])
        shuffled_batch = jax.tree.map(lambda x: jnp.take(x, permutation, axis=1), batch)
        minibatches = jax.tree.map(
            lambda x: jnp.swapaxes(
                jnp.reshape(
                    x, [x.shape[0], config["NUM_MINIBATCHES"], -1] + list(x.shape[2:])
                ),
                1,
                0,
            ),
            shuffled_batch,
        )
        train_state, total_loss = jax.lax.scan(
            _update_minbatch, train_state, minibatches
        )
        update_state = (
            train_state,
            init_hidden_state_LBW_,
            traj_batch_TB_,
            gae_TB,
            cost_advantages_TB,
            targets_TB,
            rng,
        )

        return (update_state, total_loss)

    return _update_epoch


def log_update_metrics(
    constraint_metrics,
    loss_info,
    process_id,
    traj_batch_TB_,
    update_steps,
):
    """Report rollout and averaged optimization metrics to the host.

    Args:
        constraint_metrics: Metrics emitted by the adaptive controller update.
        loss_info: Stacked epoch and minibatch loss outputs.
        process_id: Device index used for metric names.
        traj_batch_TB_: Time-major rollout fields for all actors.
        update_steps: Current inner-update count.

    Returns:
        None.
    """
    # Reduce the final rollout metrics and then attach the averaged loss fields.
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
        "bc_kl_loss": loss_info[1][5],
    }
    jax.experimental.io_callback(
        log_global_metrics,
        None,
        metric,
        update_steps,
        metric_TB_["env_reward"].mean(),
        process_id,
    )


def compute_rollout_advantages(config, env, runner, traj_batch_TB_):
    """Compute bootstrapped reward and cost advantages.

    Args:
        config: Mutable training and network configuration.
        env: Wrapped batched-training environment.
        runner: Policy, game and recurrent states at the end of the rollout.
        traj_batch_TB_: Time-major rollout fields for all actors.

    Returns:
        Value targets, reward advantages, and cost advantages.
    """
    # Bootstrap reward values before applying the existing cost-advantage calculation.
    (
        train_state,
        last_env_state_E_,
        _,
        last_obs_EO_,
        last_done_B,
        last_hidden_state_LBW_,
    ) = runner[:6]
    targets_TB = compute_targets(
        config,
        env,
        train_state,
        last_env_state_E_,
        last_obs_EO_,
        last_done_B,
        last_hidden_state_LBW_,
        traj_batch_TB_,
    )
    gae_TB = targets_TB - traj_batch_TB_.value
    cost_advantages_TB = compute_training_cost_advantages(
        traj_batch_TB_.info,
        traj_batch_TB_.done,
        gae_TB,
        config,
        gamma=config["GAMMA"],
        gae_lambda=config["GAE_LAMBDA"],
    )

    return (targets_TB, gae_TB, cost_advantages_TB)


def update_policy_epochs(
    bc_params,
    config,
    controller_state,
    cost_advantages_TB,
    gae_TB,
    init_hidden_state_LBW_,
    rng,
    targets_TB,
    train_state,
    traj_batch_TB_,
):
    """Scan all optimization epochs for a collected rollout.

    Args:
        bc_params: Frozen behavioral-cloning parameter tree.
        config: Mutable training and network configuration.
        controller_state: Current adaptive-constraint controller state.
        cost_advantages_TB: Time-major constraint-cost advantages for the rollout.
        gae_TB: Time-major reward advantages for the rollout.
        init_hidden_state_LBW_: Initial recurrent carry for all rollout actor lanes.
        rng: JAX random key at the current phase boundary.
        targets_TB: Time-major critic targets for the rollout.
        train_state: Current actor parameters, optimizer state, and apply function.
        traj_batch_TB_: Time-major rollout fields for all actors.

    Returns:
        Updated epoch state, stacked losses, and its train state.
    """
    # Only the model inputs and targets need to be shuffled for each epoch.
    _update_epoch = build_epoch_update(bc_params, config, controller_state)
    update_state = (
        train_state,
        init_hidden_state_LBW_,
        traj_batch_TB_._replace(info=None),
        gae_TB,
        cost_advantages_TB,
        targets_TB,
        rng,
    )
    update_state, loss_info = jax.lax.scan(
        _update_epoch, update_state, None, config["UPDATE_EPOCHS"]
    )
    train_state = update_state[0]

    return (update_state, loss_info, train_state)


def build_update_step(collect_turn, bc_params, config, env, process_id):
    """Bind the environment and frozen policy for one rollout update.

    Args:
        collect_turn: Bound rollout function for the selected training mode.
        bc_params: Frozen behavioral-cloning parameter tree.
        config: Mutable training and network configuration.
        env: Wrapped batched-training environment.
        process_id: Device index used for metric names.

    Returns:
        The update scan body with its original runner-state result.
    """

    # Create the rollout callback inside each update as before.
    def _update_step(update_runner_state, unused):
        """Collect a rollout, update the controller, and optimize the actor.

        Args:
            update_runner_state: Runner-state tuple paired with its update count.
            unused: Unused scan input retained in the callback signature.

        Returns:
            Updated runner state and step count, followed by the unused scan output.
        """
        # Save the initial carry before collecting transitions for this update.
        runner_state, update_steps = update_runner_state
        init_hidden_state_LBW_ = runner_state[-3]
        runner_state, traj_batch_TB_ = jax.lax.scan(
            collect_turn, runner_state, None, config["NUM_STEPS"]
        )
        train_state = runner_state[0]
        controller_state, rng = runner_state[-2:]

        # Update feedback from this rollout before computing its advantage targets.
        controller_state, constraint_metrics = update_adaptive_constraints_from_rollout(
            controller_state, traj_batch_TB_.info, traj_batch_TB_.done, config
        )
        targets_TB, gae_TB, cost_advantages_TB = compute_rollout_advantages(
            config, env, runner_state, traj_batch_TB_
        )

        # Reuse the saved initial carry across all optimization epochs.
        update_state, loss_info, train_state = update_policy_epochs(
            bc_params,
            config,
            controller_state,
            cost_advantages_TB,
            gae_TB,
            init_hidden_state_LBW_,
            rng,
            targets_TB,
            train_state,
            traj_batch_TB_,
        )
        log_update_metrics(
            constraint_metrics, loss_info, process_id, traj_batch_TB_, update_steps
        )
        # The rollout owns the finished games and recurrent state. Only the
        # policy, controller and random stream change during optimization.
        runner_state = (
            train_state,
            *runner_state[1:6],
            controller_state,
            update_state[-1],
        )
        return (runner_state, update_steps + 1), None

    return _update_step


def build_update_agents(bc_params, config, env, runtime):
    """Build the original JIT-compiled inner training operation.

    Args:
        bc_params: Frozen behavioral-cloning parameter tree.
        config: Mutable training and network configuration.
        env: Wrapped batched-training environment.
        runtime: Selected-action tracker for explicit HSM training.

    Returns:
        The JIT-compiled update function.
    """
    # Bind the real game step before compiling this device's update scan.
    collect_turn = build_environment_step(config, env, runtime)

    def update_agents(update_state, process_id, count):
        """Scan the configured inner updates for one device.

        Args:
            update_state: Original optimization or inner-loop carry tuple.
            process_id: Device index used for metric names.
            count: Static number of updates before the host checks for a stop.

        Returns:
            The final runner state and update count.
        """
        # Bind this device identifier before scanning the original update body.
        _update_step = build_update_step(
            collect_turn, bc_params, config, env, process_id
        )
        update_state, _ = jax.lax.scan(_update_step, update_state, None, count)

        return update_state

    return update_agents

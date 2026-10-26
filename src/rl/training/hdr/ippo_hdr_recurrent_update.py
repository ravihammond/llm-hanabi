"""Legacy recurrent HDR PPO and frozen-policy update phases."""

import jax
import jax.numpy as jnp
from rl.training.hdr.ippo_hdr_recurrent_rollout import bootstrap_advantages, build_environment_step
from rl.training.hdr.ippo_hdr_recurrent_logging import build_metric_logger, checkpoint_policies


def compute_value_loss(config, targets, traj_batch, value):
    """Compute the clipped critic loss for a recurrent minibatch.

    Args:
        config: Mutable training and network configuration.
        targets: Critic regression targets.
        traj_batch: Time-major recurrent rollout fields.
        value: Current critic predictions.

    Returns:
        The scalar value loss.
    """
    # Average the larger of clipped and unclipped squared errors.
    value_pred_clipped = traj_batch.value + (value - traj_batch.value).clip(
        -config.clip_eps, config.clip_eps
    )
    value_losses = jnp.square(value - targets)
    value_losses_clipped = jnp.square(value_pred_clipped - targets)
    value_loss = 0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()

    return value_loss


def compute_actor_loss(config, gae, log_prob, traj_batch):
    """Compute the normalized and clipped actor objective.

    Args:
        config: Mutable training and network configuration.
        gae: Minibatch generalized advantages.
        log_prob: Current log probabilities of sampled actions.
        traj_batch: Time-major recurrent rollout fields.

    Returns:
        Log ratios, probability ratios, and scalar actor loss.
    """
    # Normalize advantages before applying the original PPO clipping expression.
    logratio = log_prob - traj_batch.log_prob
    ratio = jnp.exp(logratio)
    gae = (gae - gae.mean()) / (gae.std() + 1e-08)
    loss_actor1 = ratio * gae
    loss_actor2 = jnp.clip(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps) * gae
    loss_actor = -jnp.minimum(loss_actor1, loss_actor2)
    loss_actor = loss_actor.mean()

    return (logratio, ratio, loss_actor)


def build_loss_function(behavioral_cloning_params, config, network):
    """Bind the frozen policy and configuration for differentiation.

    Args:
        behavioral_cloning_params: Frozen behavioral-cloning parameter tree.
        config: Mutable training and network configuration.
        network: The initialized actor-critic module.

    Returns:
        The original loss callback with auxiliary metrics.
    """

    # Reuse the same network instance for trainable and frozen policy evaluation.
    def _loss_fn(params, init_hstate, traj_batch, gae, targets):
        """Evaluate recurrent PPO loss with frozen-policy KL regularization.

        Args:
            params: Actor-critic parameter tree.
            init_hstate: Initial recurrent carry for the selected actor lanes.
            traj_batch: Time-major recurrent rollout fields.
            gae: Minibatch generalized advantages.
            targets: Critic regression targets.

        Returns:
            The total loss and seven auxiliary loss metrics.
        """
        # Replay the recurrent sequence from its initial carry before comparing policies.
        ac_ins = (traj_batch.obs, traj_batch.done, traj_batch.avail_actions)
        _, pi, value = network.apply(params, init_hstate, ac_ins)
        log_prob = pi.log_prob(traj_batch.action)

        # Preserve the separate clipped value and actor objectives.
        value_loss = compute_value_loss(config, targets, traj_batch, value)
        logratio, ratio, loss_actor = compute_actor_loss(config, gae, log_prob, traj_batch)
        entropy = pi.entropy().mean()
        approx_kl = (ratio - 1 - logratio).mean()
        clip_frac = jnp.mean(jnp.abs(ratio - 1) > config.clip_eps)

        # Apply the frozen-policy KL weight after the unchanged PPO terms.
        _, pi_bc, _ = network.apply(behavioral_cloning_params, init_hstate, ac_ins)
        pi_bc_kl_term = pi_bc.kl_divergence(pi).mean()
        ippo_loss = (loss_actor + config.vf_coef * value_loss - config.ent_coef * entropy) * (
            1.0 - config.bc_policy_kl_weight
        )
        regularization_loss = config.bc_policy_kl_weight * pi_bc_kl_term
        total_loss = ippo_loss + regularization_loss

        return (
            total_loss,
            (value_loss, loss_actor, entropy, ratio, approx_kl, clip_frac, pi_bc_kl_term),
        )

    return _loss_fn


def build_minibatch_update(behavioral_cloning_params, config, network):
    """Bind a recurrent minibatch gradient update.

    Args:
        behavioral_cloning_params: Frozen behavioral-cloning parameter tree.
        config: Mutable training and network configuration.
        network: The initialized actor-critic module.

    Returns:
        The train-state and loss scan callback.
    """

    # Create the loss function inside the original minibatch boundary.
    def _update_minbatch(train_state, batch_info):
        """Differentiate and apply one recurrent minibatch update.

        Args:
            train_state: Current parameters, optimizer state, and apply function.
            batch_info: Initial carry, trajectory, advantages, and targets.

        Returns:
            The updated train state and loss with auxiliary metrics.
        """
        # Keep value_and_grad and apply_gradients in their established order.
        init_hstate, traj_batch, advantages, targets = batch_info
        _loss_fn = build_loss_function(behavioral_cloning_params, config, network)
        grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
        total_loss, grads = grad_fn(
            train_state.params, init_hstate, traj_batch, advantages, targets
        )
        train_state = train_state.apply_gradients(grads=grads)

        return (train_state, total_loss)

    return _update_minbatch


def build_epoch_update(behavioral_cloning_params, config, network):
    """Bind the recurrent minibatch scan for one optimization epoch.

    Args:
        behavioral_cloning_params: Frozen behavioral-cloning parameter tree.
        config: Mutable training and network configuration.
        network: The initialized actor-critic module.

    Returns:
        The original epoch scan callback.
    """

    # Shuffle actor lanes while retaining the full recurrent time dimension.
    def _update_epoch(update_state, _):
        """Shuffle the actor axis and scan optimization minibatches.

        Args:
            update_state: Train state, initial carry, trajectory, advantages, targets, and key.
            _: Unused scan input retained in the callback signature.

        Returns:
            Updated epoch state and stacked minibatch loss outputs.
        """
        # Use a single permutation for carries, trajectories, advantages, and targets.
        _update_minbatch = build_minibatch_update(behavioral_cloning_params, config, network)
        train_state, init_hstate, traj_batch, advantages, targets, rng = update_state
        rng, _rng = jax.random.split(rng)
        batch = (init_hstate, traj_batch, advantages.squeeze(), targets.squeeze())
        permutation = jax.random.permutation(_rng, config.num_actors)
        shuffled_batch = jax.tree.map(lambda x: jnp.take(x, permutation, axis=1), batch)
        minibatches = jax.tree.map(
            lambda x: jnp.swapaxes(
                jnp.reshape(x, [x.shape[0], config.num_minibatches, -1] + list(x.shape[2:])), 1, 0
            ),
            shuffled_batch,
        )
        train_state, total_loss = jax.lax.scan(_update_minbatch, train_state, minibatches)
        update_state = (train_state, init_hstate, traj_batch, advantages, targets, rng)

        return (update_state, total_loss)

    return _update_epoch


def optimize_rollout(
    advantages,
    behavioral_cloning_params,
    config,
    greedy_metrics,
    init_hstate,
    network,
    rng,
    targets,
    train_state,
    traj_batch,
    update_steps,
):
    """Scan optimization epochs and assemble the original metrics.

    Args:
        advantages: Time-major rollout advantages.
        behavioral_cloning_params: Frozen behavioral-cloning parameter tree.
        config: Mutable training and network configuration.
        greedy_metrics: Summary statistics from the greedy evaluation.
        init_hstate: Initial recurrent carry for the selected actor lanes.
        network: The initialized actor-critic module.
        rng: JAX random key at the current phase boundary.
        targets: Critic regression targets.
        train_state: Current parameters, optimizer state, and apply function.
        traj_batch: Time-major recurrent rollout fields.
        update_steps: Current update index.

    Returns:
        Updated train state, metric dictionary, and resulting RNG key.
    """
    # Record the first ratio before averaging loss outputs across epochs and minibatches.
    _update_epoch = build_epoch_update(behavioral_cloning_params, config, network)
    update_state = (train_state, init_hstate, traj_batch, advantages, targets, rng)
    update_state, loss_info = jax.lax.scan(_update_epoch, update_state, None, config.update_epochs)
    train_state = update_state[0]
    metric = traj_batch.info

    # Read the first ratio before reducing the epoch and minibatch dimensions.
    ratio_0 = loss_info[1][3].at[0, 0].get().mean()
    loss_info = jax.tree_util.tree_map(lambda x: x.mean(), loss_info)
    metric["loss"] = {
        "total_loss": loss_info[0],
        "value_loss": loss_info[1][0],
        "actor_loss": loss_info[1][1],
        "entropy": loss_info[1][2],
        "ratio": loss_info[1][3],
        "ratio_0": ratio_0,
        "approx_kl": loss_info[1][4],
        "clip_frac": loss_info[1][5],
        "human_policy_kl": loss_info[1][6],
    }
    metric["greedy_metrics"] = greedy_metrics
    metric["update_steps"] = update_steps
    rng = update_state[-1]

    return (train_state, metric, rng)


def build_update_step(
    Transition,
    batchify,
    behavioral_cloning_params,
    config,
    env,
    get_greedy_metrics,
    network,
    train_start_time,
    unbatchify,
):
    """Bind one rollout, checkpoint, and optimization update.

    Args:
        Transition: The original rollout record class.
        batchify: The original agent-dictionary stacking function.
        behavioral_cloning_params: Frozen behavioral-cloning parameter tree.
        config: Mutable training and network configuration.
        env: Wrapped batched-training environment.
        get_greedy_metrics: The callback that retains the enclosing training key binding.
        network: The initialized actor-critic module.
        train_start_time: Shared single-element list storing the first callback time.
        unbatchify: The original actor-array unpacking function.

    Returns:
        The recurrent update scan callback.
    """

    # Keep greedy evaluation and checkpoint callbacks before gradient updates.
    def _update_step(update_runner_state, _):
        """Collect a rollout, evaluate greedily, and update the recurrent policy.

        Args:
            update_runner_state: Runner state paired with update count and best greedy score.
            _: Unused scan input retained in the callback signature.

        Returns:
            Updated runner and score state, followed by the unused scan output.
        """
        # Save the rollout initial carry before scanning the environment.
        runner_state, (update_steps, best_greedy_score) = update_runner_state
        init_hstate = runner_state[-2]
        _env_step = build_environment_step(Transition, batchify, config, env, network, unbatchify)
        runner_state, traj_batch = jax.lax.scan(_env_step, runner_state, None, config.num_steps)
        train_state, env_state, last_obs, last_done, hstate, rng, advantages, targets = (
            bootstrap_advantages(batchify, config, env, network, runner_state, traj_batch)
        )
        rng, _rng = jax.random.split(rng)
        greedy_metrics = get_greedy_metrics(_rng, train_state)

        # Checkpoint the evaluated policy before applying this rollout gradient updates.
        checkpoint_policies(best_greedy_score, config, greedy_metrics, train_state)
        train_state, metric, rng = optimize_rollout(
            advantages,
            behavioral_cloning_params,
            config,
            greedy_metrics,
            init_hstate,
            network,
            rng,
            targets,
            train_state,
            traj_batch,
            update_steps,
        )
        callback = build_metric_logger(config, train_start_time)
        jax.experimental.io_callback(callback, None, metric)
        update_steps = update_steps + 1
        new_best_greedy_score = jnp.maximum(best_greedy_score, greedy_metrics["mean"])
        runner_state = (train_state, env_state, last_obs, last_done, hstate, rng)

        return ((runner_state, (update_steps, new_best_greedy_score)), None)

    return _update_step

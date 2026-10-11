"""Legacy HDR host evaluation and checkpoint logging."""

import jax
import jax.numpy as jnp
import wandb
import time
from rl.game.game_seed import keys_from_game_seed_range
from rl.models.checkpoint_storage import save_model_checkpoint
from rl.evaluation.cross_play import get_cross_play_scores
from rl.evaluation.evaluation_plots import plot_xp_matrix, generate_action_plots


def build_evaluation_logger(actor_critic_params, config, dict_to_log, update_steps):
    """Bind shared evaluation outputs for this outer training update.

    Args:
        actor_critic_params: Actor parameters supplied for this device or evaluation roster.
        config: Mutable training and network configuration.
        dict_to_log: Shared dictionary receiving outer-update tracking metrics.
        update_steps: Current inner-update count.

    Returns:
        A callable logging one convention-specific evaluation.
    """
    # Share the same result dictionary across convention and unrestricted evaluations.
    def log_eval_policy_metrics(rng, conv_idx, conv_str_repr):
        """Evaluate one convention selection and record its host metrics.

        Args:
            rng: JAX random key at the current phase boundary.
            conv_idx: Convention index, or minus one for unrestricted evaluation.
            conv_str_repr: Convention label used in tracking keys.

        Returns:
            None.
        """
        # Run cross-play before recording the original score, knowledge, and action plots.
        before_xp = time.time()
        (
            sp_scores,
            xp_scores,
            sp_play_card_knowledge,
            xp_play_card_knowledge,
            sp_action_matrices,
            xp_action_matrices,
            sp_convention_metrics,
            xp_convention_metrics,
            _,
        ) = get_cross_play_scores(rng, actor_critic_params, conv_idx, config)
        avg_sp_score, avg_xp_score = (sp_scores.mean(), xp_scores.mean())
        min_sp_score, max_sp_score = (sp_scores.min(), sp_scores.max())
        print(f"{conv_str_repr} Time for XP:", time.time() - before_xp)


        # Store unrestricted score and action plots separately from convention metrics.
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
                    dict_to_log[f"{process_id}_eval/{play_card_knowledge_names[j]}"] = (
                        sp_play_card_knowledge[j][process_id]
                    )
            for process_id in range(config["NUM_GPUS"]):
                fig = generate_action_plots(sp_action_matrices[process_id], process_id)
                wandb.log({f"{process_id}_eval/ActionMatrix/SP_{process_id}": fig})
            fig = plot_xp_matrix(sp_scores, xp_scores)
            wandb.log({f"{conv_str_repr}/XP_Matrix": fig})
        else:
            for process_id in range(config["NUM_GPUS"]):
                dict_to_log[f"{conv_str_repr}/{process_id}_eval/FracConventionApplies"] = (
                    sp_convention_metrics[0][process_id]
                )
                dict_to_log[f"{conv_str_repr}/{process_id}_eval/FracConventionPlayed"] = (
                    sp_convention_metrics[1][process_id]
                )
                dict_to_log[f"{conv_str_repr}/{process_id}_eval/FracConventionBroken"] = (
                    sp_convention_metrics[2][process_id]
                )
                dict_to_log[f"{conv_str_repr}/{process_id}_eval/CumConventionActionTaken"] = (
                    sp_convention_metrics[3][process_id]
                )

    return log_eval_policy_metrics


def log_cross_play(actor_critic_params, config, dict_to_log, rng, update_steps):
    """Log configured convention evaluations and unrestricted cross-play.

    Args:
        actor_critic_params: Actor parameters supplied for this device or evaluation roster.
        config: Mutable training and network configuration.
        dict_to_log: Shared dictionary receiving outer-update tracking metrics.
        rng: JAX random key at the current phase boundary.
        update_steps: Current inner-update count.

    Returns:
        The RNG key after the same evaluation splits.
    """
    # Skip all evaluation work when logging is disabled; otherwise preserve convention order.
    if config["XP_LOGGING"]:
        log_eval_policy_metrics = build_evaluation_logger(
            actor_critic_params, config, dict_to_log, update_steps
        )
        if config.get("VERIFIER_TYPE") != "h-group":
            for conv_idx, conv_str_repr in enumerate(config["CONVENTIONS_STR"]):
                rng, _rng = jax.random.split(rng)
                log_eval_policy_metrics(_rng, conv_idx, conv_str_repr)
        rng, _rng = jax.random.split(rng)
        log_eval_policy_metrics(_rng, -1, "All")

    return rng


def save_training_checkpoints(config, i, run_name, train_states, wandb_run_name):
    """Save the configured outer-update checkpoints.

    Args:
        config: Mutable training and network configuration.
        i: Zero-based outer-update index.
        run_name: Checkpoint filename prefix.
        train_states: Train states transferred together to the first device.
        wandb_run_name: External run label used for checkpoint integration.

    Returns:
        None.
    """
    # Keep the final-update checkpoint even when intermediate checkpoints are disabled.
    if config["CHECKPOINTS"] == False and i != config["NUM_OUTER_UPDATES"] - 1:
        pass
    else:
        print("Save ActorCritic Weights")
        list_train_states = [
            jax.tree.map(lambda x: x[j], train_states) for j in range(config["NUM_GPUS"])
        ]
        for process_id, train_state in enumerate(list_train_states):
            save_model_checkpoint(train_state, run_name, wandb_run_name, process_id, config)


def run_outer_updates(
    config, last_call_time, pmapped_update, rng, run_name, update_states, wandb_run_name
):
    """Run host-controlled update, evaluation, and checkpoint phases.

    Args:
        config: Mutable training and network configuration.
        last_call_time: Wall-clock time recorded after the previous outer update.
        pmapped_update: Existing device-mapped inner update callable.
        rng: JAX random key at the current phase boundary.
        run_name: Checkpoint filename prefix.
        update_states: Per-device runner states and update counts.
        wandb_run_name: External run label used for checkpoint integration.

    Returns:
        The final per-device update states.
    """
    # Synchronize each update before transferring its parameters for host-side reporting.

    # Keep evaluation and checkpoint side effects in the original outer-loop order.
    for i in range(config["NUM_OUTER_UPDATES"]):
        print("\n")
        print("Outer Update Step:", i + 1)
        before_update = time.time()
        if not config["DEBUG"]:
            update_states = pmapped_update(update_states, jnp.arange(config["NUM_GPUS"]))
        jax.block_until_ready(update_states)
        now = time.time()
        print("Time for Update:", now - before_update)
        update_states_one_gpu = jax.tree.map(
            lambda x: jax.device_put(x, jax.devices()[0]), update_states
        )
        train_states = update_states_one_gpu[0][0]
        actor_critic_params = [
            jax.tree.map(lambda x: x[j], train_states).params for j in range(config["NUM_GPUS"])
        ]
        update_steps = update_states_one_gpu[1][0]
        dict_to_log = {}
        rng = log_cross_play(actor_critic_params, config, dict_to_log, rng, update_steps)
        save_training_checkpoints(config, i, run_name, train_states, wandb_run_name)
        elapsed = now - last_call_time
        if i >= 2:
            remaining = elapsed * (config["NUM_OUTER_UPDATES"] - i + 1) / 3600
        else:
            remaining = 0
        dict_to_log["Time remaining in hours"] = remaining
        last_call_time = time.time()
        wandb.log(dict_to_log)

    return update_states


def build_training_loop(
    _get_init_update_state,
    actor_critic_params_stacked,
    config,
    run_name,
    update_agents,
    wandb_run_name,
):
    """Bind initialized parameters and callbacks for the host training loop.

    Args:
        _get_init_update_state: Existing per-device initialization callback.
        actor_critic_params_stacked: Actor parameter trees stacked along the device axis.
        config: Mutable training and network configuration.
        run_name: Checkpoint filename prefix.
        update_agents: Existing JIT-compiled per-device inner update callable.
        wandb_run_name: External run label used for checkpoint integration.

    Returns:
        The existing RNG-to-training-result callable.
    """
    # Retain the original pmap boundaries while moving host orchestration out of the command.
    def train(rng):
        """Initialize device states and execute the configured outer updates.

        Args:
            rng: JAX random key at the current phase boundary.

        Returns:
            A dictionary containing the final update states.
        """
        # Split initialization keys before constructing the two original device mappings.
        rng, _rng = jax.random.split(rng)
        _rng = jax.random.split(_rng, config["NUM_GPUS"])
        # Select game identities on the host, outside the compiled initializer.
        game_keys = keys_from_game_seed_range(config["SEED"], config["NUM_ENVS"])
        device_game_keys = jnp.broadcast_to(
            game_keys, (config["NUM_GPUS"], config["NUM_ENVS"])
        )
        update_states = jax.pmap(_get_init_update_state, axis_name="devices")(
            _rng, actor_critic_params_stacked, device_game_keys
        )
        pmapped_update = jax.pmap(update_agents, axis_name="devices")
        wandb.log({"Avg SP": 0, "Min SP": 0, "Max SP": 0, "Avg XP": 0, "UpdateStep": 0})
        last_call_time = time.time()
        print("Number of GPUs: ", config["NUM_GPUS"])
        print("Visible CUDA devices:", jax.devices())
        print("Number of outer updates: ", config["NUM_OUTER_UPDATES"])
        update_states = run_outer_updates(
            config, last_call_time, pmapped_update, rng, run_name, update_states, wandb_run_name
        )

        return {"update_states": update_states}

    return train

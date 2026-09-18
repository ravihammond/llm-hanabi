"""Legacy recurrent HDR host evaluation and checkpoint logging."""

import jax
import wandb
import os
import glob
import time
from jaxmarl.wrappers.baselines import save_params
from omegaconf import OmegaConf


def build_best_policy_saver(config):
    """Bind the original best-policy checkpoint callback.

    Args:
        config: Mutable training and network configuration.

    Returns:
        The host callback for replacing the best checkpoint pair.
    """

    # Preserve filename construction, deletion order, and serialization calls.
    def save_best_policy(best_score, current_score, params):
        """Replace the best checkpoint when the greedy score improves.

        Args:
            best_score: Previous best greedy score.
            current_score: Greedy score for the checkpoint being considered.
            params: Actor-critic parameter tree.

        Returns:
            None.
        """
        # Retain the existing paired-file deletion behavior and its possible failures.
        if config.save_path is None or best_score >= current_score:
            return
        delete_path_pattern = os.path.join(
            config.save_path,
            f"seed{config.seed}_score{best_score:.3f}_hrkl{config.bc_policy_kl_weight}_{config.num_players}p.*",
        )
        old_file = glob.glob(delete_path_pattern)

        if old_file:
            os.remove(old_file[0])
            os.remove(old_file[1])
        score = current_score
        os.makedirs(config.save_path, exist_ok=True)
        save_path_params = os.path.join(
            config.save_path,
            f"seed{config.seed}_score{score:.3f}_hrkl{config.bc_policy_kl_weight}_{config.num_players}p.safetensors",
        )
        save_params(params, save_path_params)
        save_path_config = os.path.join(
            config.save_path,
            f"seed{config.seed}_score{score:.3f}_hrkl{config.bc_policy_kl_weight}_{config.num_players}p.yaml",
        )
        OmegaConf.save(OmegaConf.create(config.to_dict()), save_path_config)

    return save_best_policy


def build_last_policy_saver(config):
    """Bind the original recent-policy checkpoint callback.

    Args:
        config: Mutable training and network configuration.

    Returns:
        The host callback for replacing the recent checkpoint pair.
    """

    # Keep the save-last configuration guard inside the callback.
    def save_last_policy(current_score, params):
        """Replace the recent checkpoint when configured.

        Args:
            current_score: Greedy score for the checkpoint being considered.
            params: Actor-critic parameter tree.

        Returns:
            None.
        """
        # Retain the existing paired-file deletion behavior and its possible failures.
        if (
            config.save_path is None
            or "save_last_policy" not in config
            or (not config.save_last_policy)
        ):
            return
        delete_path_pattern = os.path.join(
            config.save_path,
            f"recent_seed{config.seed}_score*_hrkl{config.bc_policy_kl_weight}_{config.num_players}p.*",
        )
        old_file = glob.glob(delete_path_pattern)

        if old_file:
            os.remove(old_file[0])
            os.remove(old_file[1])
        score = current_score
        os.makedirs(config.save_path, exist_ok=True)
        save_path_params = os.path.join(
            config.save_path,
            f"recent_seed{config.seed}_score{score:.3f}_hrkl{config.bc_policy_kl_weight}_{config.num_players}p.safetensors",
        )
        save_params(params, save_path_params)
        save_path_config = os.path.join(
            config.save_path,
            f"recent_seed{config.seed}_score{score:.3f}_hrkl{config.bc_policy_kl_weight}_{config.num_players}p.yaml",
        )
        OmegaConf.save(OmegaConf.create(config.to_dict()), save_path_config)

    return save_last_policy


def build_metric_logger(config, train_start_time):
    """Bind the shared training start time for host metric logging.

    Args:
        config: Mutable training and network configuration.
        train_start_time: Shared single-element list storing the first callback time.

    Returns:
        The original host metric callback.
    """

    # Share the mutable start-time list across updates.
    def callback(metric):
        """Log return, optimization, greedy, and elapsed-time metrics.

        Args:
            metric: Rollout, optimization, evaluation, and update-count metrics.

        Returns:
            None.
        """
        # Initialize timing on the first callback and estimate remaining time from update count.
        if train_start_time[0] is None:
            train_start_time[0] = time.time()
        elapsed = time.time() - train_start_time[0]
        current_update = int(metric["update_steps"])
        time_per_update = elapsed / max(current_update, 1)
        time_remaining = (config.num_updates - current_update) * time_per_update
        wandb.log(
            {
                "returns": metric["returned_episode_returns"][-1, :].mean(),
                "env_step": current_update * config.num_envs * config.num_steps,
                **metric["loss"],
                "greedy_metrics": metric["greedy_metrics"],
                "time_elapsed_hours": elapsed / 3600,
                "time_remaining_hours": time_remaining / 3600,
            }
        )

    return callback


def checkpoint_policies(best_greedy_score, config, greedy_metrics, train_state):
    """Invoke best and recent policy checkpoint callbacks in order.

    Args:
        best_greedy_score: Best greedy score recorded before this update.
        config: Mutable training and network configuration.
        greedy_metrics: Summary statistics from the greedy evaluation.
        train_state: Current parameters, optimizer state, and apply function.

    Returns:
        None.
    """
    # Save the pre-update policy parameters through the original IO callback boundaries.
    save_best_policy = build_best_policy_saver(config)
    jax.experimental.io_callback(
        save_best_policy, None, best_greedy_score, greedy_metrics["mean"], train_state.params
    )
    save_last_policy = build_last_policy_saver(config)
    jax.experimental.io_callback(save_last_policy, None, greedy_metrics["mean"], train_state.params)

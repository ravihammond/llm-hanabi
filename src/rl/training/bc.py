"""Train the retained recurrent behavior-cloning policy from saved games."""

import os
import copy
import argparse
import jax
import jax.numpy as jnp
import numpy as np
import optax
import wandb
import flax.training.train_state
import pprint
from datetime import datetime

from flax import struct
from hydra import compose, initialize
from omegaconf import OmegaConf
from tqdm import tqdm
from typing import TypedDict

from jaxmarl.wrappers.baselines import save_params
from rl.models.networks import ActorCritic
from rl.datasets.dataset import HanabiLiveGamesDataset
from rl.datasets.dataloader import HanabiLiveGamesDataloader
from rl.datasets.trajectory import make_trajectory_batcher, transform_trajectory_batch
from rl.evaluation.cross_play import get_cross_play_scores
from rl.training.configuration import normalized_training_config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _transpose(arr):
    """Exchange batch and time axes.

    Args:
        arr: Batch-major array with time on its second axis.

    Returns:
        The time-major array with all remaining axes unchanged.
    """

    # Swap only the batch and time axes so the model sees time-major inputs.
    return jnp.swapaxes(arr, 0, 1)


class TrainState(flax.training.train_state.TrainState):
    """Optimizer state carrying the existing static dropout key field."""

    key: jax.Array = struct.field(pytree_node=False)


class Metrics(TypedDict):
    """Masked loss and action accuracies reported for one batch or epoch."""

    loss: float
    accuracy: float
    non_noop_accuracy: float


# ---------------------------------------------------------------------------
# Loss / metrics
# ---------------------------------------------------------------------------

def masked_cross_entropy_loss(logits_TBA, actions_TB, mask_TB):
    """Average action cross entropy over unmasked timesteps.

    Args:
        logits_TBA: Time-major action logits for each batch lane.
        actions_TB: Time-major integer action labels.
        mask_TB: Time-major valid-timestep weights.

    Returns:
        The masked mean loss with the existing denominator epsilon.
    """

    # Weight each action loss by its valid-timestep mask before taking the mean.
    loss = optax.softmax_cross_entropy_with_integer_labels(logits_TBA, actions_TB)
    return (loss * mask_TB).sum() / (mask_TB.sum() + 1e-8)


def compute_metrics(logits_TBA, actions_TB, mask_TB) -> Metrics:
    """Measure masked action accuracy and loss.

    Args:
        logits_TBA: Time-major action logits for each batch lane.
        actions_TB: Time-major integer action labels.
        mask_TB: Time-major valid-timestep weights.

    Returns:
        Loss, overall accuracy, and accuracy excluding NOOP labels.
    """
    preds = jnp.argmax(logits_TBA, -1)
    correct = (preds == actions_TB) * mask_TB
    accuracy = correct.sum() / (mask_TB.sum() + 1e-8)

    # The final action is NOOP; exclude its labels only from the second accuracy.
    noop_action = logits_TBA.shape[-1] - 1
    non_noop_mask = (actions_TB != noop_action) * mask_TB
    non_noop_accuracy = (correct * non_noop_mask).sum() / (non_noop_mask.sum() + 1e-8)
    return Metrics(
        loss=masked_cross_entropy_loss(logits_TBA, actions_TB, mask_TB),
        accuracy=accuracy,
        non_noop_accuracy=non_noop_accuracy,
    )


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def make_model(config):
    """Construct the retained recurrent actor-critic model.

    Args:
        config: Model configuration including the action-space width.

    Returns:
        An uninitialized ActorCritic module.
    """

    # Build the actor-critic with the configured widths and recurrent layers.
    return ActorCritic(
        action_dim=config["ACTION_DIM"],
        config=config,
    )


def get_train_state(rng, obs_shape, config, num_steps):
    """Initialize model parameters, optimizer, and dropout key.

    Args:
        rng: Key split for parameter initialization and dropout.
        obs_shape: Batch size and observation width for dummy inputs.
        config: Network and optimizer configuration.
        num_steps: Training-step count used by learning-rate annealing.

    Returns:
        The initialized optimizer state with the model apply function.
    """
    model = make_model(config)
    B, obs_dim = obs_shape  # obs_shape is (B, obs_dim) after squeezing T

    dummy_T, dummy_B = 1, B
    dummy_obs = jnp.zeros((dummy_T, dummy_B, obs_dim))
    dummy_hand = jnp.zeros((dummy_T, dummy_B, config["HAND_SIZE"] * 5 * 5))
    dummy_dones = jnp.zeros((dummy_T, dummy_B))
    dummy_avail = jnp.ones((dummy_T, dummy_B, config["ACTION_DIM"]))

    init_hidden = ActorCritic.initialize_hidden_state(
        config["RNN"], config["NUM_RNN_LAYERS"], dummy_B, config["LAYER_WIDTH"]
    )

    # Parameter initialization consumes its key before the stored dropout key.
    rng, _rng = jax.random.split(rng)
    variables = model.init(_rng, init_hidden, (dummy_obs, dummy_hand, dummy_dones, dummy_avail))
    params = variables["params"]

    if config.get("ANNEAL_LR", False):
        lr = optax.linear_schedule(
            init_value=config["LR"],
            end_value=config.get("LR_FINAL", 0.0),
            transition_steps=int(num_steps * 0.9),  # hold final LR for last 10%
        )
    else:
        lr = config["LR"]

    tx = optax.adamw(learning_rate=lr)
    rng, dropout_key = jax.random.split(rng)
    return TrainState.create(apply_fn=model.apply, params=params, tx=tx, key=dropout_key)


# ---------------------------------------------------------------------------
# Train / eval steps
# ---------------------------------------------------------------------------

@jax.jit
def train_step(state, obs_TBO, actions_TB, legal_moves_TBA, mask_TB, init_hidden, dropout_key):
    """Apply one masked behavior-cloning gradient update.

    Args:
        state: Current parameters and optimizer state.
        obs_TBO: Time-major observations.
        actions_TB: Time-major action labels.
        legal_moves_TBA: Time-major legal-action masks.
        mask_TB: Time-major valid-timestep weights.
        init_hidden: Initial recurrent carry for this trajectory batch.
        dropout_key: Key supplied to the model dropout collection.

    Returns:
        Updated training state and metrics from the pre-update logits.
    """
    def _loss_fn(params):
        """Evaluate the differentiable masked action loss.

        Args:
            params: Actor-critic parameters being differentiated.

        Returns:
            The scalar loss and auxiliary action logits.
        """

        # Apply the current parameters to this batch and return the masked objective with its metrics.
        _, logits_TBA, _ = state.apply_fn(
            {"params": params},
            init_hidden,
            (obs_TBO, jnp.zeros_like(obs_TBO[..., :1]), jnp.zeros_like(mask_TB), legal_moves_TBA),
            training=True,
            rngs={"dropout": dropout_key},
        )
        logits_TBA = logits_TBA - (1 - legal_moves_TBA) * 1e10
        return masked_cross_entropy_loss(logits_TBA, actions_TB, mask_TB), logits_TBA

    # Reuse the same forward logits for gradients and pre-update metrics.
    (loss, logits_TBA), grads = jax.value_and_grad(_loss_fn, has_aux=True)(state.params)
    new_state = state.apply_gradients(grads=grads)
    metrics = compute_metrics(logits_TBA, actions_TB, mask_TB)
    return new_state, metrics


@jax.jit
def eval_step(state, obs_TBO, actions_TB, legal_moves_TBA, mask_TB, init_hidden):
    """Measure a trajectory batch without gradients or dropout.

    Args:
        state: Parameters and model apply function to evaluate.
        obs_TBO: Time-major observations.
        actions_TB: Time-major action labels.
        legal_moves_TBA: Time-major legal-action masks.
        mask_TB: Time-major valid-timestep weights.
        init_hidden: Initial recurrent carry for this trajectory batch.

    Returns:
        Masked loss and action accuracy metrics.
    """

    # Run the held-out batch without an optimizer update and summarize its predictions.
    _, logits_TBA, _ = state.apply_fn(
        {"params": jax.lax.stop_gradient(state.params)},
        init_hidden,
        (obs_TBO, jnp.zeros_like(obs_TBO[..., :1]), jnp.zeros_like(mask_TB), legal_moves_TBA),
        training=False,
    )
    logits_TBA = logits_TBA - (1 - legal_moves_TBA) * 1e10
    return compute_metrics(logits_TBA, actions_TB, mask_TB)


# ---------------------------------------------------------------------------
# Self-play evaluation
# ---------------------------------------------------------------------------

def eval_self_play(rng, train_state, config):
    """Summarize greedy self-play scores for current parameters.

    Args:
        rng: Key passed to the existing cross-play evaluator.
        train_state: State containing the parameters to evaluate.
        config: Training configuration used to construct evaluation settings.

    Returns:
        Mean, median, extrema, and the number of perfect rollout scores.
    """
    # Evaluate the learned policy on game-legal moves with a single score pass.
    eval_config = {
        **normalized_training_config(config, plain_only=True),
        "PUBLIC_RNN": False,
        "ACTOR_FF_STREAM": False,
        "CRITIC_FF_STREAM": False,
        "NUM_GPUS": jax.device_count(),
        "GREEDY_EVAL": True,
    }
    _, _, _, _, _, _, _, _, sp_scores_raw = get_cross_play_scores(
        rng, [{"params": train_state.params}], conv_idx=-1, config=eval_config
    )
    # sp_scores_raw: (1, num_rollouts) — flatten to per-rollout scores
    rollout_scores = sp_scores_raw[0]
    return {
        "mean": float(rollout_scores.mean()),
        "median": float(jnp.median(rollout_scores)),
        "max": float(rollout_scores.max()),
        "min": float(rollout_scores.min()),
        "perfect": int((rollout_scores == 25).sum()),
    }


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def _load_datasets(config, rng):
    """Load filtered games and construct training and validation loaders.

    Args:
        config: Dataset paths, split, augmentation, and batch settings.
        rng: Key advanced through shuffle, augmentation, and optional split.

    Returns:
        The remaining key, training dataset, and both loaders.
    """
    # Allocate loader and augmentation keys before any optional index split.
    rng, shuffle_rng = jax.random.split(rng)
    min_score = int(config["MIN_SCORE"]) if config.get("MIN_SCORE") is not None else None

    aug_key = None
    if config.get("COLOR_AUGMENT", False):
        rng, aug_key = jax.random.split(rng)

    if config.get("DATASET_PATH") is not None:
        # Single-file mode: split into train/val by index.
        from safetensors.numpy import load_file as _load_file

        n_total = len(_load_file(config["DATASET_PATH"])["game_ids"])
        split_frac = config.get("TRAIN_SPLIT_FRAC", 0.9)
        rng, split_rng = jax.random.split(rng)
        perm = np.array(jax.random.permutation(split_rng, n_total))
        n_train = int(n_total * split_frac)
        train_indices, val_indices = perm[:n_train], perm[n_train:]
        train_dataset = HanabiLiveGamesDataset(
            file=config["DATASET_PATH"], game_indices=train_indices, min_score=min_score,
            color_shuffle_key=aug_key,
        )
        val_dataset = HanabiLiveGamesDataset(
            file=config["DATASET_PATH"], game_indices=val_indices, min_score=min_score
        )
    else:
        # Two-file mode (original behaviour).
        train_dataset = HanabiLiveGamesDataset(
            file=config["DATASET_PATH_TRAIN"], min_score=min_score,
            color_shuffle_key=aug_key,
        )
        val_dataset = HanabiLiveGamesDataset(
            file=config["DATASET_PATH_VAL"], min_score=min_score
        )

    def _print_dataset_stats(name, dataset):
        """Print the retained post-filter dataset summary.

        Args:
            name: Label identifying the training or validation split.
            dataset: Filtered dataset whose game scores are summarized.

        Returns:
            None.
        """

        # Summarize the scores that remain after the dataset filters have been applied.
        scores = np.array(dataset.games.scores)
        print(
            f"  {name}: {len(dataset)} games | "
            f"score mean={scores.mean():.2f}, median={float(np.median(scores)):.1f}, "
            f"min={scores.min()}, max={scores.max()}"
        )

    print("Dataset stats (after filtering):")
    _print_dataset_stats("train", train_dataset)
    _print_dataset_stats("val  ", val_dataset)

    train_loader = HanabiLiveGamesDataloader(train_dataset, config["BATCH_SIZE"], shuffle_rng)
    val_loader = HanabiLiveGamesDataloader(val_dataset, config["BATCH_SIZE"])
    return rng, train_dataset, train_loader, val_loader


def _initialize_training(config, rng, train_dataset, train_loader):
    """Replay a dummy batch and initialize the cloning model.

    Args:
        config: Configuration updated with hand size and action width.
        rng: Key split for dummy trajectories and model initialization.
        train_dataset: Dataset supplying the player count and number of games.
        train_loader: Loader supplying the initial dummy batch.

    Returns:
        The remaining key, training state, and compiled trajectory batcher.
    """
    num_players = train_dataset.num_players
    config["HAND_SIZE"] = 5 if num_players <= 3 else 4

    # Keep game replay vmapped over games, then compile that existing transform.
    get_trajectory_batch = jax.jit(
        jax.vmap(make_trajectory_batcher(num_players), in_axes=0)
    )

    # Replay the first batch to recover the model observation width.
    dummy_batch = next(iter(train_loader))
    rng, _rng = jax.random.split(rng)
    dummy_traj = get_trajectory_batch(
        jax.random.split(_rng, config["BATCH_SIZE"]), dummy_batch.decks, dummy_batch.actions
    )
    dummy_obs, _, _, _ = transform_trajectory_batch(dummy_traj, dummy_batch.game_len_masks)
    # dummy_obs: (B*P, T, obs_dim) — use shape to get obs_dim and B
    B_total, T, obs_dim = dummy_obs.shape
    print(f"BC obs_dim: {obs_dim}, PUBLIC_RNN: {config.get('PUBLIC_RNN')}")
    config["ACTION_DIM"] = 21  # Retain this workflow's two-player action width.

    num_batches_per_epoch = len(train_dataset) // config["BATCH_SIZE"]
    num_steps = config["NUM_EPOCHS"] * num_batches_per_epoch

    rng, _rng = jax.random.split(rng)
    train_state = get_train_state(_rng, (B_total, obs_dim), config, num_steps)
    return rng, train_state, get_trajectory_batch


def _make_save_directory(config):
    """Create the timestamped checkpoint directory when enabled.

    Args:
        config: Save-path and seed settings.

    Returns:
        The checkpoint directory, or None when saving is disabled.
    """
    # Set up checkpoint directory: SAVE_PATH/<datetime>_seed<SEED>/
    save_dir = None
    if config.get("SAVE_PATH") is not None:
        now = datetime.now()
        run_name = now.strftime("%Y-%m-%d_%H-%M-%S") + f"_seed{config['SEED']}"
        save_dir = os.path.join(config["SAVE_PATH"], run_name)
        os.makedirs(save_dir, exist_ok=True)
    return save_dir


def _prepare_batch(config, traj, game_len_masks):
    """Prepare time-major model inputs and a fresh recurrent carry.

    Args:
        config: Recurrent architecture and hidden-width settings.
        traj: Batch of replayed game trajectories.
        game_len_masks: Valid-timestep masks for the replayed games.

    Returns:
        Observations, labels, legal-action masks, timestep masks, and carry.
    """
    obs, act, legal, mask = transform_trajectory_batch(traj, game_len_masks)
    # obs: (B, T, obs_dim), transpose to (T, B, ...)
    obs_T = _transpose(obs)
    act_T = _transpose(act.squeeze(-1))
    legal_T = _transpose(legal)
    mask_T = _transpose(mask)

    B = obs_T.shape[1]
    init_hidden = ActorCritic.initialize_hidden_state(
        config["RNN"], config["NUM_RNN_LAYERS"], B, config["LAYER_WIDTH"]
    )
    return obs_T, act_T, legal_T, mask_T, init_hidden


def _train_epoch(config, rng, train_state, train_loader, get_trajectory_batch, epoch):
    """Update parameters over one shuffled dataset pass.

    Args:
        config: Recurrent architecture settings.
        rng: Key split for trajectory replay and dropout in each batch.
        train_state: Parameters and optimizer state at the start of the epoch.
        train_loader: Training game batches in their existing loader order.
        get_trajectory_batch: Compiled, vmapped game replay function.
        epoch: Zero-based epoch index used by the progress display.

    Returns:
        The remaining key, updated state, and averaged training metrics.
    """
    epoch_metrics = Metrics(loss=0.0, accuracy=0.0, non_noop_accuracy=0.0)
    n_batches = 0

    for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
        rng, _rng, dropout_key = jax.random.split(rng, 3)
        traj = get_trajectory_batch(
            jax.random.split(_rng, batch.actions.shape[0]), batch.decks, batch.actions
        )
        obs_T, act_T, legal_T, mask_T, init_hidden = _prepare_batch(
            config, traj, batch.game_len_masks
        )
        train_state, metrics = train_step(train_state, obs_T, act_T, legal_T, mask_T, init_hidden, dropout_key)

        for k in epoch_metrics:
            epoch_metrics[k] += metrics[k]
        n_batches += 1

    # Average batch metrics with the existing equal weight per batch.
    for k in epoch_metrics:
        epoch_metrics[k] /= n_batches
    return rng, train_state, epoch_metrics


def _evaluate_epoch(config, rng, train_state, val_loader, get_trajectory_batch):
    """Average validation metrics in the existing batch order.

    Args:
        config: Recurrent architecture settings.
        rng: Key split for validation trajectory replay.
        train_state: Parameters and model apply function to evaluate.
        val_loader: Validation game batches in their existing loader order.
        get_trajectory_batch: Compiled, vmapped game replay function.

    Returns:
        The remaining key and averaged validation metrics.
    """
    # Validation advances replay keys but never draws a dropout key.
    val_epoch_metrics = Metrics(loss=0.0, accuracy=0.0, non_noop_accuracy=0.0)
    n_val_batches = 0

    for val_batch in val_loader:
        rng, _rng = jax.random.split(rng)
        val_traj = get_trajectory_batch(
            jax.random.split(_rng, val_batch.actions.shape[0]), val_batch.decks, val_batch.actions
        )
        val_obs_T, val_act_T, val_legal_T, val_mask_T, val_hidden = _prepare_batch(
            config, val_traj, val_batch.game_len_masks
        )
        batch_val_metrics = eval_step(train_state, val_obs_T, val_act_T, val_legal_T, val_mask_T, val_hidden)
        for k in val_epoch_metrics:
            val_epoch_metrics[k] += batch_val_metrics[k]
        n_val_batches += 1

    # Preserve equal weighting, including any final partial batch.
    for k in val_epoch_metrics:
        val_epoch_metrics[k] /= n_val_batches

    val_metrics = val_epoch_metrics
    return rng, val_metrics


def _evaluate_self_play(config, rng, train_state, epoch, save_dir, best_sp_mean, log):
    """Run scheduled self-play and save an improved score checkpoint.

    Args:
        config: Self-play interval and evaluation configuration.
        rng: Key advanced only when the evaluation interval is reached.
        train_state: Parameters evaluated and optionally saved.
        epoch: Zero-based epoch index for interval selection.
        save_dir: Checkpoint directory, or None when saving is disabled.
        best_sp_mean: Highest self-play mean from earlier epochs.
        log: Epoch log updated with scheduled self-play results.

    Returns:
        The remaining key and highest observed self-play mean.
    """
    # Preserve the validation-before-self-play checkpoint and logging order.
    interval = config.get("EVAL_SELF_PLAY_INTERVAL", 0)
    if interval > 0 and (epoch + 1) % interval == 0:
        rng, _rng = jax.random.split(rng)
        sp_metrics = eval_self_play(_rng, train_state, config)
        log["self_play"] = sp_metrics

        sp_mean = sp_metrics["mean"]
        if sp_mean > best_sp_mean:
            best_sp_mean = sp_mean
            if save_dir is not None:
                save_params(
                    train_state.params,
                    os.path.join(save_dir, "best_sp_mean.safetensors"),
                )
        log["best_sp_mean"] = best_sp_mean
    return rng, best_sp_mean


def train(config):
    """Run the retained dataset-based cloning workflow.

    Args:
        config: Dataset, network, optimizer, evaluation, and logging settings.

    Returns:
        None.
    """
    config = normalized_training_config(config, plain_only=True)
    rng = jax.random.PRNGKey(config["SEED"])

    # Keep dataset splitting and augmentation ahead of model initialization.
    rng, train_dataset, train_loader, val_loader = _load_datasets(config, rng)

    rng, train_state, get_trajectory_batch = _initialize_training(
        config, rng, train_dataset, train_loader
    )

    save_dir = _make_save_directory(config)

    best_val_acc = -float("inf")
    best_sp_mean = -float("inf")

    # Train before validation; both passes feed their remaining key forward.
    for epoch in range(config["NUM_EPOCHS"]):
        rng, train_state, epoch_metrics = _train_epoch(
            config, rng, train_state, train_loader, get_trajectory_batch, epoch
        )

        rng, val_metrics = _evaluate_epoch(
            config, rng, train_state, val_loader, get_trajectory_batch
        )

        val_acc = float(val_metrics["non_noop_accuracy"])
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            if save_dir is not None:
                save_params(
                    train_state.params,
                    os.path.join(save_dir, "best_val_acc.safetensors"),
                )

        log = {"train": epoch_metrics, "val": val_metrics, "best_val_acc": best_val_acc, "best_sp_mean": best_sp_mean}

        rng, best_sp_mean = _evaluate_self_play(
            config, rng, train_state, epoch, save_dir, best_sp_mean, log
        )

        print(f"Epoch {epoch+1}: val_acc={val_metrics['accuracy']:.4f} non_noop={val_metrics['non_noop_accuracy']:.4f} best_val={best_val_acc:.4f} best_sp={best_sp_mean:.2f}")
        if config["WANDB_MODE"] != "disabled":
            wandb.log(log)

        if save_dir is not None and config.get("CHECKPOINTS", False):
            save_params(
                train_state.params,
                os.path.join(save_dir, f"epoch_{epoch}.safetensors"),
            )

    if save_dir is not None:
        print(f"Checkpoints saved at: {save_dir}")


# ---------------------------------------------------------------------------
# HP sweep
# ---------------------------------------------------------------------------

def tune(default_config):
    """Launch the existing random hyperparameter sweep.

    Args:
        default_config: Base configuration copied for each sweep trial.

    Returns:
        None.
    """

    # Define the existing search space, then submit each sampled configuration to the same trainer.
    default_config = normalized_training_config(default_config, plain_only=True)
    sweep_config = {
        "name": f"ActorCritic-LSTM-BC-Sweep-{default_config.get('SWEEP_FITNESS', 'best_sp_mean')}",
        "method": "random",
        "metric": {"name": default_config.get("SWEEP_FITNESS", "best_sp_mean"), "goal": "maximize"},
        "parameters": {
            "LR":           {"values": [5e-4, 1e-3, 3e-3, 5e-3]},
            "LR_FINAL":     {"values": [1e-5, 5e-5, 1e-4]},
            "DROPOUT_RATE": {"values": [0.2, 0.3, 0.5]},
            "MIN_SCORE":    {"values": [0, 15, 20, 23]},
            "LAYER_WIDTH":  {"values": [256, 512, 1024]},
            "NUM_RNN_LAYERS": {"values": [1, 2]},
            "NUM_FF_LAYERS":  {"values": [0, 1, 2]},
            "BATCH_SIZE":   {"values": [128, 256]},
        },
    }

    def objective():
        """Train one sweep trial with sampled settings.

        Returns:
            None.
        """

        # Clear the previous trial state, then copy the sampled settings into a fresh configuration.
        jax.clear_caches()
        wandb.init()
        config = copy.deepcopy(default_config)
        for k, v in dict(wandb.config).items():
            config[k] = v
        config["WANDB_MODE"] = "online"
        config["CHECKPOINTS"] = False
        config["SAVE_PATH"] = None
        train(config)

    sweep_id = wandb.sweep(sweep_config, project="llm-hanabi-bc")
    wandb.agent(sweep_id, objective, count=100)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse the optional GPU selection for this command.

    Returns:
        The parsed command-line arguments.
    """

    # Read command options before resolving configuration or starting any work.
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gpu",
        type=str,
        default=None,
        help="GPU id(s) to use, e.g. 0 or 1,2 (sets CUDA_VISIBLE_DEVICES)",
    )
    return parser.parse_args()


def main():
    """Load the cloning configuration and dispatch training or tuning.

    Returns:
        None.
    """

    # Load the requested inputs and dispatch the selected command workflow.
    args = parse_args()

    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    with initialize(version_base=None, config_path="../config"):
        cfg = compose(config_name="bc")
        config = normalized_training_config(cfg, plain_only=True)

    if config.get("HP_TUNE", False):
        tune(config)
    else:
        if config["WANDB_MODE"] != "disabled":
            wandb.init(
                project="llm-hanabi-bc",
                config=config,
                mode=config["WANDB_MODE"],
            )

        train(config)

        if config["WANDB_MODE"] != "disabled":
            wandb.finish()


if __name__ == "__main__":
    main()

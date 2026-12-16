"""Train the retained recurrent behavior-cloning policy from saved games."""

import argparse
import copy
from datetime import datetime
import hashlib
import os
from pathlib import Path
from typing import NamedTuple, TypedDict

import jax
import jax.numpy as jnp
import numpy as np
import optax
import wandb
import flax.training.train_state

from hydra import compose, initialize
from omegaconf import OmegaConf
from tqdm import tqdm

from jaxmarl.wrappers.baselines import save_params
from rl.models.networks import ActorCritic
from rl.datasets.dataset import HanabiLiveGamesDataset
from rl.datasets.dataloader import HanabiLiveGamesDataloader
from rl.datasets.trajectory import make_trajectory_batcher, transform_trajectory_batch
from rl.evaluation.cross_play import get_cross_play_scores
from rl.training.configuration import normalized_training_config
from rl.training.recovery import record_metrics, resume_config, training_session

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
    """Optimizer state carrying the initial dropout key."""

    key: jax.Array


class Metrics(TypedDict):
    """Masked loss and action accuracies reported for one batch or epoch."""

    loss: float
    accuracy: float
    non_noop_accuracy: float


class BatchProgress(NamedTuple):
    """Completed batches and their metric totals for one split."""

    completed: int
    totals: Metrics

    def average(self):
        """Return the mean over batches, including any final short batch."""
        # Divide only once, after all batches of this split are accounted for.
        return {name: value / self.completed for name, value in self.totals.items()}


class CloningProgress(NamedTuple):
    """Everything that moves while the fixed dataset and network stay in place."""

    model: TrainState
    rng: jax.Array
    shuffle_key: jax.Array
    color_key: jax.Array | None
    epoch: int
    training: BatchProgress
    validation: BatchProgress
    best_val_acc: float
    best_sp_mean: float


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


def _empty_batches():
    """Return empty totals for a fresh training or validation pass."""
    # Keep the numeric shapes stable between the first batch and a resumed pass.
    zero = jnp.zeros(())
    return BatchProgress(0, Metrics(loss=zero, accuracy=zero, non_noop_accuracy=zero))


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


def _run_batches(config, progress, loader, replay, session, *, training):
    """Finish one split of the current epoch, allowing stops between batches.

    Args:
        config: Network dimensions used to prepare model inputs.
        progress: Model, keys and partial epoch statistics.
        loader: Training or validation examples in their original order.
        replay: Compiled trajectory replay function.
        session: Shared checkpoint owner for this experiment.
        training: Whether the split uses dropout and optimizer updates.

    Returns:
        Updated progress, or None after a planned stop.
    """
    # Rebuild the original permutation without loading games already processed.
    split = progress.training if training else progress.validation
    completed = int(split.completed)
    if completed == len(loader):
        return progress
    batches = loader.iter_from(completed)
    if training:
        batches = tqdm(
            batches,
            total=len(loader),
            initial=completed,
            desc=f"Epoch {progress.epoch + 1}",
        )

    for batch in batches:
        # Preserve the original RNG split for each pass, including dropout.
        keys = jax.random.split(progress.rng, 3 if training else 2)
        game_keys = jax.random.split(keys[1], batch.actions.shape[0])
        trajectory = replay(game_keys, batch.decks, batch.actions)
        inputs = _prepare_batch(config, trajectory, batch.game_len_masks)
        if training:
            model, metrics = train_step(progress.model, *inputs, keys[2])
        else:
            metrics = eval_step(progress.model, *inputs)

        # Keep totals until the whole split finishes, even across allocations.
        totals = {key: value + metrics[key] for key, value in split.totals.items()}
        completed += 1
        split = BatchProgress(completed, totals)
        if training:
            progress = progress._replace(
                model=model,
                rng=keys[0],
                training=split,
                shuffle_key=loader.shuffle_key,
                color_key=loader.dataset.color_shuffle_key,
            )
        else:
            progress = progress._replace(rng=keys[0], validation=split)
        if session.save(progress):
            return None
    return progress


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


def _finish_epoch(config, progress):
    """Publish the validation results and advance the training epoch.

    Args:
        config: Logging, self-play and model export settings.
        progress: State after the last validation batch.

    Returns:
        State ready for a fresh permutation of the training examples.
    """
    # The original best-model rule uses accuracy excluding no-op examples.
    save_dir = config["SAVE_PATH"]
    epoch = int(progress.epoch)
    validation = progress.validation.average()
    val_acc = float(validation["non_noop_accuracy"])
    best_val_acc = float(progress.best_val_acc)
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        if save_dir is not None:
            save_params(
                progress.model.params,
                os.path.join(save_dir, "best_val_acc.safetensors"),
            )

    # Evaluate before resetting the metric totals so the whole epoch logs together.
    log = {
        "train": progress.training.average(),
        "val": validation,
        "best_val_acc": best_val_acc,
        "best_sp_mean": float(progress.best_sp_mean),
    }
    rng, best_sp_mean = _evaluate_self_play(
        config, progress.rng, progress.model, epoch, save_dir, log["best_sp_mean"], log
    )
    print(
        f"Epoch {epoch + 1}: val_acc={validation['accuracy']:.4f} "
        f"non_noop={val_acc:.4f} best_val={best_val_acc:.4f} best_sp={best_sp_mean:.2f}"
    )
    if save_dir is not None and config.get("CHECKPOINTS", False):
        save_params(
            progress.model.params, os.path.join(save_dir, f"epoch_{epoch}.safetensors")
        )
    if config["WANDB_MODE"] != "disabled":
        record_metrics(log)

    return progress._replace(
        rng=rng,
        epoch=epoch + 1,
        training=_empty_batches(),
        validation=_empty_batches(),
        best_val_acc=best_val_acc,
        best_sp_mean=best_sp_mean,
    )


def _run_training(config, session):
    """Recover a cloning run and work through its remaining batches.

    Args:
        config: Frozen dataset and training settings.
        session: Shared checkpoint and logging owner.
    """
    # Recreate the same split and model template before restoring dynamic state.
    rng = jax.random.PRNGKey(config["SEED"])
    rng, dataset, train_loader, val_loader = _load_datasets(config, rng)
    rng, model, replay = _initialize_training(config, rng, dataset, train_loader)
    # A checkpoint can fall inside either split, even during the first epoch.
    batches = len(train_loader) + len(val_loader)
    progress = session.restore(
        CloningProgress(
            model,
            rng,
            train_loader.shuffle_key,
            dataset.color_shuffle_key,
            0,
            _empty_batches(),
            _empty_batches(),
            -float("inf"),
            -float("inf"),
        ),
        target=config["NUM_EPOCHS"] * batches,
        batches_per_epoch=batches,
    )

    # Initialization consumed one dummy batch. Resume from the saved keys instead.
    train_loader.shuffle_key = progress.shuffle_key
    dataset.color_shuffle_key = progress.color_key
    while progress.epoch < config["NUM_EPOCHS"]:
        for loader, training in ((train_loader, True), (val_loader, False)):
            progress = _run_batches(
                config, progress, loader, replay, session, training=training
            )
            if progress is None:
                return

        progress = _finish_epoch(config, progress)
        if session.save(progress, final=progress.epoch == config["NUM_EPOCHS"]):
            return
    if config["SAVE_PATH"] is not None:
        print(f"Checkpoints saved at: {config['SAVE_PATH']}")


def _dataset_digests(config):
    """Resolve paths and identify the exact examples used by a cloning experiment.

    Args:
        config: One shared dataset path or the training and validation paths.

    Returns:
        Content digests in the same split order on every allocation.
    """
    # A later allocation may have a different working directory.
    keys = ["DATASET_PATH"]
    if config.get("DATASET_PATH") is None:
        keys = ["DATASET_PATH_TRAIN", "DATASET_PATH_VAL"]
    digests = []
    for key in keys:
        config[key] = os.path.abspath(config[key])
        # Paths alone cannot tell us whether a saved permutation still fits the data.
        digest = hashlib.sha256()
        with open(config[key], "rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
        digests.append(digest.hexdigest())
    return digests


def _new_directory(root, seed):
    """Choose a fresh run directory when a caller has not assigned one.

    Args:
        root: Parent directory for cloning experiments.
        seed: Training seed to include in the directory name.

    Returns:
        The timestamped run directory used by the local command.
    """
    # Keep the familiar timestamp and seed when starting a new local trial.
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return str(Path(root) / f"{stamp}_seed{seed}")


def train(config, *, resume=None):
    """Run cloning in a stable directory shared between allocations.

    Args:
        config: Resolved settings for a fresh run, or None on recovery.
        resume: Run directory containing the original experiment settings.

    Raises:
        ValueError: Recorded games changed since the original allocation.
    """
    # Check the data before opening the original tracking run.
    if resume:
        config = resume_config(resume, "bc")
    config = normalized_training_config(config, plain_only=True)
    # Recovery remains available when inference exports are disabled.
    save_path = config.get("SAVE_PATH")
    config["SAVE_PATH"] = os.path.abspath(save_path) if save_path is not None else None
    directory = resume or config.get("RECOVERY_PATH") or save_path
    if directory is None:
        directory = _new_directory("outputs/bc_models", config["SEED"])
    config["RECOVERY_PATH"] = os.path.abspath(directory)
    digests = _dataset_digests(config)
    if resume and digests != config.get("DATASET_SHA256"):
        raise ValueError("The cloning dataset changed since training started.")
    config["DATASET_SHA256"] = digests

    # The recovery session owns the run lock and the persistent W&B identity.
    with training_session(
        "bc",
        config,
        config["RECOVERY_PATH"],
        resume=bool(resume),
        project=config.get("WANDB_PROJECT") or "llm-hanabi-bc",
        mode=config["WANDB_MODE"],
    ) as session:
        print(f"Cloning recovery directory: {config['RECOVERY_PATH']}", flush=True)
        if config["SAVE_PATH"] is not None:
            Path(config["SAVE_PATH"]).mkdir(parents=True, exist_ok=True)
        _run_training(config, session)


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
        run = wandb.init()
        config = copy.deepcopy(default_config)
        for k, v in dict(wandb.config).items():
            config[k] = v
        config["WANDB_MODE"] = "online"
        config["CHECKPOINTS"] = False
        # Each trial keeps a standalone restart without publishing inference weights.
        root = (
            config.get("RECOVERY_PATH")
            or config.get("SAVE_PATH")
            or "outputs/bc_models"
        )
        config["RECOVERY_PATH"] = str(Path(root) / run.id)
        config["SAVE_PATH"] = None
        train(config)

    sweep_id = wandb.sweep(sweep_config, project="llm-hanabi-bc")
    wandb.agent(sweep_id, objective, count=100)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """Parse the input or recovery directory and optional GPU selection.

    Returns:
        The parsed command-line arguments.
    """

    # Read command options before resolving configuration or starting any work.
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--config-file", help="Fully resolved YAML training settings.")
    source.add_argument("--resume", help="Existing cloning run directory.")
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

    if args.resume:
        train(None, resume=args.resume)
        return

    # Reserve a stable directory for the default CLI, or use the frozen path.
    if args.config_file:
        config = OmegaConf.to_container(OmegaConf.load(args.config_file), resolve=True)
    else:
        with initialize(version_base=None, config_path="../config"):
            config = OmegaConf.to_container(compose(config_name="bc"), resolve=True)
        if not config.get("HP_TUNE") and config.get("SAVE_PATH") is not None:
            config["SAVE_PATH"] = _new_directory(config["SAVE_PATH"], config["SEED"])

    if config.get("HP_TUNE", False):
        tune(config)
    else:
        train(config)


if __name__ == "__main__":
    main()

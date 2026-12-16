"""Train the retained recurrent behavior-cloning policy from saved games."""

import copy
import os
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import NamedTuple

import flax.training.train_state
import jax
import jax.numpy as jnp
import numpy as np
import optax
import wandb
from jaxmarl.wrappers.baselines import save_params
from tqdm import tqdm

from rl.datasets.dataloader import HanabiLiveGamesDataloader
from rl.datasets.dataset import HanabiLiveGamesDataset, game_count
from rl.datasets.trajectory import make_trajectory_batcher, transform_trajectory_batch
from rl.metrics import cloning
from rl.models.networks import ActorCritic
from rl.training.configuration import (
    load_experiment,
    normalized_training_config,
    parse_experiment_args,
)
from rl.training.recovery import file_digest, resume_config, training_session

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


class BatchProgress(NamedTuple):
    """Completed batches and their metric totals for one split."""

    completed: int
    totals: dict[str, jax.Array]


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
    variables = model.init(
        _rng, init_hidden, (dummy_obs, dummy_hand, dummy_dones, dummy_avail)
    )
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
    return TrainState.create(
        apply_fn=model.apply, params=params, tx=tx, key=dropout_key
    )


# ---------------------------------------------------------------------------
# Train / eval steps
# ---------------------------------------------------------------------------


@partial(jax.jit, static_argnames="metrics")
def train_step(state, inputs, dropout_key, totals, metrics):
    """Apply one masked behaviour-cloning gradient update.

    Args:
        state: Current parameters and optimizer state.
        inputs: Prepared time-major model inputs, labels and initial carry.
        dropout_key: Key supplied to the model dropout collection.
        totals: Training counters from earlier batches of this epoch.
        metrics: Static selection for the training split.

    Returns:
        Updated training state and totals from the pre-update logits.
    """
    obs, actions, legal, mask, hidden = inputs

    def loss_fn(params):
        """Compute the objective and update counters from one forward pass.

        Args:
            params: Actor-critic parameters being differentiated.

        Returns:
            Differentiable mean loss and selected auxiliary counters.
        """
        # Dropout and legal masking must match the policy used for learning.
        _, logits, _ = state.apply_fn(
            {"params": params},
            hidden,
            (obs, jnp.zeros_like(obs[..., :1]), jnp.zeros_like(mask), legal),
            training=True,
            rngs={"dropout": dropout_key},
        )
        logits = logits - (1 - legal) * 1e10
        loss = cloning.masked_cross_entropy_totals(logits, actions, mask)
        counters = metrics.accumulate(totals, logits, actions, mask, loss=loss)
        return loss[0] / (loss[1] + 1e-8), counters

    # Only the mean loss contributes to the parameter update.
    (_, counters), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
    return state.apply_gradients(grads=grads), counters


@partial(jax.jit, static_argnames="metrics")
def eval_step(state, inputs, totals, metrics):
    """Measure a held-out batch without gradients or dropout.

    Args:
        state: Current parameters and model apply function.
        inputs: Prepared time-major model inputs, labels and initial carry.
        totals: Validation counters from earlier batches of this epoch.
        metrics: Static selection for the validation split.

    Returns:
        Updated validation counters.
    """
    # Accuracy alone needs only legal logits and the recorded labels.
    obs, actions, legal, mask, hidden = inputs
    _, logits, _ = state.apply_fn(
        {"params": jax.lax.stop_gradient(state.params)},
        hidden,
        (obs, jnp.zeros_like(obs[..., :1]), jnp.zeros_like(mask), legal),
        training=False,
    )
    logits = logits - (1 - legal) * 1e10
    return metrics.accumulate(totals, logits, actions, mask)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def _load_datasets(config, rng, *, validate):
    """Load filtered games and construct training and validation loaders.

    Args:
        config: Dataset paths, split, augmentation, and batch settings.
        rng: Key advanced through shuffle, augmentation, and optional split.
        validate: Whether validation needs the policy to replay any games.

    Returns:
        The remaining key, training dataset and loaders. Unused validation
        batches are represented by their offsets in the recording.
    """
    # Allocate loader and augmentation keys before any optional index split.
    rng, shuffle_rng = jax.random.split(rng)
    min_score = (
        int(config["MIN_SCORE"]) if config.get("MIN_SCORE") is not None else None
    )

    aug_key = None
    if config.get("COLOR_AUGMENT", False):
        rng, aug_key = jax.random.split(rng)

    # Allocate the same training split whether validation is published or hidden.
    train_indices = val_indices = None
    if config.get("DATASET_PATH") is not None:
        train_path = val_path = config["DATASET_PATH"]
        n_total = game_count(train_path)
        rng, split_rng = jax.random.split(rng)
        perm = np.array(jax.random.permutation(split_rng, n_total))
        n_train = int(n_total * config.get("TRAIN_SPLIT_FRAC", 0.9))
        train_indices, val_indices = perm[:n_train], perm[n_train:]
    else:
        train_path = config["DATASET_PATH_TRAIN"]
        val_path = config["DATASET_PATH_VAL"]

    batch_size = config["BATCH_SIZE"]
    train_dataset = HanabiLiveGamesDataset(
        train_path,
        game_indices=train_indices,
        min_score=min_score,
        color_shuffle_key=aug_key,
    )
    train_loader = HanabiLiveGamesDataloader(train_dataset, batch_size, shuffle_rng)
    if validate:
        val_dataset = HanabiLiveGamesDataset(
            val_path, game_indices=val_indices, min_score=min_score
        )
        val_loader = HanabiLiveGamesDataloader(val_dataset, batch_size)
    else:
        # Only batch boundaries affect recovery and the next epoch's RNG.
        val_loader = range(0, game_count(val_path, val_indices, min_score), batch_size)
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
        jax.random.split(_rng, dummy_batch.actions.shape[0]),
        dummy_batch.decks,
        dummy_batch.actions,
    )
    dummy_obs, _, _, _ = transform_trajectory_batch(
        dummy_traj, dummy_batch.game_len_masks
    )
    # dummy_obs: (B*P, T, obs_dim) — use shape to get obs_dim and B
    B_total, T, obs_dim = dummy_obs.shape
    print(f"BC obs_dim: {obs_dim}, PUBLIC_RNN: {config.get('PUBLIC_RNN')}")
    config["ACTION_DIM"] = 21  # Retain this workflow's two-player action width.

    # Keep the existing annealing horizon, allowing a single short batch.
    num_batches_per_epoch = max(1, len(train_dataset) // config["BATCH_SIZE"])
    num_steps = config["NUM_EPOCHS"] * num_batches_per_epoch

    rng, _rng = jax.random.split(rng)
    train_state = get_train_state(_rng, (B_total, obs_dim), config, num_steps)
    return rng, train_state, get_trajectory_batch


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


def _run_batches(config, progress, loader, replay, session, metrics, *, training):
    """Finish one split of the current epoch, allowing stops between batches.

    Args:
        config: Network dimensions used to prepare model inputs.
        progress: Model, keys and partial epoch statistics.
        loader: Ordered examples or batch offsets for silent validation.
        replay: Compiled trajectory replay function.
        session: Shared checkpoint owner for this experiment.
        metrics: Fixed counters for this split.
        training: Whether the split uses dropout and optimizer updates.

    Returns:
        Updated progress, or None after a planned stop.
    """
    # Rebuild the original permutation without loading games already processed.
    split = progress.training if training else progress.validation
    completed = int(split.completed)
    if completed == len(loader):
        return progress
    measured = training or bool(split.totals)
    batches = loader.iter_from(completed) if measured else loader[completed:]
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
        totals = split.totals
        if measured:
            game_keys = jax.random.split(keys[1], batch.actions.shape[0])
            trajectory = replay(game_keys, batch.decks, batch.actions)
            inputs = _prepare_batch(config, trajectory, batch.game_len_masks)
            if training:
                model, totals = train_step(
                    progress.model, inputs, keys[2], totals, metrics
                )
            else:
                totals = eval_step(progress.model, inputs, totals, metrics)

        # Keep totals until the whole split finishes, even across allocations.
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


def _update_best(name, previous, score, save_dir, params):
    """Remember an improvement and export the model that achieved it.

    Args:
        name: Inference checkpoint basename.
        previous: Best score through the previous epoch.
        score: Score for this epoch, if computed.
        save_dir: Optional model destination.
        params: Evaluated parameters.

    Returns:
        Best observed score to date.
    """
    # Sweep trials still track their objective with model export disabled.
    if score is None or score <= previous:
        return previous
    if save_dir is not None:
        save_params(params, os.path.join(save_dir, f"{name}.safetensors"))
    return score


def _finish_epoch(config, progress, metrics, evaluate):
    """Select the best models and close one completed epoch.

    Args:
        config: Self-play and model export settings.
        progress: State after the last validation batch.
        metrics: Fixed training and validation counters.
        evaluate: Optional shared deployment evaluator.

    Returns:
        State ready for a fresh permutation of the training examples.
    """
    # Keep the historical checkpoint order and validation selection rule.
    save_dir = config["SAVE_PATH"]
    params = progress.model.params
    epoch = int(progress.epoch) + 1
    best_val = progress.best_val_acc
    if metrics.validation.checkpoint:
        score = metrics.validation.checkpoint_accuracy(
            progress.validation.totals, progress.validation.completed
        )
        best_val = _update_best("best_val_acc", best_val, score, save_dir, params)

    # Keep the original dropout stream. Evaluation itself uses fixed Game Seeds.
    best_sp = progress.best_sp_mean
    rng = progress.rng
    interval = config.get("EVAL_SELF_PLAY_INTERVAL", 0)
    scores = {"best_val_acc": best_val}
    if interval and epoch % interval == 0:
        rng, _ = jax.random.split(rng)
        if evaluate is not None:
            scores.update(evaluate([{"params": params}]))
            best_sp = _update_best(
                "best_sp_mean", best_sp, scores.get("self_play_score"), save_dir, params
            )
            scores["best_sp_mean"] = best_sp

    # Inference files retain zero-based names. Reports count completed epochs.
    if save_dir is not None and config.get("CHECKPOINTS", False):
        save_params(params, os.path.join(save_dir, f"epoch_{epoch - 1}.safetensors"))
    metrics.publish_epoch(
        epoch, progress.training.totals, progress.validation.totals, scores
    )
    return progress._replace(
        rng=rng,
        epoch=epoch,
        training=BatchProgress(0, metrics.training.empty()),
        validation=BatchProgress(0, metrics.validation.empty()),
        best_val_acc=best_val,
        best_sp_mean=best_sp,
    )


def _run_training(config, session):
    """Recover a cloning run and work through its remaining batches.

    Args:
        config: Frozen dataset and training settings.
        session: Shared checkpoint and logging owner.

    Raises:
        ValueError: A required split has no games after filtering.
    """
    # Recreate the same split and model template before restoring dynamic state.
    rng = jax.random.PRNGKey(config["SEED"])
    metrics = cloning.EpochMetrics.for_run(config)
    validate = metrics.validation.checkpoint or bool(metrics.validation.names)
    rng, dataset, train_loader, val_loader = _load_datasets(
        config, rng, validate=validate
    )

    # Require games for learning and for any requested validation score.
    if not train_loader:
        raise ValueError(
            "No training games remain. Check TRAIN_SPLIT_FRAC and MIN_SCORE."
        )
    if not val_loader and validate:
        raise ValueError(
            "No validation games remain. Check TRAIN_SPLIT_FRAC and MIN_SCORE."
        )
    rng, model, replay = _initialize_training(config, rng, dataset, train_loader)
    evaluate = metrics.make_evaluator(config)

    # A checkpoint can fall inside either split, even during the first epoch.
    batches = len(train_loader) + len(val_loader)
    progress = session.restore(
        CloningProgress(
            model,
            rng,
            train_loader.shuffle_key,
            dataset.color_shuffle_key,
            0,
            BatchProgress(0, metrics.training.empty()),
            BatchProgress(0, metrics.validation.empty()),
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
        for loader, split, training in (
            (train_loader, metrics.training, True),
            (val_loader, metrics.validation, False),
        ):
            progress = _run_batches(
                config, progress, loader, replay, session, split, training=training
            )
            if progress is None:
                return

        progress = _finish_epoch(config, progress, metrics, evaluate)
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
    for key in keys:
        config[key] = os.path.abspath(config[key])
    # Paths alone cannot tell us whether a saved permutation still fits the data.
    return [file_digest(config[key]) for key in keys]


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
    default_config = normalized_training_config(
        dict(default_config, HP_TUNE=True), plain_only=True
    )
    sweep_config = {
        "name": f"ActorCritic-LSTM-BC-Sweep-{default_config.get('SWEEP_FITNESS', 'best_sp_mean')}",
        "method": "random",
        "metric": {"name": cloning.sweep_fitness(default_config), "goal": "maximize"},
        "parameters": {
            "LR": {"values": [5e-4, 1e-3, 3e-3, 5e-3]},
            "LR_FINAL": {"values": [1e-5, 5e-5, 1e-4]},
            "DROPOUT_RATE": {"values": [0.2, 0.3, 0.5]},
            "MIN_SCORE": {"values": [0, 15, 20, 23]},
            "LAYER_WIDTH": {"values": [256, 512, 1024]},
            "NUM_RNN_LAYERS": {"values": [1, 2]},
            "NUM_FF_LAYERS": {"values": [0, 1, 2]},
            "BATCH_SIZE": {"values": [128, 256]},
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


parse_args = partial(parse_experiment_args, "bc")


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
    config = load_experiment(args, "bc")
    if (
        not args.config_file
        and not config.get("HP_TUNE")
        and config.get("SAVE_PATH") is not None
    ):
        config["SAVE_PATH"] = _new_directory(config["SAVE_PATH"], config["SEED"])

    if config.get("HP_TUNE", False):
        tune(config)
    else:
        train(config)


if __name__ == "__main__":
    main()

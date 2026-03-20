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
from networks import ActorCritic
from ah2ac2.datasets.dataset import HanabiLiveGamesDataset
from ah2ac2.datasets.dataloader import HanabiLiveGamesDataloader
from ah2ac2.training.bc import make_trajectory_batcher, transform_trajectory_batch
from utils import get_cross_play_scores


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _transpose(arr):
    """(B, T, ...) → (T, B, ...)"""
    return jnp.swapaxes(arr, 0, 1)


class TrainState(flax.training.train_state.TrainState):
    key: jax.Array = struct.field(pytree_node=False)


class Metrics(TypedDict):
    loss: float
    accuracy: float
    non_noop_accuracy: float


# ---------------------------------------------------------------------------
# Loss / metrics
# ---------------------------------------------------------------------------

def masked_cross_entropy_loss(logits_TBA, actions_TB, mask_TB):
    loss = optax.softmax_cross_entropy_with_integer_labels(logits_TBA, actions_TB)
    return (loss * mask_TB).sum() / (mask_TB.sum() + 1e-8)


def compute_metrics(logits_TBA, actions_TB, mask_TB) -> Metrics:
    preds = jnp.argmax(logits_TBA, -1)
    correct = (preds == actions_TB) * mask_TB
    accuracy = correct.sum() / (mask_TB.sum() + 1e-8)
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
    return ActorCritic(
        action_dim=config["ACTION_DIM"],
        config=config,
    )


def get_train_state(rng, obs_shape, config, num_steps):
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
    def _loss_fn(params):
        _, logits_TBA, _ = state.apply_fn(
            {"params": params},
            init_hidden,
            (obs_TBO, jnp.zeros_like(obs_TBO[..., :1]), jnp.zeros_like(mask_TB), legal_moves_TBA),
            training=True,
            rngs={"dropout": dropout_key},
        )
        logits_TBA = logits_TBA - (1 - legal_moves_TBA) * 1e10
        return masked_cross_entropy_loss(logits_TBA, actions_TB, mask_TB), logits_TBA

    (loss, logits_TBA), grads = jax.value_and_grad(_loss_fn, has_aux=True)(state.params)
    new_state = state.apply_gradients(grads=grads)
    metrics = compute_metrics(logits_TBA, actions_TB, mask_TB)
    return new_state, metrics


@jax.jit
def eval_step(state, obs_TBO, actions_TB, legal_moves_TBA, mask_TB, init_hidden):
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
    """Run self-play rollouts using get_cross_play_scores from eval.py."""
    eval_config = {
        **config,
        "PUBLIC_RNN": False,
        "ACTOR_FF_STREAM": False,
        "CRITIC_FF_STREAM": False,
        "NUM_GPUS": jax.device_count(),
        "CONV_PI_INJECTION": ["None"],
        "GREEDY_EVAL": True,
    }
    _, _, _, _, _, _, _, _, sp_scores_raw = get_cross_play_scores(
        rng, [{"params": train_state.params}], conv_idx=0, config=eval_config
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

def train(config):
    rng = jax.random.PRNGKey(config["SEED"])

    # Datasets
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

    num_players = train_dataset.num_players
    config["HAND_SIZE"] = 5 if num_players <= 3 else 4

    # Trajectory batcher
    get_trajectory_batch = jax.jit(
        jax.vmap(make_trajectory_batcher(num_players), in_axes=0)
    )

    # Build init state from a dummy batch
    dummy_batch = next(iter(train_loader))
    rng, _rng = jax.random.split(rng)
    dummy_traj = get_trajectory_batch(
        jax.random.split(_rng, config["BATCH_SIZE"]), dummy_batch.decks, dummy_batch.actions
    )
    dummy_obs, _, _, _ = transform_trajectory_batch(dummy_traj, dummy_batch.game_len_masks)
    # dummy_obs: (B*P, T, obs_dim) — use shape to get obs_dim and B
    B_total, T, obs_dim = dummy_obs.shape
    print(f"BC obs_dim: {obs_dim}, PUBLIC_RNN: {config.get('PUBLIC_RNN')}")
    config["ACTION_DIM"] = 21  # Hanabi always has 21 actions

    num_batches_per_epoch = len(train_dataset) // config["BATCH_SIZE"]
    num_steps = config["NUM_EPOCHS"] * num_batches_per_epoch

    rng, _rng = jax.random.split(rng)
    train_state = get_train_state(_rng, (B_total, obs_dim), config, num_steps)

    # Set up checkpoint directory: SAVE_PATH/<datetime>_seed<SEED>/
    save_dir = None
    if config.get("SAVE_PATH") is not None:
        now = datetime.now()
        run_name = now.strftime("%Y-%m-%d_%H-%M-%S") + f"_seed{config['SEED']}"
        save_dir = os.path.join(config["SAVE_PATH"], run_name)
        os.makedirs(save_dir, exist_ok=True)

    best_val_acc = -float("inf")
    best_sp_mean = -float("inf")

    # Training loop
    for epoch in range(config["NUM_EPOCHS"]):
        epoch_metrics = Metrics(loss=0.0, accuracy=0.0, non_noop_accuracy=0.0)
        n_batches = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            rng, _rng, dropout_key = jax.random.split(rng, 3)
            traj = get_trajectory_batch(
                jax.random.split(_rng, batch.actions.shape[0]), batch.decks, batch.actions
            )
            obs, act, legal, mask = transform_trajectory_batch(traj, batch.game_len_masks)
            # obs: (B, T, obs_dim), transpose to (T, B, ...)
            obs_T = _transpose(obs)
            act_T = _transpose(act.squeeze(-1))
            legal_T = _transpose(legal)
            mask_T = _transpose(mask)

            B = obs_T.shape[1]
            init_hidden = ActorCritic.initialize_hidden_state(
                config["RNN"], config["NUM_RNN_LAYERS"], B, config["LAYER_WIDTH"]
            )
            train_state, metrics = train_step(train_state, obs_T, act_T, legal_T, mask_T, init_hidden, dropout_key)

            for k in epoch_metrics:
                epoch_metrics[k] += metrics[k]
            n_batches += 1

        for k in epoch_metrics:
            epoch_metrics[k] /= n_batches

        # Validation
        val_epoch_metrics = Metrics(loss=0.0, accuracy=0.0, non_noop_accuracy=0.0)
        n_val_batches = 0
        for val_batch in val_loader:
            rng, _rng = jax.random.split(rng)
            val_traj = get_trajectory_batch(
                jax.random.split(_rng, val_batch.actions.shape[0]), val_batch.decks, val_batch.actions
            )
            val_obs, val_act, val_legal, val_mask = transform_trajectory_batch(val_traj, val_batch.game_len_masks)
            val_obs_T = _transpose(val_obs)
            val_act_T = _transpose(val_act.squeeze(-1))
            val_legal_T = _transpose(val_legal)
            val_mask_T = _transpose(val_mask)
            val_B = val_obs_T.shape[1]
            val_hidden = ActorCritic.initialize_hidden_state(
                config["RNN"], config["NUM_RNN_LAYERS"], val_B, config["LAYER_WIDTH"]
            )
            batch_val_metrics = eval_step(train_state, val_obs_T, val_act_T, val_legal_T, val_mask_T, val_hidden)
            for k in val_epoch_metrics:
                val_epoch_metrics[k] += batch_val_metrics[k]
            n_val_batches += 1
        for k in val_epoch_metrics:
            val_epoch_metrics[k] /= n_val_batches
        val_metrics = val_epoch_metrics

        val_acc = float(val_metrics["non_noop_accuracy"])
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            if save_dir is not None:
                save_params(
                    train_state.params,
                    os.path.join(save_dir, "best_val_acc.safetensors"),
                )

        log = {"train": epoch_metrics, "val": val_metrics, "best_val_acc": best_val_acc, "best_sp_mean": best_sp_mean}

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
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gpu",
        type=str,
        default=None,
        help="GPU id(s) to use, e.g. 0 or 1,2 (sets CUDA_VISIBLE_DEVICES)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    with initialize(version_base=None, config_path="config"):
        cfg = compose(config_name="bc")
        config = OmegaConf.to_container(cfg, resolve=True)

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

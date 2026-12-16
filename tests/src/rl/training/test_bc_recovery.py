"""Check cloning recovery with shuffled games, augmentation and dropout."""

from pathlib import Path
import sys

from hydra import compose, initialize_config_dir
import jax
import numpy as np
from omegaconf import OmegaConf
import pytest
from safetensors.numpy import load_file, save_file

from rl.datasets.dataloader import HanabiLiveGamesDataloader
from rl.datasets.dataset import HanabiLiveGamesDataset
from rl.training import bc

pytestmark = pytest.mark.jax


def _record_games(directory: Path) -> Path:
    """Write six different opening deals and pairs of legal play actions.

    Args:
        directory: Temporary directory holding the recorded examples.

    Returns:
        The file accepted by the ordinary cloning data loader.
    """
    # Rotate a complete Hanabi deck so changing the order changes the input.
    ranks = (0, 0, 0, 1, 1, 2, 2, 3, 3, 4)
    deck = np.array([(color, rank) for color in range(5) for rank in ranks], np.int32)
    games = range(6)
    path = directory / "games.safetensors"
    save_file(
        {
            "game_ids": np.arange(6, dtype=np.int32),
            "scores": np.zeros(6, dtype=np.int32),
            "num_players": np.array(2, np.int32),
            "decks": np.stack([np.roll(deck, i * 3, axis=0) for i in games]),
            "actions": np.array([[[5 + i % 5, 20], [20, 6]] for i in games], np.int32),
            "num_actions": np.full(6, 2, np.int32),
        },
        str(path),
    )
    return path


def test_continue_shuffled_batches_without_advancing_augmentation(tmp_path):
    """Continue a partially consumed epoch directly at the next batch.

    Args:
        tmp_path: Temporary directory for the example games.
    """
    # The final batch is short and must keep its original permutation and colors.
    path = _record_games(tmp_path)
    dataset = HanabiLiveGamesDataset(path, color_shuffle_key=jax.random.PRNGKey(5))
    loader = HanabiLiveGamesDataloader(dataset, 4, jax.random.PRNGKey(10))
    batches = iter(loader)
    next(batches)
    restored = HanabiLiveGamesDataset(path, color_shuffle_key=dataset.color_shuffle_key)
    resumed = HanabiLiveGamesDataloader(restored, 4, loader.shuffle_key)

    expected = next(batches)
    (actual,) = resumed.iter_from(1)
    np.testing.assert_array_equal(actual.game_ids, expected.game_ids)
    np.testing.assert_array_equal(actual.decks, expected.decks)
    np.testing.assert_array_equal(restored.color_shuffle_key, dataset.color_shuffle_key)


def _cloning_config(games, run_dir):
    """Prepare two training batches and one validation batch per epoch.

    Args:
        games: Recorded examples for the split.
        run_dir: Stable output directory for this experiment.

    Returns:
        Frozen config path for the cloning command.
    """
    # Use the production architecture and optimizer with fewer hidden units.
    root = Path(__file__).resolve().parents[4] / "src/rl/config"
    with initialize_config_dir(version_base=None, config_dir=str(root)):
        config = OmegaConf.to_container(compose(config_name="bc"), resolve=True)
    config.update(
        DATASET_PATH=str(games),
        SAVE_PATH=str(run_dir),
        WANDB_MODE="disabled",
        NUM_EPOCHS=2,
        BATCH_SIZE=2,
        TRAIN_SPLIT_FRAC=2 / 3,
        MIN_SCORE=0,
        LAYER_WIDTH=8,
        EVAL_SELF_PLAY_INTERVAL=0,
        CHECKPOINTS=True,
    )
    path = run_dir.with_suffix(".yaml")
    OmegaConf.save(config, path)
    return path


def test_cloning_resumes_after_one_batch(tmp_path, monkeypatch):
    """Recover the same trained policy after an interruption within an epoch.

    Args:
        tmp_path: Directory holding the data, frozen inputs and two runs.
        monkeypatch: Supplies the CLI arguments and allocation stop request.
    """
    # Stop before the first export to ensure recovery needs the optimizer and RNGs.
    games = _record_games(tmp_path)
    split = tmp_path / "interrupted"
    monkeypatch.chdir(tmp_path)
    config = _cloning_config(Path(games.name), Path(split.name))
    monkeypatch.setattr(sys, "argv", ["bc", "--config-file", str(config)])
    monkeypatch.setenv("HANABI_STOP_AFTER", "1")
    bc.main()
    assert (split / "recovery/run.json").is_file()
    assert not (split / "recovery/complete").exists()
    assert not (split / "epoch_0.safetensors").exists()

    # A new allocation can start in a different working directory.
    monkeypatch.chdir(tmp_path.parent)
    monkeypatch.delenv("HANABI_STOP_AFTER")
    monkeypatch.setattr(sys, "argv", ["bc", "--resume", str(split)])
    bc.main()
    assert (split / "recovery/complete").exists()

    uninterrupted = tmp_path / "control"
    config = _cloning_config(games, uninterrupted)
    monkeypatch.setattr(sys, "argv", ["bc", "--config-file", str(config)])
    bc.main()
    for name in ("epoch_0", "epoch_1", "best_val_acc"):
        actual = load_file(str(split / f"{name}.safetensors"))
        expected = load_file(str(uninterrupted / f"{name}.safetensors"))
        assert actual.keys() == expected.keys()
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key])


def test_cloning_rejects_changed_games(tmp_path, monkeypatch):
    """Reject a replacement dataset even when it has the same shape.

    Args:
        tmp_path: Temporary directory for the data and model.
        monkeypatch: Supplies command arguments and an early stop.
    """
    # Pause after recording one batch, then replace the file at its original path.
    games = _record_games(tmp_path)
    run = tmp_path / "interrupted"
    config = _cloning_config(games, run)
    monkeypatch.setattr(sys, "argv", ["bc", "--config-file", str(config)])
    monkeypatch.setenv("HANABI_STOP_AFTER", "1")
    bc.main()

    replacement = load_file(str(games))
    replacement["game_ids"] = replacement["game_ids"] + 100
    save_file(replacement, str(games))
    monkeypatch.setattr(sys, "argv", ["bc", "--resume", str(run)])
    with pytest.raises(ValueError, match="dataset"):
        bc.main()


def test_cloning_resumes_without_exporting_models(tmp_path, monkeypatch):
    """Allow recovery even when a trial has opted out of inference exports.

    Args:
        tmp_path: Directory for a trial and its recovery state.
        monkeypatch: Supplies the CLI settings and allocation boundary.
    """
    # Request the usual best and epoch exports, then disable their destination.
    run = tmp_path / "trial"
    path = _cloning_config(_record_games(tmp_path), run)
    settings = OmegaConf.load(path)
    settings.SAVE_PATH = None
    settings.RECOVERY_PATH = str(run)
    settings.NUM_EPOCHS = 1
    settings.EVAL_SELF_PLAY_INTERVAL = 1
    settings.EVAL_NUM_GAMES = 2
    OmegaConf.save(settings, path)

    # Stop after validation to exercise the recovered split totals and self-play.
    monkeypatch.setattr(sys, "argv", ["bc", "--config-file", str(path)])
    monkeypatch.setenv("HANABI_STOP_AFTER", "3")
    bc.main()
    assert (run / "recovery/run.json").is_file()
    assert not (run / "recovery/complete").exists()

    monkeypatch.delenv("HANABI_STOP_AFTER")
    monkeypatch.setattr(sys, "argv", ["bc", "--resume", str(run)])
    bc.main()
    assert (run / "recovery/complete").exists()
    assert not list(run.rglob("*.safetensors"))

"""Exercise the actual training entry points with forbidden imports unavailable."""

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("experiment", ["ippo_maxent", "ippo_maxent_hsm_rcpo"])
def test_training_import_isolation(experiment, tmp_path):
    """Build a trainer in a clean interpreter with the old verifier unavailable.

    Args:
        experiment: Production configuration loaded by Hydra.
        tmp_path: Isolated directory for any temporary run files.
    """
    # A fresh interpreter catches indirect imports even when pytest loaded legacy tests.
    subprocess.run(
        [sys.executable, __file__, experiment, str(tmp_path)],
        check=True,
    )


def _build_isolated_trainers(experiment, output):
    """Build policy and HDR trainers while rejecting forbidden imports.

    Args:
        experiment: Preset determining which tracker imports are permitted.
        output: Temporary directory for these training calls.
    """
    # Install the guard before importing any project code.
    hsm = experiment == "ippo_maxent_hsm_rcpo"

    class BlockVerifier:
        """Allow the selected runtime only in explicitly opted-in runs."""

        def find_spec(self, fullname, path=None, target=None):
            """Check each direct and transitive convention dependency.

            Args:
                fullname: Fully qualified import name.
                path: Optional parent package search path.
                target: Optional module being reloaded.

            Returns:
                None to let Python load a permitted module normally.
            """
            # Leave unrelated packages to the standard import machinery.
            if fullname.startswith("rl.conventions."):
                if hsm and fullname.split(".")[2] == "h_group":
                    return None
                raise AssertionError(f"unexpected verifier import: {fullname}")
            return None

    sys.meta_path.insert(0, BlockVerifier())
    from rl.training import bc
    from rl.training.hdr import ippo_hdr, ippo_hdr_ah2ac2
    from rl.training.train import make_train

    config = tiny_config(output, experiment)
    assert callable(make_train(config, experiment, experiment))
    assert config["VERIFIER_TYPE"] == ("h-group" if hsm else "none")
    assert callable(bc.train) and callable(ippo_hdr_ah2ac2.make_train)

    # Use a real checkpoint so the HDR factory also exercises weight loading.
    fixture = Path(__file__).parents[1] / "models/fixtures/rcpo_eval_checkpoint"
    config["BEHAVIORAL_CLONING_FOLDER"] = str(fixture)
    config["KL_COEF"] = 0.25
    assert callable(ippo_hdr.make_train(config, experiment, experiment))


@pytest.mark.jax
def test_plain_policy_update(tmp_path, monkeypatch, capsys):
    """Train on two real games and report only raw rewards.

    Args:
        tmp_path: Checkpoint directory for the tiny run.
        monkeypatch: Fixture for redirecting external logging.
        capsys: Fixture for checking the number of evaluation passes.
    """
    import jax

    from rl.training import train

    # Use the real optimizer and checkpoint writer with a local metrics destination.
    config = tiny_config(tmp_path, "ippo_maxent")
    config.update(EVAL_NUM_GAMES=2)
    config["METRICS"] = {
        "train": ["env_reward"],
        "eval": ["self_play_score", "cross_play_score"],
        "system": ["steps_per_second", "evaluation_seconds", "remaining_hours"],
    }
    records = []
    monkeypatch.setattr("wandb.log", records.append)
    result = train.make_train(config, "plain", "plain")(jax.random.PRNGKey(0))
    runner, steps = result["update_states"]

    assert int(steps[0]) == 1
    assert int(runner[0].step[0]) == 1
    assert (tmp_path / "plain_seed_0.safetensors").is_file()
    # All phases share a single row and the per-policy environment step count.
    assert len(records) == 1
    row = records[0]
    assert row["UpdateStep"] == 1 and row["environment_steps"] == 6
    assert row["system/steps_per_second"] > 0
    assert row["system/evaluation_seconds"] > 0
    assert row["system/remaining_hours"] == 0
    assert 0 <= row["eval/self_play_score"] <= 25
    assert "train/env_reward" in row
    assert ("eval/cross_play_score" in row) == (jax.device_count() > 1)
    assert capsys.readouterr().out.count("eval/self_play_score=") == 1
    assert not any("conv" in key.lower() or "hsm" in key.lower() for key in row)


def tiny_config(tmp_path, experiment):
    """Compose a small production training run.

    Args:
        tmp_path: Local checkpoint destination.
        experiment: Name of the checked-in experiment.

    Returns:
        Resolved configuration for one update.
    """
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    # Keep topology and algorithms while limiting the test to one update.
    directory = Path(__file__).resolve().parents[4] / "src/rl/config"
    with initialize_config_dir(version_base=None, config_dir=str(directory)):
        config = OmegaConf.to_container(compose(config_name=experiment), resolve=True)
    config.update(
        NUM_ENVS=2,
        NUM_STEPS=3,
        TOTAL_TIMESTEPS=6,
        LOG_INTERVAL=1,
        UPDATE_EPOCHS=1,
        NUM_MINIBATCHES=1,
        LAYER_WIDTH=8,
        NUM_RNN_LAYERS=1,
        WANDB_MODE="disabled",
        SAVE_PATH=str(tmp_path),
    )
    config["METRICS"]["eval"] = []
    return config


@pytest.mark.jax
def test_hsm_fixed_penalty_is_shared_once(tmp_path):
    """A blind opening play penalizes the team once and preserves raw scores.

    Args:
        tmp_path: Local checkpoint destination.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    from rl.game.game_seed import keys_from_game_seed_range
    from rl.training.production_step import ProductionStepControl
    from rl.training.training_setup import (
        build_training_context,
        initialize_update_state,
    )

    # Two different deals let the tracker assign each verdict to the acting roster row.
    config = tiny_config(tmp_path, "ippo_maxent_hsm_rcpo")
    config.update(OBL=True, CONSTRAINT_CONTROLLER="fixed_lambda", INITIAL_LAMBDA=2.5)
    context = build_training_context(config, "fixed")
    runner, _ = initialize_update_state(
        context, jax.random.PRNGKey(0), None, None, keys_from_game_seed_range(0, 2)
    )
    control = ProductionStepControl(-jnp.ones(4, int), jnp.full(2, 5, int))
    after, transition = jax.jit(context.production_step)(runner, control)

    # Each game has one violation and two penalized rewards, in roster-major order.
    info = transition.info
    assert info["hsm_violation"].reshape(2, 2).sum(axis=0).tolist() == [1, 1]
    np.testing.assert_array_equal(info["hsm_violation"], info["is_acting_player"])
    np.testing.assert_array_equal(transition.reward, info["env_reward"] - 2.5)
    # The game itself still records the unpenalized score for both seats.
    raw_scores = jnp.broadcast_to(after.game.env_state.score, (2, 2))
    np.testing.assert_array_equal(raw_scores.reshape(-1), info["env_reward"])

    # Replay that move as OBL would. The sampled game has no tracker and
    # contributes no new penalty or convention feedback.
    imagined = (*runner[:2], transition.env_state, *runner[3:])
    _, replay = jax.jit(context.fictitious_step)(imagined, control)
    np.testing.assert_array_equal(replay.reward, info["env_reward"])
    assert not hasattr(transition.env_state, "hsm_state")
    assert not any(key.startswith("hsm_") for key in replay.info)


@pytest.mark.jax
@pytest.mark.parametrize("experiment", ["obl", "belief"])
def test_belief_workflows_update_the_requested_network(
    experiment, tmp_path, monkeypatch
):
    """Exercise a real update for each workflow that consumes beliefs.

    Args:
        experiment: Name of the policy or belief experiment.
        tmp_path: Checkpoint destination.
        monkeypatch: Fixture for redirecting external logging.
    """
    import jax

    from rl.training import train

    # Both workflows should learn with just the game and the belief model.
    config = tiny_config(tmp_path, experiment)
    config.update(BM_NUM_STEPS=3, BM_TOTAL_TIMESTEPS=6)
    records = []
    monkeypatch.setattr("wandb.log", records.append)
    result = train.make_train(config, experiment, experiment)(jax.random.PRNGKey(0))
    runner, steps = result["update_states"]
    assert int(steps[0]) == 1
    assert int(runner[0].step[0]) == int(experiment == "obl")
    assert int(runner[1].step[0]) == int(experiment == "belief")
    assert not any("conv" in key.lower() for record in records for key in record)


def test_behavioral_cloning_rejects_legacy_experiments():
    """Reject old verifier settings before opening a cloning dataset."""
    from rl.training import bc

    # Invalid settings should fail before any training inputs are needed.
    with pytest.raises(ValueError, match="VERIFIER_TYPE"):
        bc.train({"VERIFIER_TYPE": "legacy-h-group-flat"})


def test_frozen_legacy_config_fails_before_logging(tmp_path, monkeypatch):
    """Reject obsolete frozen experiments at the CLI boundary.

    Args:
        tmp_path: Directory containing the invalid experiment.
        monkeypatch: Fixture for supplying command-line arguments.
    """
    from rl.training import train

    # The invalid field is enough to diagnose an old run before setup.
    frozen = tmp_path / "old.yaml"
    frozen.write_text("CONV_PI_INJECTION: false\n")
    monkeypatch.setattr(sys, "argv", ["train", "--config-file", str(frozen)])
    with pytest.raises(ValueError, match="CONV_PI_INJECTION"):
        train.main()


if __name__ == "__main__":
    _build_isolated_trainers(*sys.argv[1:])

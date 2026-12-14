"""Compare complete HDR runs with runs continued on another allocation."""

import shutil
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np
import pytest
import yaml
from jaxmarl.wrappers.baselines import save_params
from omegaconf import OmegaConf

from rl.training.hdr import ippo_hdr, ippo_hdr_ah2ac2
from tests.src.rl.models.checkpoint_test_support import FIXTURE_CHECKPOINT_DIR
from tests.src.rl.training.test_hdr_modes import _hdr_config


def _assert_equal_states(expected, actual):
    """Check every numerical leaf, including typed random keys.

    Args:
        expected: Final state from uninterrupted training.
        actual: State after restoring the early allocation.
    """
    # Static optimizer functions can differ by identity across allocations.
    for first, second in zip(
        jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True
    ):
        if jax.dtypes.issubdtype(first.dtype, jax.dtypes.prng_key):
            first, second = jax.random.key_data(first), jax.random.key_data(second)
        np.testing.assert_array_equal(first, second)


@pytest.mark.jax
def test_hdr_resumes_without_the_frozen_policy_files(tmp_path, monkeypatch):
    """Resume at the second update with the same games and frozen KL reference.

    Args:
        tmp_path: Independent run directories and an expendable partner checkpoint.
        monkeypatch: Command-line and allocation settings for the real trainer.
    """
    # Keep the schedule identical, even when the first allocation is very short.
    partner = shutil.copytree(FIXTURE_CHECKPOINT_DIR, tmp_path / "partner")
    destination = tmp_path / "resumed"
    config = _hdr_config(tmp_path / "continuous")
    config.update(BEHAVIORAL_CLONING_FOLDER=str(partner), TOTAL_TIMESTEPS=8)
    uninterrupted = ippo_hdr.single_run(dict(config))

    # Give the second allocation only the run directory, including its saved state.
    config["SAVE_PATH"] = str(destination)
    frozen = tmp_path / "experiment.yaml"
    frozen.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setenv("HANABI_STOP_AFTER", "1")
    monkeypatch.setattr(sys, "argv", ["ippo_hdr", "--config-file", str(frozen)])
    early = ippo_hdr.main()
    assert int(early["update_states"][1][0]) == 1

    shutil.rmtree(partner)
    monkeypatch.delenv("HANABI_STOP_AFTER")
    monkeypatch.setattr(sys, "argv", ["ippo_hdr", "--resume", str(destination)])
    resumed = ippo_hdr.main()
    assert int(resumed["update_states"][1][0]) == 2
    _assert_equal_states(uninterrupted, resumed)
    assert (destination / "IPPO_HDR_2P_seed_0.safetensors").is_file()


def _recurrent_experiment(tmp_path):
    """Create a small recurrent policy and its original BC configuration.

    Args:
        tmp_path: Workspace for the temporary BC checkpoint and its settings.

    Returns:
        The recurrent HDR preset with a two-update horizon and matching actor.
    """
    # Let JAXMARL supply the exact action and observation shapes for this roster.
    game = jaxmarl.make("hanabi", num_agents=2)
    agent = game.agents[0]
    actions = int(game.action_space(agent).n)
    width = int(np.prod(game.observation_space(agent).shape))
    actor = ippo_hdr_ah2ac2.ActorLstm([8], [8], [], actions, 0.0, "relu")
    inputs = (jnp.zeros((1, 2, width)), jnp.zeros((1, 2)))
    params = actor.init(jax.random.PRNGKey(0), actor.initialize_carry(2), inputs)

    # These files will be unavailable when the next allocation starts.
    partner = tmp_path / "partner"
    partner.mkdir()
    save_params(params["params"], str(partner / "actor.safetensors"))
    network = dict(
        seed=10,
        preprocessing_features=[8],
        lstm_features=[8],
        postprocessing_features=[],
        action_dim=actions,
        dropout=0.0,
        act_fn="relu",
    )
    OmegaConf.save(network, partner / "actor.yaml")
    config_dir = Path(__file__).resolve().parents[4] / "src/rl/config"
    settings = OmegaConf.load(config_dir / "ippo_hdr_ah2ac2.yaml")
    settings.network.update(
        weights_checkpoint_path=str(partner / "actor.safetensors"),
        config_checkpoint_path=str(partner / "actor.yaml"),
        critic_features=8,
    )
    settings.update(
        total_timesteps=8,
        num_envs=2,
        num_test_envs=2,
        num_steps=2,
        num_minibatches=1,
        update_epochs=1,
        wandb_mode="disabled",
        save_path=str(tmp_path / "full"),
        save_last_policy=True,
    )
    return settings


@pytest.mark.jax
def test_recurrent_hdr_resumes_the_post_update_policy_and_best_score(
    tmp_path, monkeypatch
):
    """Preserve recurrent memory, optimizer progress and the greedy score record.

    Args:
        tmp_path: Local checkpoints, settings and independent runs.
        monkeypatch: The planned allocation stop and resume command.
    """
    # Use the same actor, evaluation deals and two-update decay schedule.
    config = _recurrent_experiment(tmp_path)
    OmegaConf.set_struct(config, True)
    full = ippo_hdr_ah2ac2.main(config)
    destination = tmp_path / "resumed"
    config.save_path = str(destination)
    monkeypatch.setenv("HANABI_STOP_AFTER", "1")
    experiment = tmp_path / "recurrent.yaml"
    OmegaConf.save(config, experiment)
    monkeypatch.setattr(
        sys, "argv", ["ippo_hdr_ah2ac2", "--config-file", str(experiment)]
    )
    early = ippo_hdr_ah2ac2.main()
    assert int(early["runner_state"][0].step) == 1

    # Simulate a later killed writer leaving only one half of its recent export.
    next(destination.glob("recent_*.yaml")).unlink()
    shutil.rmtree(tmp_path / "partner")
    monkeypatch.delenv("HANABI_STOP_AFTER")
    monkeypatch.setattr(sys, "argv", ["ippo_hdr_ah2ac2", "--resume", str(destination)])
    resumed = ippo_hdr_ah2ac2.main()
    assert int(resumed["runner_state"][0].step) == 2
    _assert_equal_states(full, resumed)
    expected = sorted(path.name for path in (tmp_path / "full").glob("*.safetensors"))
    assert expected
    assert sorted(path.name for path in destination.glob("*.safetensors")) == expected
    for filename in expected:
        assert (destination / filename).with_suffix(".yaml").exists()

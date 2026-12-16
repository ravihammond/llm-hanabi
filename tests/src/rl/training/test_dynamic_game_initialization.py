"""Keep game identities outside the compiled production training initializer."""

from functools import partial
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from omegaconf import OmegaConf

from rl.game.game_seed import keys_from_game_seed_range, runtime_key_from_game_seed
from rl.training.training_setup import build_training_context, initialize_update_state
from tests.src.rl.training.training_test_support import compare_training_states


def _configuration():
    """Load the real HSM experiment with a small five-player game batch.

    Returns:
        Resolved production settings retaining the full policy and HSM sizes.
    """
    # Keep the production model intact and shrink only the game batch.
    path = (
        Path(__file__).resolve().parents[4] / "src/rl/config/ippo_maxent_hsm_rcpo.yaml"
    )
    config = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    config.update(
        NUM_ENVS=2,
        NUM_STEPS=2,
        TOTAL_TIMESTEPS=4,
        UPDATE_EPOCHS=1,
        NUM_MINIBATCHES=1,
        LOG_INTERVAL=1,
        WANDB_MODE="disabled",
    )
    config["ENV_KWARGS"] = {"num_agents": 5}
    return config


def _abstract(value):
    """Describe an array without making its contents available during lowering.

    Args:
        value: Dynamic initializer input whose structure must be retained.

    Returns:
        Only the shape, data type and weak-type flag of the input.
    """
    # Lower the initializer before supplying the actual game identities.
    aval = jax.core.get_aval(value)
    return jax.ShapeDtypeStruct(aval.shape, aval.dtype, weak_type=aval.weak_type)


@pytest.mark.jax
def test_one_compiled_training_initializer_accepts_different_game_batches():
    """Compile without game values and reuse the result for new and repeated seeds."""
    context = build_training_context(_configuration(), "dynamic-games")
    # The compiled initializer must not depend on a seed in its static owner.
    context.config.pop("SEED")
    devices = context.config["NUM_GPUS"]
    network_keys = jax.random.split(jax.random.PRNGKey(10), devices)
    keys = jnp.broadcast_to(keys_from_game_seed_range(0, 2), (devices, 2))
    arguments = (
        network_keys,
        context.actor_critic_params,
        context.belief_model_params,
        keys,
    )
    initialize = jax.pmap(
        partial(initialize_update_state, context), axis_name="devices"
    )
    executable = initialize.lower(*jax.tree.map(_abstract, arguments)).compile()
    first, counts = jax.block_until_ready(executable(*arguments))
    different_keys = jnp.broadcast_to(keys_from_game_seed_range(2, 2), (devices, 2))
    second, _ = jax.block_until_ready(executable(*arguments[:-1], different_keys))
    repeated, _ = jax.block_until_ready(executable(*arguments))
    np.testing.assert_array_equal(counts, 0)
    first_authority = first.game.env_state
    second_authority = second.game.env_state
    assert not np.array_equal(first_authority.deck, second_authority.deck)
    assert not np.array_equal(first_authority.seat_order, second_authority.seat_order)
    assert first.game.hsm_state.hand_card_ids.shape == (devices, 2, 5, 4)
    np.testing.assert_array_equal(second_authority.turn, 0)
    np.testing.assert_array_equal(second.game.hsm_state.capacity_overflow, False)

    # Compare the raw key words alongside every other learner array. NumPy
    # otherwise treats typed keys as objects and invokes Python equality.
    compare_training_states(first, repeated)
    np.testing.assert_array_equal(
        jax.random.key_data(first.key[0]),
        jax.random.key_data(runtime_key_from_game_seed(0)),
    )
    np.testing.assert_array_equal(
        jax.random.key_data(second.key[0]),
        jax.random.key_data(runtime_key_from_game_seed(2)),
    )


@pytest.mark.jax
def test_hdr_initializer_accepts_dynamic_game_keys():
    """Reuse the frozen-partner initializer without static deal identities."""
    from rl.models.checkpoint_storage import load_policy_parameters
    from tests.src.rl.models.checkpoint_test_support import FIXTURE_CHECKPOINT_DIR

    # HDR shares the actor setup but carries no belief network.
    config = _configuration()
    config.update(VERIFIER_TYPE="none", REWARD_SHAPING_MODE="none", METRICS={})
    frozen = load_policy_parameters(FIXTURE_CHECKPOINT_DIR / "seed_0.safetensors")
    context = build_training_context(config, "dynamic-games", frozen_policy=frozen)
    context.config.pop("SEED")
    devices = context.config["NUM_GPUS"]
    initialize = jax.pmap(
        partial(initialize_update_state, context), axis_name="devices"
    )
    network_keys = jax.random.split(jax.random.PRNGKey(10), devices)
    games = jnp.broadcast_to(keys_from_game_seed_range(0, 2), (devices, 2))
    arguments = (
        network_keys,
        context.actor_critic_params,
        context.belief_model_params,
        games,
    )
    executable = initialize.lower(*jax.tree.map(_abstract, arguments)).compile()
    first, _ = jax.block_until_ready(executable(*arguments))
    other_games = jnp.broadcast_to(keys_from_game_seed_range(2, 2), (devices, 2))
    second, _ = jax.block_until_ready(executable(*arguments[:-1], other_games))
    assert first.belief is None
    assert not np.array_equal(first.game.deck, second.game.deck)
    assert not np.array_equal(first.game.seat_order, second.game.seat_order)
    np.testing.assert_array_equal(
        jax.random.key_data(second.key[0]),
        jax.random.key_data(runtime_key_from_game_seed(2)),
    )


@pytest.mark.jax
def test_recurrent_hdr_reset_accepts_dynamic_game_keys():
    """Keep recurrent training's game reset independent of its fixed configuration."""
    from rl.training.hdr.ippo_hdr_ah2ac2 import ActorCriticRNN, ActorLstm
    from rl.training.hdr.ippo_hdr_recurrent_setup import initialize_environment

    # One compiled reset should accept either batch without fixing the deals.
    context = build_training_context(_configuration(), "dynamic-games")
    actor = ActorLstm([16], [16], [], 49, 0.0, "relu")
    network = ActorCriticRNN(actor, [16])
    config = SimpleNamespace(num_envs=2, num_actors=10)
    initialize = jax.jit(partial(initialize_environment, config, context.env, network))
    keys = keys_from_game_seed_range(0, 2)
    executable = initialize.lower(_abstract(keys)).compile()
    first = jax.block_until_ready(executable(keys))
    second = jax.block_until_ready(executable(keys_from_game_seed_range(2, 2)))
    assert not np.array_equal(first[2].deck, second[2].deck)
    assert not np.array_equal(first[2].seat_order, second[2].seat_order)
    np.testing.assert_array_equal(
        jax.random.key_data(second[0]),
        jax.random.key_data(runtime_key_from_game_seed(2)),
    )

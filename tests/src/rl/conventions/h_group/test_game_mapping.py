"""Keep every game count on the public parallel mapping contract."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import batching


@pytest.mark.jax
@pytest.mark.parametrize("game_count", [1, 3])
def test_game_mapping_uses_one_parallel_transform_at_every_game_count(
    monkeypatch, game_count,
):
    """Map complete game trees identically, including a singleton game.

    Args:
        monkeypatch: Fixture observing the external JAX transformation boundary.
        game_count: Number of independent games using the same contract.
    """
    # Observe JAX itself without replacing the calculation inside each game.
    mapped_operations = []
    real_vmap = jax.vmap

    def observe_transform(operation, *args, **kwargs):
        """Observe the external JAX boundary while retaining its real behavior.

        Args:
            operation: Real game calculation supplied to JAX.
            *args: Positional transformation options.
            **kwargs: Named transformation options.

        Returns:
            The ordinary JAX-mapped operation.
        """
        # Record the transformation, then let the real library perform it.
        mapped_operations.append(operation)
        return real_vmap(operation, *args, **kwargs)

    def update_game(state, increment):
        """Update one complete game and retain its optional data.

        Args:
            state: Cards and optional data for one complete game.
            increment: This game's independent card adjustment.

        Returns:
            Updated cards with the same optional field.
        """
        # The mapped operation sees its own hand and no neighbouring game.
        assert state["cards"].shape == (1, 2)
        return {"cards": state["cards"] + increment[:, None], "optional": None}

    # Distinct hands and increments expose any accidental mixing between games.
    monkeypatch.setattr(jax, "vmap", observe_transform)
    cards = jnp.asarray([[2, 3], [5, 7], [11, 13]], jnp.int32)[:game_count]
    increments = jnp.asarray([10, 20, 30], jnp.int32)[:game_count]
    result = batching.map_games(
        update_game, {"cards": cards, "optional": None}, increments,
    )

    # The known answers and the transform requirement must hold at both sizes.
    np.testing.assert_array_equal(
        result["cards"], [[12, 13], [25, 27], [41, 43]][:game_count],
    )
    assert result["optional"] is None
    assert len(mapped_operations) == 1

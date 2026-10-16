"""Arrange original Early Game questions without supplying their answers."""

import jax.numpy as jnp

from tests.src.rl.conventions.h_group import scenario_support


def protective_play_boundary(clue_available):
    """Keep the original useful Red1 clue beside Alice's nonexpendable Chop.

    Args:
        clue_available: Original public zero-token or one-token component premise.

    Returns:
        Actual deal and initialized tracker before either legal public event.
    """
    # This fixture explicitly supplied its public token count. Preserve those
    # inputs on a copy-valid deal, without inventing a token-spending history.
    game = scenario_support.Scenario(
        2, {0: (3, 8, 13, 18, 23), 1: (0, 9, 14, 19, 24)})
    tokens = jnp.zeros_like(game.authority.info_tokens).at[0, 0].set(
        int(clue_available))
    game.authority = game.authority.replace(info_tokens=tokens)
    return game

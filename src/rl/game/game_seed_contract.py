"""Versioned dependency contract for public Hanabi Game Seeds."""

from __future__ import annotations

from typing import Any

GAME_SEED_CONTRACT_VERSION = 1
GAME_SEED_PRNG_IMPLEMENTATION = "threefry2x32"
MIN_GAME_SEED = 0
MAX_GAME_SEED = 2**32 - 1
PINNED_JAX_VERSION = "0.4.33"
PINNED_JAXLIB_VERSION = "0.4.33"
PINNED_JAXMARL_REVISION = "4ac5fbd76f74420341c49ead2fb3ed35e2fde0bc"


def game_seed_contract_metadata(*, num_players: int) -> dict[str, Any]:
    """Return inspectable metadata for the active JAXMARL Seed Contract.

    Args:
        num_players: Number of physical seats in the game.

    Returns:
        Inspectable metadata for the active JAXMARL Seed Contract.
    """

    # Keep dependency and reset-boundary metadata together for consumers.

    return {
        "contract_version": GAME_SEED_CONTRACT_VERSION,
        "prng_implementation": GAME_SEED_PRNG_IMPLEMENTATION,
        "jax_version": PINNED_JAX_VERSION,
        "jaxlib_version": PINNED_JAXLIB_VERSION,
        "jaxmarl_revision": PINNED_JAXMARL_REVISION,
        "environment": {
            "name": "hanabi",
            "num_players": int(num_players),
            "shuffle_player_order": True,
        },
        "reset_key_boundary": ("direct env.reset(key_from_game_seed(game_seed))"),
    }

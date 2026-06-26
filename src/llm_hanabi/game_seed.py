from __future__ import annotations

import jax
import jax.numpy as jnp


def key_from_game_seed(seed: int) -> jax.Array:
    """Return the JAXMARL reset key for a public Game Seed."""

    return jax.random.PRNGKey(int(seed))


def runtime_key_from_game_seed(seed: int) -> jax.Array:
    """Return a deterministic non-reset RNG stream for a Game Seed."""

    return runtime_key_from_game_seed_key(key_from_game_seed(seed))


def runtime_key_from_game_seed_key(game_seed_key: jax.Array) -> jax.Array:
    """Return a deterministic non-reset RNG stream for a Game Seed key."""

    return jax.random.fold_in(game_seed_key, 0)


def keys_from_game_seed_range(first_seed: int, count: int) -> jax.Array:
    """Return Game Seed keys for consecutive public Game Seeds."""

    seeds = jnp.arange(int(first_seed), int(first_seed) + int(count))
    return jax.vmap(jax.random.PRNGKey)(seeds)

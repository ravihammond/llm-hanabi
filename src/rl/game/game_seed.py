from __future__ import annotations

from numbers import Integral

import jax
import jax.numpy as jnp

from rl.game.game_seed_contract import (
    GAME_SEED_CONTRACT_VERSION,
    GAME_SEED_PRNG_IMPLEMENTATION,
    MAX_GAME_SEED,
    MIN_GAME_SEED,
    game_seed_contract_metadata,
)


def key_from_game_seed(seed: int) -> jax.Array:
    """Return the JAXMARL reset key for a public Game Seed.

    Args:
        seed: Public unsigned 32-bit Game Seed.

    Returns:
        The JAXMARL reset key for a public Game Seed.
    """

    # Validate the public seed before constructing its dedicated reset key.

    game_seed = _validate_game_seed(seed)
    return jax.random.key(game_seed, impl=GAME_SEED_PRNG_IMPLEMENTATION)


def game_seed_from_run_coordinates(run_seed: int, game_index: int) -> int:
    """Return the public Game Seed at a non-negative offset in a run.

    Args:
        run_seed: First public Game Seed in the run.
        game_index: Non-negative offset from the first game.

    Returns:
        The public Game Seed at a non-negative offset in a run.
    """

    # Reject invalid offsets before deriving the next public seed.

    first_game_seed = _validate_game_seed(run_seed)
    if isinstance(game_index, bool) or not isinstance(game_index, Integral):
        raise ValueError("Game Index must be a non-negative integer.")
    offset = int(game_index)
    if offset < 0:
        raise ValueError("Game Index must be non-negative.")
    return _validate_game_seed(first_game_seed + offset)


def runtime_key_from_game_seed(seed: int) -> jax.Array:
    """Return a deterministic non-reset RNG stream for a Game Seed.

    Args:
        seed: Public unsigned 32-bit Game Seed.

    Returns:
        A deterministic non-reset RNG stream for a Game Seed.
    """

    # Start runtime randomness in a stream separate from environment reset.

    return runtime_key_from_game_seed_key(key_from_game_seed(seed))


def runtime_key_from_game_seed_key(game_seed_key: jax.Array) -> jax.Array:
    """Return a deterministic non-reset RNG stream for a Game Seed key.

    Args:
        game_seed_key: Typed key used at the canonical environment reset boundary.

    Returns:
        A deterministic non-reset RNG stream for a Game Seed key.
    """

    # Fold a fixed tag into the reset key without consuming that key.

    return jax.random.fold_in(game_seed_key, 0)


def keys_from_game_seed_range(first_seed: int, count: int) -> jax.Array:
    """Return Game Seed keys for consecutive public Game Seeds.

    Args:
        first_seed: First public Game Seed in the requested interval.
        count: Number of consecutive game keys to construct.

    Returns:
        Game Seed keys for consecutive public Game Seeds.
    """

    # Validate the whole interval before constructing consecutive typed keys.

    first_game_seed, batch_size = validate_game_seed_range(first_seed, count)

    seeds = jnp.arange(
        first_game_seed,
        first_game_seed + batch_size,
        dtype=jnp.uint32,
    )
    return jax.vmap(
        lambda seed: jax.random.key(seed, impl=GAME_SEED_PRNG_IMPLEMENTATION)
    )(seeds)


def validate_game_seed_range(first_seed: int, count: int) -> tuple[int, int]:
    """Validate a consecutive public Game Seed range.

    Args:
        first_seed: First public Game Seed in the requested interval.
        count: Number of consecutive game keys to construct.

    Returns:
        The normalized first Game Seed and number of games.
    """

    # Check both ends before an unsigned array could wrap around.

    first_game_seed = _validate_game_seed(first_seed)
    if isinstance(count, bool) or not isinstance(count, Integral):
        raise ValueError("Game Seed batch count must be a non-negative integer.")
    batch_size = int(count)
    if batch_size < 0:
        raise ValueError("Game Seed batch count must be non-negative.")
    if batch_size:
        _validate_game_seed(first_game_seed + batch_size - 1)
    return first_game_seed, batch_size


def _validate_game_seed(seed: int) -> int:
    """Validate and normalize one public unsigned 32-bit Game Seed.

    Args:
        seed: Public unsigned 32-bit Game Seed.

    Returns:
        Validated integer Game Seed.
    """

    # Reject booleans and aliases before normalizing the public integer.

    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise ValueError("Game Seed must be an unsigned 32-bit integer.")
    normalized = int(seed)
    if not MIN_GAME_SEED <= normalized <= MAX_GAME_SEED:
        raise ValueError(
            "Game Seed must be an unsigned 32-bit integer "
            f"between {MIN_GAME_SEED} and {MAX_GAME_SEED}."
        )
    return normalized

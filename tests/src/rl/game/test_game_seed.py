from __future__ import annotations

import jax
from jaxmarl import make
import numpy as np
import pytest

from hanabi_live.adapters.jaxmarl_layout import resolve_seeded_initial_layout
from rl.game.game_seed import (
    GAME_SEED_CONTRACT_VERSION,
    GAME_SEED_PRNG_IMPLEMENTATION,
    game_seed_contract_metadata,
    game_seed_from_run_coordinates,
    key_from_game_seed,
    keys_from_game_seed_range,
    runtime_key_from_game_seed,
)


def _hands_from_state(state) -> list[list[tuple[int, int]]]:
    """Read physical card identities from reset authority hands.

    Args:
        state: Unbatched Hanabi authority state.

    Returns:
        Card color and rank pairs in physical seat and hand-slot order.
    """

    # Read physical card identities in their existing seat and hand order.
    hands = []
    for hand in np.asarray(state.player_hands):
        cards = []
        for card in hand:
            flat_index = int(np.argmax(card))
            cards.append(divmod(flat_index, card.shape[1]))
        hands.append(cards)
    return hands


@pytest.mark.jax
def test_game_seed_key_matches_hanabi_live_seeded_layout() -> None:
    """Match the Live deck and seat order from the same public seed."""

    # Match the Live deck and seat order from the same public seed.
    env = make("hanabi")
    layout = resolve_seeded_initial_layout(1300, num_players=2)

    _, state = env.reset(key_from_game_seed(1300))

    assert _hands_from_state(state) == [
        layout.deck_order[: env.hand_size],
        layout.deck_order[env.hand_size : 2 * env.hand_size],
    ]
    assert np.asarray(state.seat_order).tolist() == layout.seat_order


@pytest.mark.jax
def test_game_seed_zero_has_one_five_player_seeded_initial_layout() -> None:
    """Preserve the known five-player layout for Game Seed zero."""

    # Preserve the known five-player layout for Game Seed zero.
    layout = resolve_seeded_initial_layout(0, num_players=5)

    assert layout.seat_order == [2, 3, 1, 0, 4]
    assert layout.deck_order[:20] == [
        (3, 2),
        (2, 4),
        (2, 3),
        (2, 0),
        (1, 1),
        (0, 2),
        (4, 0),
        (2, 0),
        (0, 3),
        (3, 3),
        (3, 2),
        (3, 1),
        (1, 0),
        (4, 1),
        (1, 2),
        (4, 2),
        (1, 3),
        (0, 3),
        (2, 2),
        (4, 2),
    ]


def test_hanabi_live_layout_resolver_rejects_aliased_public_seed() -> None:
    """Reject seeds that would alias after unsigned integer conversion."""

    # Reject seeds that would alias after unsigned integer conversion.
    with pytest.raises(ValueError, match="unsigned 32-bit"):
        resolve_seeded_initial_layout(4_294_967_296, num_players=5)


@pytest.mark.jax
def test_split_before_reset_does_not_match_game_seed_contract() -> None:
    """Distinguish the public reset key from an incorrectly split key."""

    # Distinguish the public reset key from an incorrectly split key.
    env = make("hanabi")
    layout = resolve_seeded_initial_layout(1300, num_players=2)
    _runtime_key, old_reset_key = jax.random.split(key_from_game_seed(1300))

    _, state = env.reset(old_reset_key)

    assert _hands_from_state(state) != [
        layout.deck_order[: env.hand_size],
        layout.deck_order[env.hand_size : 2 * env.hand_size],
    ]
    assert np.asarray(state.seat_order).tolist() != layout.seat_order


def test_game_seed_range_uses_consecutive_public_seeds() -> None:
    """Build each batch key from its consecutive public seed."""

    # Build each batch key from its consecutive public seed.
    keys = keys_from_game_seed_range(1300, 3)

    assert jax.dtypes.issubdtype(keys.dtype, jax.dtypes.prng_key)
    assert repr(jax.random.key_impl(keys)) == "PRNGSpec('threefry2x32')"
    assert np.asarray(jax.random.key_data(keys)).tolist() == [
        np.asarray(jax.random.key_data(key_from_game_seed(1300))).tolist(),
        np.asarray(jax.random.key_data(key_from_game_seed(1301))).tolist(),
        np.asarray(jax.random.key_data(key_from_game_seed(1302))).tolist(),
    ]


@pytest.mark.jax
def test_first_seeded_layout_is_invariant_under_batch_size() -> None:
    """Keep the first physical layout independent of rollout batch size."""

    # Keep the first physical layout independent of rollout batch size.
    env = make("hanabi", num_agents=5)

    _, single_state = jax.vmap(env.reset)(keys_from_game_seed_range(0, 1))
    _, batch_state = jax.vmap(env.reset)(keys_from_game_seed_range(0, 3))

    assert np.array_equal(
        np.asarray(single_state.player_hands[0]),
        np.asarray(batch_state.player_hands[0]),
    )
    assert np.array_equal(
        np.asarray(single_state.deck[0]),
        np.asarray(batch_state.deck[0]),
    )
    assert np.asarray(single_state.seat_order[0]).tolist() == [2, 3, 1, 0, 4]
    assert np.array_equal(
        np.asarray(single_state.seat_order[0]),
        np.asarray(batch_state.seat_order[0]),
    )


def test_game_seed_key_has_versioned_typed_threefry_contract() -> None:
    """Retain the versioned typed Threefry reset-key representation."""

    # Retain the versioned typed Threefry reset-key representation.
    key = key_from_game_seed(0)

    assert GAME_SEED_CONTRACT_VERSION == 1
    assert GAME_SEED_PRNG_IMPLEMENTATION == "threefry2x32"
    assert jax.dtypes.issubdtype(key.dtype, jax.dtypes.prng_key)
    assert repr(jax.random.key_impl(key)) == "PRNGSpec('threefry2x32')"
    assert np.asarray(jax.random.key_data(key)).tolist() == [0, 0]


def test_game_seed_contract_records_pinned_layout_dependencies() -> None:
    """Expose the exact dependencies that determine seeded layouts."""

    # Expose the exact dependencies that determine seeded layouts.
    assert game_seed_contract_metadata(num_players=5) == {
        "contract_version": 1,
        "prng_implementation": "threefry2x32",
        "jax_version": "0.4.33",
        "jaxlib_version": "0.4.33",
        "jaxmarl_revision": "4ac5fbd76f74420341c49ead2fb3ed35e2fde0bc",
        "environment": {
            "name": "hanabi",
            "num_players": 5,
            "shuffle_player_order": True,
        },
        "reset_key_boundary": "direct env.reset(key_from_game_seed(game_seed))",
    }


@pytest.mark.parametrize("game_seed", (-1, 4_294_967_296, 1.5, True))
def test_public_game_seed_rejects_values_outside_uint32(game_seed: object) -> None:
    """Reject noninteger, boolean, negative, and overflowing public seeds.

    Args:
        game_seed: Candidate public seed tested at the validation boundary.
    """

    # Reject noninteger, boolean, negative, and overflowing public seeds.
    with pytest.raises(ValueError, match="unsigned 32-bit"):
        key_from_game_seed(game_seed)  # type: ignore[arg-type]


def test_run_seed_is_the_first_public_game_seed() -> None:
    """Use the run seed as the first game and reject invalid offsets."""

    # Use the run seed as the first game and reject invalid offsets.
    assert game_seed_from_run_coordinates(1300, 7) == 1307

    with pytest.raises(ValueError, match="unsigned 32-bit"):
        game_seed_from_run_coordinates(4_294_967_295, 1)
    with pytest.raises(ValueError, match="non-negative"):
        game_seed_from_run_coordinates(1300, -1)


def test_game_seed_batch_is_validated_without_uint32_aliasing() -> None:
    """Reject an invalid batch before constructing unsigned seed arrays."""

    # Reject an invalid batch before constructing unsigned seed arrays.
    with pytest.raises(ValueError, match="unsigned 32-bit"):
        keys_from_game_seed_range(4_294_967_295, 2)
    with pytest.raises(ValueError, match="non-negative"):
        keys_from_game_seed_range(0, -1)


def test_runtime_rng_stream_does_not_reuse_the_reset_key() -> None:
    """Keep deterministic runtime randomness separate from reset randomness."""

    # Keep deterministic runtime randomness separate from reset randomness.
    reset_key = key_from_game_seed(1300)
    runtime_key = runtime_key_from_game_seed(1300)

    assert repr(jax.random.key_impl(runtime_key)) == "PRNGSpec('threefry2x32')"
    assert not np.array_equal(
        np.asarray(jax.random.key_data(runtime_key)),
        np.asarray(jax.random.key_data(reset_key)),
    )

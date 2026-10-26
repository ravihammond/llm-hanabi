"""Keep original colour-route frames independent across empty and reordered rows."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import provenance, records, support_lanes
from tests.src.rl.conventions.h_group import matching_oracle


def _original_same_colour_routes():
    """Declare two ordinary same-focus Rank3 connection alternatives.

    Returns:
        Current R3 and Y3 routes with their own original first two suppliers.
    """
    # Source 342's colour counter is gone. Current Rank3 alternatives instead
    # require their own R1/R2 or Y1/Y2 prefix on original cards 0 and 1.
    # These are component records, not a claim that a supplied history admitted them.
    old = records.empty_play_routes(())
    return records.make_play_routes(
        old.identities.at[:2].set(jnp.asarray((2, 7), jnp.int8)),
        old.alive.at[:2].set(True),
        old.stage_identity_masks.at[:2, :2].set(jnp.asarray(((1, 2), (32, 64)), jnp.uint32)),
        old.stage_roles.at[:2, :2].set(jnp.asarray(((1, 2), (1, 2)), jnp.uint8)),
        old.candidate_ids.at[:2, 0, 0].set(0).at[:2, 1, 0].set(1), old.conditional)


def _same_colour_route_support(words):
    """Read one independent original frame through the real local lane producer.

    Args:
        words: Eight original domain words followed by two absent workspace slots.

    Returns:
        Supported words and the actual compatible original-alternative flags.
    """
    # The first eight stable IDs preserve the original two four-card hands.
    # Padding has no original ID, identity, physical charge or supplier membership.
    cards = jnp.asarray((0, 1, 2, 3, 4, 5, 6, 7, -1, -1), jnp.int32)
    local = support_lanes.group_views(
        _original_same_colour_routes(), records.empty_save_routes(()), 2, cards,
        jnp.full(50, -1, jnp.int32), words, jnp.zeros((10, 2), jnp.uint32),
        jnp.zeros(10, jnp.bool_), cards >= 0,
        jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32), jnp.uint32(0),
        jnp.uint32(sum(1 << identity for identity in (0, 5, 10, 15, 20))))
    result = provenance.union(jnp.where(local.possible[:, None], local.domains, 0), 0)
    return result, local.possible


_MAPPED = jax.jit(jax.vmap(_same_colour_route_support))


@pytest.mark.jax
def test_original_colour_routes_keep_positive_failed_and_empty_positions_independent():
    """Preserve the original three frames under singleton and permuted execution."""
    # The original Red and Yellow examples each need their matching first two
    # ranks. The third frame has no compatible Rank3 focus, despite being physical.
    foreign = tuple(1 << identity for identity in (15, 16, 17, 18))
    rows = ((1, 2 | 32, 4 | 64, 1 << 20),
            (32, 64 | 1024, 128 | 2048, 1 << 20),
            (1, 32, 64, 1 << 20))
    original = tuple(row + foreign + (0, 0) for row in rows)
    capacity = (3, 2, 2, 2, 1) * 5
    for row in original:
        physical = matching_oracle.support(row, (True,) * 8 + (False,) * 2, capacity)
        assert physical.feasible and physical.masks == row
    domains = jnp.asarray(original, jnp.uint32)
    result, possible = _MAPPED(domains)
    expected = np.asarray(((1, 2, 4, 1 << 20) + foreign + (0, 0),
                           (32, 64, 128, 1 << 20) + foreign + (0, 0), (0,) * 10), np.uint32)
    np.testing.assert_array_equal(result, expected)
    assert possible.any(axis=-1).tolist() == [True, True, False]
    assert possible[:, :2].tolist() == [[True, False], [False, True], [False, False]]
    assert not bool(possible[:, 2:].any())
    assert result.dtype == jnp.uint32

    # Every original row keeps its answer alone or in a different game order.
    # Reusing the same compiled call after all-empty evidence cannot retain counts.
    order = np.asarray((2, 0, 1))
    moved = _MAPPED(domains[order])
    np.testing.assert_array_equal(moved[0], expected[order])
    np.testing.assert_array_equal(moved[1], np.asarray(possible)[order])
    for index in range(3):
        alone = _MAPPED(domains[index:index + 1])
        np.testing.assert_array_equal(alone[0], expected[index:index + 1])
        np.testing.assert_array_equal(alone[1], np.asarray(possible)[index:index + 1])
    empty, inactive = _MAPPED(jnp.zeros_like(domains))
    assert not bool(empty.any()) and not bool(inactive.any())
    repeated = _MAPPED(domains)
    np.testing.assert_array_equal(repeated[0], expected)
    np.testing.assert_array_equal(repeated[1], possible)

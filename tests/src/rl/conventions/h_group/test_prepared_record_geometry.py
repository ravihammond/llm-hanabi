"""Resolve original cards once without losing completion or reader evidence."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import records


def _original_routes():
    """Declare aliases, a passed candidate, and distinct completed stages.

    Returns:
        Original route premises with no claim of public clue admission.
    """
    # The fifth original remains meaningful in this generic component frame.
    # The final zero-role stage contributes readers but no supplier evidence.
    routes = records.empty_play_routes(())
    routes = records.make_play_routes(
        routes.identities.at[0].set(4), routes.alive.at[0].set(True),
        routes.stage_identity_masks.at[0].set(
            jnp.asarray([1, 2, 1, 4], jnp.uint32)),
        routes.stage_roles.at[0].set(jnp.asarray([2, 2, 1, 0], jnp.uint8)),
        routes.candidate_ids.at[0].set(jnp.asarray([
            [49, 49, 7, -1, 2], [7, -1, -1, -1, -1],
            [49, -1, -1, -1, -1], [3, -1, -1, -1, -1]], jnp.int8)),
        routes.conditional)
    return routes.replace(
        candidate_enabled=routes.candidate_enabled.at[0].set(
            jnp.asarray([23, 1, 1, 1], jnp.uint8)),
        cursor=routes.cursor.at[0, 0].set(1),
        done=routes.done.at[0].set(jnp.asarray([False, True, True, True])),
        stage_retired=routes.stage_retired.at[0].set(
            jnp.asarray([False, True, False, True])),
        fulfilled_by=routes.fulfilled_by.at[0].set(
            jnp.asarray([-1, 8, 49, 8], jnp.int8)))


@pytest.mark.jax
def test_geometry_separates_membership_answers_discharge_and_original_readers():
    """Keep present originals in membership independently of response progress."""
    from rl.conventions.h_group import record_geometry

    # IDs 7 and 3 have departed, while ID49 is still at current position one.
    # An external answer by ID8 is weaker than an answer by an enabled original.
    cards = jnp.asarray([0, 49, 2, -1], jnp.int32)
    revealed = jnp.full(50, -1, jnp.int32).at[jnp.asarray([7, 3, 11])].set(
        jnp.asarray([1, 0, 4]))
    lookup = record_geometry.current_positions(cards)
    geometry = jax.jit(record_geometry.prepare_group)(
        _original_routes(), jnp.int32(11), cards, revealed, lookup)

    # These are worked original-card expectations, independent of the packing.
    np.testing.assert_array_equal(geometry.routes.positions[0], [
        [1, 1, 0, 0, 2], [0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0], [0, 0, 0, 0, 0]])
    # The passed first original is still present. Execution readers apply the
    # cursor separately, while identity readers can retain that original member.
    np.testing.assert_array_equal(geometry.routes.flags[0], [19, 64, 97, 0])
    np.testing.assert_array_equal(geometry.reader_bits, [2188, 131072])
    np.testing.assert_array_equal(geometry.supplier_bits, [2180, 131072])
    assert int(geometry.focus_position) == -1
    assert int(geometry.focus_public) == 16
    assert lookup.shape == (50,)
    assert lookup[0] == 1
    assert lookup[49] == 2
    assert lookup[7] == 0

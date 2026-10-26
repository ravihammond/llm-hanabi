"""Keep local focus alternatives separate from original deferred instructions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import provenance, records, role_projection, support_lanes


def _focus_group(deferred):
    """Declare one R2/Y2 focus with an optional original conditional R1 stage.

    Args:
        deferred: Keep the R2 alternative's original pending conditional stage.

    Returns:
        Current PlayRoutes and empty SaveRoutes for the supplied local group.
    """
    # This source originally supplied route premises directly. Retain its two
    # focus identities in one group without inventing an interpretation bank.
    routes = records.empty_play_routes(())
    routes = records.make_play_routes(
        routes.identities.at[:2].set(jnp.asarray((1, 6), jnp.int8)),
        routes.alive.at[:2].set(True),
        routes.stage_identity_masks.at[0, 0].set(1 if deferred else 0),
        routes.stage_roles.at[0, 0].set(3 if deferred else 0),
        routes.candidate_ids.at[0, 0, 0].set(0 if deferred else -1),
        routes.conditional.at[0, 0].set(deferred))
    return routes, records.empty_save_routes(())


@pytest.mark.jax
@pytest.mark.parametrize("deferred", (False, True), ids=("none", "pending-conditional"))
def test_focus_union_keeps_the_original_unissued_conditional_stage(deferred):
    """Retain both focus meanings without manufacturing a required response.

    Args:
        deferred: Original NONE versus pending conditional-Finesse control.
    """
    # Source conditional_rules252 supplies exactly these local domains. Removed
    # whole-frame completeness and chosen-witness results are not recreated.
    routes, saves = _focus_group(deferred)
    original = [np.asarray(value).copy() for value in jax.tree.leaves(routes)]
    cards = jnp.arange(5, dtype=jnp.int32)
    support = jnp.asarray((33, 32, 66, 1024, 32768), jnp.uint32)
    playable = jnp.uint32(sum(1 << identity for identity in (0, 5, 10, 15, 20)))
    views = support_lanes.group_views(
        routes, saves, 2, cards, jnp.full((50,), -1, jnp.int32), support,
        provenance.card_bits(cards), jnp.asarray((False, False, True, False, False)),
        jnp.ones((5,), jnp.bool_), jnp.asarray((3, 2, 2, 2, 1) * 5),
        jnp.uint32(0), playable)
    assert views.possible.tolist() == [True, True] + [False] * 8
    assert views.domains[:2, 2].tolist() == [2, 64]
    shared = provenance.union(jnp.where(views.possible[:, None], views.domains, 0), 0)
    assert int(shared[2]) == 66
    windows = jnp.broadcast_to(support, views.domains.shape)
    roles, ready = role_projection.group_laws(
        routes, saves, 2, cards, shared, views.domains, views.possible, windows, playable)
    assert int(roles[2, 0]) == 66
    assert ready[:, 1:3].tolist() == [[0, 0]] * 5

    # Reading a deferred meaning does not erase its original candidate or turn
    # that candidate into an unconditional duty merely because it is possible.
    assert int(routes.stage_roles[0, 0]) == (3 if deferred else 0)
    assert routes.candidate_ids[0, 0].tolist() == [0 if deferred else -1] + [-1] * 4
    assert bool(routes.conditional[0, 0]) is deferred
    assert not bool(routes.done[0, 0])
    assert not bool(routes.stage_retired[0, 0])
    for before, after in zip(original, jax.tree.leaves(routes), strict=True):
        np.testing.assert_array_equal(before, after)

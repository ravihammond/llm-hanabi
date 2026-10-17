"""Keep target and blocker paired when reducing original response conditions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import record_geometry, records, role_projection


def _conditional_alternatives(shared_blocker, keep_save):
    """Declare two conditional alternatives naming one common final supplier.

    Args:
        shared_blocker: Give both alternatives the same earlier original.
        keep_save: Admit a stage-free Save counterexample in the same group.

    Returns:
        Original routes, Save records, and their separately declared domains.
    """
    # These are component premises, not an asserted public clue history. The
    # target is original3; the two meanings may disagree about its blocker.
    routes = records.empty_play_routes(())
    candidates = routes.candidate_ids.at[:2, 0, :2].set(jnp.asarray(
        [[1, 3], [1 if shared_blocker else 2, 3]], jnp.int8))
    routes = records.make_play_routes(
        routes.identities.at[:2].set(jnp.asarray([1, 6], jnp.int8)),
        routes.alive.at[:2].set(True),
        routes.stage_identity_masks.at[:2, 0].set(1),
        routes.stage_roles.at[:2, 0].set(3), candidates,
        routes.conditional.at[:2, 0].set(True))
    saves = records.empty_save_routes(())
    saves = records.make_save_routes(
        saves.identities.at[0].set(1), saves.kinds.at[0].set(4),
        saves.alive.at[0].set(keep_save))
    support = jnp.asarray([66, 1, 1, 1], jnp.uint32)
    domains = jnp.broadcast_to(support, (10, 4))
    domains = domains.at[0, 0].set(2).at[1, 0].set(64).at[5, 0].set(2)
    return routes, saves, support, domains


@pytest.mark.jax
@pytest.mark.parametrize(
    "shared_blocker,keep_save", ((True, False), (False, False), (True, True)),
    ids=("same-original-blocker", "different-blockers", "save-counterexample"))
def test_sparse_owner_conditions_match_original_dense_pair_words(
        shared_blocker, keep_save):
    """Require the same original pair in every compatible alternative.

    Args:
        shared_blocker: Whether both Play alternatives name the same blocker.
        keep_save: Whether a compatible Save removes the conditional guarantee.
    """
    # Prepare public geometry independently of every lane's current domains.
    routes, saves, support, domains = _conditional_alternatives(
        shared_blocker, keep_save)
    cards = jnp.arange(4, dtype=jnp.int32)
    focus = jnp.int32(0)
    possible = jnp.concatenate((routes.alive, saves.alive))
    geometry = record_geometry.prepare_group(
        routes, focus, cards, jnp.full(50, -1, jnp.int32),
        record_geometry.current_positions(cards))
    arguments = (routes, saves, focus, cards, support, domains, possible,
                 domains, jnp.uint32(0))
    dense = jax.jit(role_projection.group_condition_words)(*arguments)
    indices = jnp.asarray([3, 2], jnp.int32)
    sparse = jax.jit(role_projection.group_conditions)(
        *arguments, target_indices=indices, geometry=geometry)

    # A different blocker or a Save is a counterexample, even though each
    # Play alternative individually describes a conditional final supplier.
    expected = np.zeros((4, 4), dtype=np.uint32)
    expected[3, 1] = int(shared_blocker and not keep_save)
    np.testing.assert_array_equal(dense, expected)
    np.testing.assert_array_equal(
        sparse, np.any(expected[[3, 2]] != 0, axis=-1))
    np.testing.assert_array_equal(sparse, jnp.any(dense[indices] != 0, axis=-1))

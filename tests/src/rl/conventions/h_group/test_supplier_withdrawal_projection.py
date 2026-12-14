"""Release corrected suppliers consistently in full and compact local views."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import (
    clue_sources, lane_closure, lane_compact, lane_stages, provenance,
    record_geometry, record_program, records, scope_records, support_lanes,
)


def _completed_prompt(membership):
    """Declare a W3 focus whose W2 prerequisite was completed by another card.

    Args:
        membership: Original enabled byte, including explicit withdrawal.

    Returns:
        One original Prompt route with its real external answering ID retained.
    """
    # These are local component premises, not a claim about clue admission.
    # Bob's original7 was the supplier; Alice's original27 actually played W2.
    old = records.empty_play_routes(())
    routes = records.make_play_routes(
        old.identities.at[0].set(17), old.alive.at[0].set(True),
        old.stage_identity_masks.at[0, 0].set(1 << 16),
        old.stage_roles.at[0, 0].set(2),
        old.candidate_ids.at[0, 0, 0].set(7), old.conditional)
    return routes.replace(
        candidate_enabled=routes.candidate_enabled.at[0, 0].set(membership),
        done=routes.done.at[0, 0].set(True),
        stage_retired=routes.stage_retired.at[0, 0].set(True),
        fulfilled_by=routes.fulfilled_by.at[0, 0].set(27))


def _original_scope():
    """Keep an uncertain supplier and focus beside one fixed visible card.

    Returns:
        Independent local domains, public progress and physical copy counts.
    """
    # Compact execution carries only the first two concealed positions. The
    # visible Y3 stays outside that workspace and must remain unchanged.
    cards = jnp.asarray([7, 21, 12], jnp.int32)
    words = jnp.asarray([(1 << 11) | (1 << 16),
                         (1 << 17) | (1 << 18), 1 << 7], jnp.uint32)
    hidden = jnp.asarray([True, True, False])
    bits = provenance.card_bits(cards)
    return scope_records.ScopeInputs(
        cards, jnp.full(50, -1, jnp.int8).at[27].set(16), words, words,
        jnp.zeros(3, jnp.uint32), jnp.zeros(3, jnp.bool_), bits, hidden, hidden,
        jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32),
        jnp.uint32((1 << 15) | (1 << 16)),
        jnp.uint32(sum(1 << identity for identity in (0, 5, 10, 17, 20))), bits)


def _project(routes, scope, geometry):
    """Read the same original through full-card and concealed-card consumers.

    Args:
        routes: Original Prompt record with the supplied membership state.
        scope: Independent original card domains and public facts.
        geometry: Prepared positions, or None to exercise generic readers.

    Returns:
        Full and compact views plus the compact scope update.
    """
    # Prepared execution uses packed operands; the generic path retains the
    # original arrays. Both must derive the same actual identity restrictions.
    operands = routes if geometry is None else record_program.prepare(routes)
    lookup = record_geometry.current_positions(scope.cards)
    saves = records.empty_save_routes(())
    full = support_lanes.group_views(
        operands, saves, jnp.int32(21), scope.cards, scope.revealed, scope.raw,
        scope.original_dependencies, scope.strong, scope.hidden, scope.capacity,
        scope.dead, scope.playable, lookup=lookup, geometry=geometry)
    indices = jnp.arange(2, dtype=jnp.int32)
    stages = lane_stages.prepare(indices, scope.cards)
    closure = lane_closure.prepare(
        indices, scope.cards, scope.raw, scope.strong, scope.hidden,
        scope.capacity, scope.dead)
    compact = lane_compact.views(
        operands, saves, jnp.int32(21), scope.cards, scope.revealed, scope.raw,
        scope.playable, lookup, geometry, stages, closure)
    result, _ = lane_compact.meet(
        compact, scope.raw, scope.original_dependencies,
        jnp.asarray([1 << 21, 0], jnp.uint32), True, stages)
    return full, compact, result


@jax.jit
def _sources(routes, scope, geometry):
    """Read supplier certificates through the same optional prepared geometry.

    Args:
        routes: Original route and its retained stage history.
        scope: Original words, visibility and independent reader evidence.
        geometry: Prepared positions, or None for generic supplier reads.

    Returns:
        Production supplier certificates and their complete provenance fields.
    """
    # Withdrawal must remove source evidence as well as the displayed duty.
    operands = routes if geometry is None else record_program.prepare(routes)
    return clue_sources.group_proofs(
        operands, records.empty_save_routes(()), jnp.int32(21), scope.cards, scope.revealed,
        scope.raw, scope.raw, scope.ground, scope.original_dependencies,
        scope.hidden, scope.owned, scope.original_dependencies, scope.playable,
        geometry=geometry)


@pytest.mark.jax
@pytest.mark.parametrize("membership,possible,supplier", (
    (0, False, 0), (32, True, 0), (1, True, 1 << 16),
), ids=("disabled-original", "withdrawn-supplier", "retained-original"))
def test_supplier_withdrawal_preserves_focus_across_projection_paths(
        membership, possible, supplier):
    """Distinguish correction from missing evidence without retaining a duty.

    Args:
        membership: Disabled, explicitly withdrawn, or enabled original window.
        possible: Hand-worked compatibility of the retained W3 interpretation.
        supplier: Hand-worked W2 certificate, or zero when no original certifies it.
    """
    # Every case has the same physical domains and external successful W2.
    # Only explicit correction releases the old supplier while preserving W3.
    routes, scope = _completed_prompt(membership), _original_scope()
    lookup = record_geometry.current_positions(scope.cards)
    geometry = record_geometry.prepare_group(
        routes, jnp.int32(21), scope.cards, scope.revealed, lookup)
    expected_bob = supplier or int(scope.raw[0])
    expected = [expected_bob, 1 << 17, 1 << 7] if possible else scope.raw.tolist()
    for prepared in (None, geometry):
        full, compact, result = _project(routes, scope, prepared)
        np.testing.assert_array_equal(full.possible, [possible] + [False] * 9)
        np.testing.assert_array_equal(compact.possible, full.possible)
        np.testing.assert_array_equal(compact.certified, full.certified)
        np.testing.assert_array_equal(compact.domains[compact.possible],
                                      full.domains[full.possible, :2])
        np.testing.assert_array_equal(result, expected)
        proofs = _sources(routes, scope, prepared)
        np.testing.assert_array_equal(proofs.masks, [supplier, 0, 0])
        if not supplier:
            assert not bool(proofs.established.any())
            assert not bool(proofs.dependencies.any())
            assert not bool(proofs.readers.any())

    # The corrected stage is discharged without claiming an original answer.
    # Its stale suppliers also disappear from prepared reader provenance.
    assert not bool(record_geometry.answered(routes).any())
    assert int(geometry.routes.flags[0, 0]) == (64 if membership == 32 else membership)
    readers = (1 << 21) | ((1 << 7) if membership == 1 else 0)
    np.testing.assert_array_equal(geometry.reader_bits, [readers, 0])
    np.testing.assert_array_equal(geometry.supplier_bits, [readers, 0])
    assert int(routes.candidate_ids[0, 0, 0]) == 7
    assert int(routes.fulfilled_by[0, 0]) == 27

    # The spare-bit encoding preserves both retained bytes and lossless packing.
    program = record_program.prepare(routes)
    assert sum(value.nbytes for value in jax.tree.leaves(routes)) == 345
    assert sum(value.nbytes for value in program) == 170
    np.testing.assert_array_equal(program.candidate_enabled, routes.candidate_enabled)

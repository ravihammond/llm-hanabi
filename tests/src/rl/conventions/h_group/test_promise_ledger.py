# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve supplier meanings when idle prerequisite stages are skipped."""

import functools
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import group_choices
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import promise_ledger
from rl.conventions.h_group import promise_records


def _ledger_fixture(case):
    """Build ordered suppliers with a stage hole and retained absent candidates.

    Args:
        case: Inactive, completed, or unfinished supplier records.

    Returns:
        Two games with distinct observer memberships and four prerequisite stages.
    """
    # Prompt protects card zero before the later Play checks its useful promise.
    hands = jnp.asarray([[[0, 1, -1], [2, 3, -1]],
                         [[4, 5, -1], [6, 7, -1]]], jnp.int8)
    kinds = jnp.zeros((2, 4, 4), jnp.int8)
    kinds = kinds.at[:, 0, 0].set(hsm_types.RouteKind.PROMPT)
    kinds = kinds.at[:, 1, 2].set(hsm_types.RouteKind.PLAY)
    kinds = kinds.at[:, 2, 3].set(hsm_types.RouteKind.FINESSE)
    kinds = kinds.at[:, 3, 0].set(hsm_types.RouteKind.PROMPT)
    candidates = jnp.full((2, 4, 4, 3), -1, jnp.int8)
    candidates = candidates.at[:, :2, :, 0].set(hands[:, 0, 0, None, None])
    candidates = candidates.at[:, 2, :, 0].set(hands[:, 0, 1, None])
    membership = jnp.asarray([[1, 1, 5, 1], [2, 2, 6, 2]], jnp.uint32)
    counts = jnp.broadcast_to(jnp.asarray([1, 3, 4, 1], jnp.int8), (2, 4))
    cursors = jnp.broadcast_to(jnp.asarray([0, 2, 3, 0], jnp.int8), (2, 4))
    if case == "inactive":
        membership = jnp.zeros_like(membership)
    if case == "finished":
        cursors = counts

    # Unused candidate coordinates retain real geometry, including both -1 slots.
    return SimpleNamespace(
        hand_card_ids=hands, route_variant_bits=membership,
        route_group_id=jnp.broadcast_to(jnp.arange(4, dtype=jnp.int16), (2, 4)),
        route_focus_card_id=jnp.broadcast_to(hands[:, 1, 0, None], (2, 4)),
        route_identity_mask=jnp.ones((2, 4), jnp.uint32),
        route_final_kind=jnp.full((2, 4), hsm_types.RouteKind.PLAY, jnp.int8),
        route_cursor=cursors, route_prerequisite_count=counts,
        route_prerequisite_kinds=kinds,
        route_prerequisite_identity_masks=jnp.full((2, 4, 4), 2, jnp.uint32),
        route_candidate_card_ids=candidates,
        route_candidate_indices=jnp.zeros((2, 4, 4), jnp.int8),
        route_candidate_counts=jnp.ones((2, 4, 4), jnp.int8),
        good_touch_card_id=hands[:, 1, :1],
        good_touch_variant_bits=jnp.full((2, 1), 7, jnp.uint32),
        good_touch_identity_mask=jnp.ones((2, 1), jnp.uint32),
        good_touch_evidence_kind=jnp.full(
            (2, 1), int(hsm_types.EvidenceKind.STRONG_POSITIVE), jnp.int8
        ),
    )


def _full_traversal(memberships, apply_row, initial):
    """Visit every original coordinate, including all inactive stages and records.

    Args:
        memberships: Activity array supplying the original final-axis capacity.
        apply_row: Existing update for one original coordinate.
        initial: Original accumulated result.

    Returns:
        The result of the original fixed-capacity traversal.
    """
    # Preserve production updates while independently restoring the old loop bound.
    return jax.lax.fori_loop(0, memberships.shape[-1], apply_row, initial)


def _project_ledger(state, membership, defer):
    """Trace the ledger with dynamic memberships and fixed fixture geometry.

    Args:
        state: Fixture record bank and hands.
        membership: Dynamic per-Route observer bitsets.
        defer: Whether conditional prerequisites await a complete explanation.

    Returns:
        The complete ledger before any target-specific omission.
    """
    # Trace the implementation directly so the oracle can change only its iterator.
    fields = dict(vars(state), route_variant_bits=membership)
    return promise_ledger.build_ledger.__wrapped__(
        SimpleNamespace(**fields), 3, defer_conditional=defer
    )


def _reference_activation(
    original, defer, state, membership, remaining, raw, prepared_candidates=None,
):
    """Retain the original zero-membership traversal as an independent oracle.

    Args:
        original: Supplier activation before installing this reference wrapper.
        defer: Whether the original traversal receives zero membership.
        state: Fixture record bank and hands.
        membership: Dynamic supplier memberships.
        remaining: Unfinished prerequisite flags.
        raw: Direct meanings before supplier activation.
        prepared_candidates: Optional unchanged supplier geometry.

    Returns:
        Full traversal results, including inactive candidate geometry.
    """
    # Exercise every old stage even when production now skips the whole loop.
    if defer:
        membership = jnp.zeros_like(membership)
    return original(state, membership, remaining, raw, prepared_candidates)


def _assert_ledger_geometry(actual, expected, defer):
    """Check retained geometry or the explicitly empty deferred representation.

    Args:
        actual: Production ledger with inactive geometry omitted.
        expected: Full-stage reference ledger retaining all original coordinates.
        defer: Whether production represents every supplier stage as deferred.
    """
    # Deferred geometry is structurally empty; final promise equality is checked
    # separately against the reference that still visits every original stage.
    if defer:
        for name in (
            "candidate_bits", "candidate_cards", "candidate_valid", "required_masks"
        ):
            assert getattr(actual, name).shape[1] == 0
        for name in ("supplier_active", "absent_supplier_active"):
            assert getattr(actual, name).shape[2] == 0
        return

    # Nondeferred ledgers retain every active candidate's original coordinates.
    observed_geometry = jnp.any(
        actual.supplier_active | actual.absent_supplier_active, axis=1
    )
    np.testing.assert_array_equal(
        jnp.where(observed_geometry, actual.candidate_bits, 0),
        jnp.where(observed_geometry, expected.candidate_bits, 0),
    )
    comparable = actual._replace(candidate_bits=expected.candidate_bits)
    for observed, wanted in zip(jax.tree.leaves(comparable), jax.tree.leaves(expected)):
        np.testing.assert_array_equal(observed, wanted)


@pytest.mark.jax
@pytest.mark.parametrize("case", ["inactive", "finished", "ordered_holes"])
@pytest.mark.parametrize("defer", [False, True])
def test_active_stages_preserve_complete_ledger(case, defer, monkeypatch):
    """Preserve observed geometry, ordered activation, and omitted-target meanings.

    Args:
        case: Records with no active stages or ordered suppliers around a hole.
        defer: Whether to defer conditional supplier groups.
        monkeypatch: Fixture restoring the original traversal after comparison.
    """
    # A full traversal supplies independent geometry even for unused stages.
    state = _ledger_fixture(case)
    actual = jax.jit(lambda bits: _project_ledger(state, bits, defer))(
        state.route_variant_bits
    )
    monkeypatch.setattr(promise_records, "apply_active_records", _full_traversal)
    monkeypatch.setattr(
        promise_ledger, "_activate_supplier_stages",
        functools.partial(
            _reference_activation, promise_ledger._activate_supplier_stages, defer
        ),
    )
    expected = jax.jit(lambda bits: _project_ledger(state, bits, False))(
        state.route_variant_bits
    )
    _assert_ledger_geometry(actual, expected, defer)

    # Normal and absent-direct omission retain the same promises and restrictions.
    for target in (None, jnp.asarray([-1, -1]), jnp.asarray([0, 4])):
        observed = promise_ledger.derive_promises(actual, target)
        wanted = promise_ledger.derive_promises(expected, target)
        for left, right in zip(jax.tree.leaves(observed), jax.tree.leaves(wanted)):
            np.testing.assert_array_equal(left, right)
    assert bool(jnp.any(expected.candidate_bits != 0))
    if case == "ordered_holes" and not defer:
        assert bool(actual.supplier_active[0, 0, 0, 0])
        assert bool(actual.supplier_active[0, 0, 2, 1])


@pytest.mark.jax
@pytest.mark.parametrize("defer", [False, True])
def test_prepared_promises_preserve_changing_route_choices(defer):
    """Reuse original facts and geometry while recomputing each Route meaning.

    Args:
        defer: Whether supplier obligations await a complete choice.
    """
    # Original facts and geometry remain fixed while choices activate suppliers.
    state = _ledger_fixture("ordered_holes")
    initial = promise_ledger.prepare_promises(state, 3)

    def project(membership, cursors, prepared):
        """Compile one changing Route selection from the same original facts.

        Args:
            membership: Selected Route memberships for each game.
            cursors: Current stages, which can finish previously active routes.
            prepared: Original facts and geometry, or ordinary preparation.

        Returns:
            Complete ledger with this selection's supplier activation.
        """
        # Choices disable Routes or finish stages while original geometry stays fixed.
        selected = SimpleNamespace(**dict(
            vars(state), route_variant_bits=membership, route_cursor=cursors
        ))
        return promise_ledger.build_ledger.__wrapped__(
            selected, 3, defer_conditional=defer, initial_promises=prepared
        )

    compile_ledger = jax.jit(project)
    choices = (
        (state.route_variant_bits, state.route_cursor),
        (state.route_variant_bits.at[:, 0].set(0), state.route_cursor),
        (jnp.zeros_like(state.route_variant_bits), state.route_cursor),
        (state.route_variant_bits, state.route_prerequisite_count),
    )
    for membership, cursors in choices:
        actual = compile_ledger(membership, cursors, initial)
        expected = compile_ledger(membership, cursors, None)
        for left, right in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
            np.testing.assert_array_equal(left, right)

        # Reusing facts must also preserve absent and real-card omission behavior.
        for target in (None, jnp.asarray([-1, -1]), jnp.asarray([0, 4])):
            observed = promise_ledger.derive_promises(actual, target)
            wanted = promise_ledger.derive_promises(expected, target)
            for left, right in zip(jax.tree.leaves(observed), jax.tree.leaves(wanted)):
                np.testing.assert_array_equal(left, right)


def _focus_choice_fixture(case):
    """Build shared, separate-focus, and legacy groups for complete-choice checks.

    Args:
        case: A connected group, wholly forced group, or partially forced group.

    Returns:
        One-game record bank and the original forced-Route mask.
    """
    # Two alternatives share a focus; another focus and legacy record stay separate.
    original = _ledger_fixture("ordered_holes")
    fields = {name: value[:1] for name, value in vars(original).items()}
    fields.update(
        route_group_id=jnp.asarray([[0, 0, 0, -1]], jnp.int16),
        route_focus_card_id=jnp.asarray([[2, 2, 3, 2]], jnp.int8),
        route_identity_mask=jnp.asarray([[1, 2, 4, 3]], jnp.uint32),
        route_variant_bits=jnp.ones((1, 4), jnp.uint32),
        route_cursor=jnp.zeros((1, 4), jnp.int8),
        route_prerequisite_count=jnp.zeros((1, 4), jnp.int8),
        good_touch_identity_mask=jnp.full((1, 1), hsm_types.FULL_IDENTITY_MASK),
    )
    forced = jnp.asarray([
        case in ("whole", "partial"), case in ("whole", "partial_later"), False, False
    ])
    if case == "connected":
        # A ready alternative shares its clue with an unfinished Prompt.
        fields["route_prerequisite_count"] = fields["route_prerequisite_count"].at[0, 1].set(1)
        fields["route_prerequisite_kinds"] = fields["route_prerequisite_kinds"].at[0, 1, 0].set(
            hsm_types.RouteKind.PROMPT
        )
    return SimpleNamespace(**fields), forced


@pytest.mark.jax
@pytest.mark.parametrize("case", ["connected", "whole", "partial", "partial_later"])
@pytest.mark.parametrize("reuse_original", [False, True])
def test_prepared_focus_unions_preserve_complete_choices(case, reuse_original):
    """Preserve every focus and omission result for complete and partial groups.

    Args:
        case: Connection-led, wholly forced, or partially forced alternatives.
        reuse_original: Whether independent planning already prepared the full unions.
    """
    # Decode real choices before comparing prepared and ordinary promise compilation.
    state, forced = _focus_choice_fixture(case)
    cards = state.hand_card_ids[0].reshape(-1)
    domains = jnp.where(cards >= 0, hsm_types.FULL_IDENTITY_MASK, jnp.uint32(0))
    physical = jnp.full(state.hand_card_ids.shape[1:], hsm_types.FULL_IDENTITY_MASK)
    plan = group_choices.prepare_choices(state, cards, domains, physical, forced_choices=forced)
    prepared = promise_ledger.prepare_promises(state, 1)
    if reuse_original:
        # The first two rows share identities; the other focus and legacy row do not.
        original = jnp.asarray([[[3, 3, 4, 3]]], jnp.uint32)
        prepared = promise_ledger.prepare_choice_promises(
            state, prepared, plan, original_focus_masks=original
        )
    else:
        prepared = promise_ledger.prepare_choice_promises(state, prepared, plan)
    assert bool(prepared.focus_masks_valid) == (case in ("connected", "whole"))

    def project(selected, initial):
        """Compile the entire ledger for one decoded original Route choice.

        Args:
            selected: Routes belonging to this complete interpretation.
            initial: Prepared original evidence or ordinary compilation.

        Returns:
            Complete ledger with focus restrictions, note roles, and suppliers.
        """
        # Only membership changes; the original clue meanings remain intact.
        chosen = SimpleNamespace(**dict(
            vars(state), route_variant_bits=selected[None].astype(jnp.uint32)
        ))
        return promise_ledger.build_ledger.__wrapped__(
            chosen, 1, defer_conditional=False, initial_promises=initial
        )

    compile_ledger = jax.jit(project)
    decode = jax.jit(lambda cursor: group_choices.decode_choice(state, plan, cursor))
    cursor = group_choices.first_choice(plan)
    assert int(plan.count) == (1 if case == "partial_later" else 2)
    while int(cursor.combination) < int(plan.count):
        selected, _, _, counts, _ = decode(cursor)
        actual, expected = compile_ledger(selected, prepared), compile_ledger(selected, None)
        expected_focus = (3 if case == "partial" else 1, 2)[int(cursor.combination)]
        assert int(actual.raw.local_masks[0, 0, 1, 0]) == expected_focus
        for left, right in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
            np.testing.assert_array_equal(left, right)
        for target in (None, jnp.asarray([-1]), jnp.asarray([2])):
            observed = promise_ledger.derive_promises(actual, target)
            wanted = promise_ledger.derive_promises(expected, target)
            for left, right in zip(jax.tree.leaves(observed), jax.tree.leaves(wanted)):
                np.testing.assert_array_equal(left, right)
        cursor = group_choices.next_choice(cursor, counts)


@pytest.mark.jax
@pytest.mark.parametrize("case", ["connected", "whole", "partial", "partial_later"])
def test_original_focus_unions_preserve_independent_omissions(case):
    """Reuse unchanged original unions before applying any target omission.

    Args:
        case: Original connected or forced membership, before selecting a choice.
    """
    # Independent planning sees every original member, including partial groups.
    state, _ = _focus_choice_fixture(case)
    prepared = promise_ledger.prepare_promises(state, 1)._replace(
        focus_masks=jnp.asarray([[[3, 3, 4, 3]]], jnp.uint32),
        focus_masks_valid=True,
    )
    compile_ledger = jax.jit(functools.partial(
        promise_ledger.build_ledger.__wrapped__, state, 1, defer_conditional=True
    ))
    actual = compile_ledger(initial_promises=prepared)
    expected = compile_ledger(initial_promises=None)
    for left, right in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        np.testing.assert_array_equal(left, right)

    # Omission removes its own direct restriction after the full group union.
    for target in (None, jnp.asarray([-1]), jnp.asarray([2]), jnp.asarray([3])):
        observed = promise_ledger.derive_promises(actual, target)
        wanted = promise_ledger.derive_promises(expected, target)
        for left, right in zip(jax.tree.leaves(observed), jax.tree.leaves(wanted)):
            np.testing.assert_array_equal(left, right)


@pytest.mark.jax
@pytest.mark.parametrize("case", ("original", "duplicates", "window", "high_card"))
def test_prepared_supplier_geometry_keeps_original_hand_position_bits(case):
    """Preserve duplicate candidates, absent slots, and high Stable Card IDs.

    Args:
        case: Original candidates or a repeated candidate with a retained window.
    """
    # Both games have absent slots at positions two and five, whose union is 36.
    state = _ledger_fixture("ordered_holes")
    if case != "original":
        first = state.hand_card_ids[:, 0, 0]
        state.route_candidate_card_ids = state.route_candidate_card_ids.at[:, 0, 0].set(
            jnp.stack((first, first, jnp.full_like(first, -1)), axis=-1)
        )
        state.route_candidate_counts = state.route_candidate_counts.at[:, 0, 0].set(3)
    if case == "window":
        # Only the repeated real card remains; the absent candidate is outside the window.
        state.route_candidate_indices = state.route_candidate_indices.at[:, 0, 0].set(1)
        state.route_candidate_counts = state.route_candidate_counts.at[:, 0, 0].set(2)
    if case == "high_card":
        # Numeric Stable IDs never change which original hand positions are supplied.
        first = state.hand_card_ids[:, 0, 0]
        state.hand_card_ids = state.hand_card_ids.at[:, 0, 0].set(49)
        state.route_candidate_card_ids = jnp.where(
            state.route_candidate_card_ids == first[:, None, None, None],
            jnp.int8(49), state.route_candidate_card_ids,
        )
    prepared = promise_ledger.prepare_promises(state, 3)
    expected = 37 if case in ("duplicates", "high_card") else 1
    assert prepared.candidate_bits[0, :, 0].tolist() == [expected, expected]
    assert prepared.candidate_bits[0, :, 3].tolist() == [36, 36]
    assert prepared.candidate_bits[2, :, 1].tolist() == [1, 1]
    assert prepared.candidate_bits[3, :, 2].tolist() == [2, 2]
    assert not bool(jnp.any(prepared.candidate_bits[1]))

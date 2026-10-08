"""Bounded propagation preserves ambiguity and composes retained evidence."""

from typing import NamedTuple
import itertools

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import identity_relationships as records
from rl.conventions.h_group import relationship_propagation as propagation
from rl.conventions.h_group.hsm_types import RouteKind


class Storage(NamedTuple):
    """Supply the existing record writer's compact storage contract."""

    hand_card_ids: object
    relation_words: object
    capacity_overflow: object

    def replace(self, **fields):
        """Return immutable storage with the supplied fields replaced.

        Args:
            **fields: Named storage fields to replace.

        Returns:
            The same storage contract with the requested values.
        """
        return self._replace(**fields)


def _storage():
    """Create two hands and the existing fixed removal-indexed record bank.

    Returns:
        Empty compact storage with ten Stable Card IDs.
    """
    return Storage(jnp.arange(10).reshape(1, 2, 5),
                   records.empty_relationships(1, 2), jnp.asarray([False]))


def _insert(state, kind, event, slots, identities=1):
    """Write an observer-one relationship through its production encoder.

    Args:
        state: Existing compact storage.
        kind: Coverage, equality or paired exclusion.
        event: Original event coordinate.
        slots: Original observer-one cohort positions.
        identities: Packed required identity or identity pair.

    Returns:
        Storage containing the new relationship.
    """
    sources = jnp.zeros((1, 2, 5), bool).at[0, 1, jnp.asarray(slots)].set(True)
    args = dict(removed_card_id=jnp.asarray([event]), actor=jnp.asarray([0]),
                sources=sources, enabled=jnp.asarray([[False, True]]))
    if kind == "equal":
        return records.insert_equality(state, **args)
    writer = records.insert_coverage if kind == "coverage" else records.insert_nand
    return writer(state, identities=jnp.asarray([identities], jnp.uint32), **args)


def _run(state, masks, passes=4):
    """Read the public kernel with no visible supplier and five unknown cards.

    Args:
        state: Existing compact relationship storage.
        masks: Observer-one identity masks.
        passes: Fixed propagation budget.

    Returns:
        Narrowed domains and local feasibility.
    """
    return propagation.propagate(
        state.relation_words[0], state.hand_card_ids[0, 1],
        jnp.asarray(masks, jnp.uint32), jnp.int32(1),
        jnp.full((5,), -1, jnp.int32), jnp.zeros((5,), jnp.uint32), passes=passes,
    )


@pytest.mark.jax
def test_four_passes_propagate_an_equality_chain_in_either_record_order():
    """A known identity reaches every linked card without trying any hands."""
    state = _storage()
    for event, pair in enumerate(((3, 4), (2, 3), (1, 2), (0, 1))):
        state = _insert(state, "equal", event, pair)
    one, feasible = _run(state, [1, 3, 3, 3, 3], passes=1)
    assert bool(feasible)
    assert one.tolist() == [1, 1, 3, 3, 3]
    masks, feasible = _run(state, [1, 3, 3, 3, 3])
    assert bool(feasible)
    assert masks.tolist() == [1, 1, 1, 1, 1]
    reversed_state = state.replace(relation_words=state.relation_words[:, ::-1])
    assert _run(reversed_state, [1, 3, 3, 3, 3])[0].tolist() == masks.tolist()


@pytest.mark.jax
def test_coverage_waits_for_evidence_then_forces_the_last_supplier():
    """Two possible suppliers remain ambiguous until another fact rules one out."""
    state = _insert(_storage(), "coverage", 0, (0, 1))
    assert _run(state, [3, 3, 4, 8, 16])[0].tolist() == [3, 3, 4, 8, 16]
    assert _run(state, [2, 3, 4, 8, 16])[0].tolist() == [2, 1, 4, 8, 16]


@pytest.mark.jax
def test_exclusion_propagates_only_after_one_identity_becomes_certain():
    """A retained cross-identity exclusion never chooses an arbitrary branch."""
    state = _insert(_storage(), "nand", 0, (0, 1), identities=3)
    assert _run(state, [3, 3, 4, 8, 16])[0].tolist() == [3, 3, 4, 8, 16]
    assert _run(state, [1, 3, 4, 8, 16])[0].tolist() == [1, 1, 4, 8, 16]


@pytest.mark.jax
def test_batched_games_keep_independent_domains():
    """One 1,024-game call preserves mixed facts and an independently reset lane."""
    state = _insert(_storage(), "coverage", 0, (0, 1))
    alternate = (jnp.arange(1024) % 2 == 0)[:, None]
    inputs = jnp.where(alternate, jnp.asarray([2, 3, 4, 8, 16], jnp.uint32),
                       jnp.asarray([3, 2, 4, 8, 16], jnp.uint32))
    words = jnp.broadcast_to(state.relation_words, (1024, 50, 4)).at[0].set(0)
    solve = jax.jit(jax.vmap(lambda bank, masks: propagation.propagate(
        bank, state.hand_card_ids[0, 1], masks, jnp.int32(1),
        jnp.full((5,), -1, jnp.int32), jnp.zeros((5,), jnp.uint32),
    )[0]))
    result = solve(words, inputs)
    expected = jnp.where(alternate, jnp.asarray([2, 1, 4, 8, 16]), jnp.asarray([1, 2, 4, 8, 16]))
    expected = expected.at[0].set(inputs[0])
    assert jnp.array_equal(result, expected)


@pytest.mark.jax
def test_save_alternative_prevents_a_connection_from_forcing_its_supplier():
    """A Save remains an explanation until its focus identity is excluded."""
    from rl.conventions.h_group import route_propagation

    # Both rows explain focus 5: Save identity 1, or Play identity 2 via card 6.
    routes = route_propagation.RouteConstraints(
        keys=jnp.asarray([0, 0]), membership=jnp.asarray([True, True]),
        focus_cards=jnp.asarray([5, 5]), focus_masks=jnp.asarray([1, 2], jnp.uint32),
        candidates=jnp.asarray([[[-1]], [[6]]]),
        required_masks=jnp.asarray([[0], [4]], jnp.uint32),
        required=jnp.asarray([[False], [True]]),
        eligible=jnp.asarray([[[False]], [[True]]]),
    )
    visible = jnp.zeros((50,), jnp.uint32)
    masks = jnp.asarray([3, 12], jnp.uint32)
    result, feasible, rows = route_propagation.propagate(routes, jnp.asarray([5, 6]), masks, visible)
    assert bool(feasible)
    assert result.tolist() == [3, 12]
    assert rows.tolist() == [True, True]
    result, feasible, rows = route_propagation.propagate(
        routes, jnp.asarray([5, 6]), masks.at[0].set(2), visible
    )
    assert bool(feasible)
    assert result.tolist() == [2, 4]
    assert rows.tolist() == [False, True]


@pytest.mark.jax
def test_selected_boundary_propagation_is_observer_safe_and_keeps_records():
    """The shared action-boundary kernel narrows guards without hidden truth."""
    from rl.conventions import h_group
    from rl.conventions.h_group import constraint_propagation, game_topology
    from tests.src.rl.conventions.h_group import semantic_test_fixtures as cases

    authority = cases.authority_boundary(
        2, {0: (0, 1, 2, 3, 4), 1: (5, 6, 7, 8, 9)}, fireworks=(0, 0, 0, 0, 0)
    )
    state = h_group.HSM(game_topology.Topology.standard(2)).initialize(authority)
    state = _insert(state, "coverage", 40, (0, 1))
    state = _insert(state, "equal", 41, (1, 2))
    literal = jnp.full((1, 2, 5), 31, jnp.uint32).at[0, 1].set(
        jnp.asarray([2, 3, 3, 8, 16], jnp.uint32)
    )
    physical = jnp.ones((1, 2, 5), jnp.uint32)
    solve = jax.jit(constraint_propagation.advance)
    result = solve(state, literal, physical)
    changed_truth = solve(state, literal, physical.at[0, 1].set(16))
    assert result.variant_guard_masks[0, 1].tolist() == [2, 1, 1, 8, 16]
    assert jnp.array_equal(result.variant_guard_masks[0, 1], changed_truth.variant_guard_masks[0, 1])
    assert jnp.array_equal(result.relation_words, state.relation_words)
    assert jnp.array_equal(state.variant_guard_masks[0, 1], jnp.full((5,), (1 << 25) - 1))


@pytest.mark.jax
def test_mixed_relationships_never_remove_an_independently_valid_assignment():
    """An exhaustive small oracle checks soundness without demanding completeness."""
    # The oracle assigns three identities to three cards; production never does.
    state = _insert(_storage(), "coverage", 0, (0, 1), identities=1)
    state = _insert(state, "equal", 1, (1, 2))
    state = _insert(state, "nand", 2, (0, 2), identities=3)
    inputs = list(itertools.product((1, 2, 3, 5, 6, 7), repeat=3))
    masks = jnp.asarray([list(values) + [8, 16] for values in inputs], jnp.uint32)
    result, feasible = jax.jit(jax.vmap(lambda row: _run(state, row)))(masks)
    for index, original in enumerate(inputs):
        for assignment in itertools.product(range(3), repeat=3):
            if not all(original[c] & (1 << value) for c, value in enumerate(assignment)):
                continue
            if 0 not in assignment[:2] or assignment[1] != assignment[2]:
                continue
            if 0 in (assignment[0], assignment[2]) and 1 in (assignment[0], assignment[2]):
                continue
            assert bool(feasible[index])
            assert all(int(result[index, c]) & (1 << value) for c, value in enumerate(assignment))


@pytest.mark.jax
def test_shared_coverage_uses_only_original_visible_suppliers():
    """A visible original supplier satisfies the clause without erasing it."""
    state = _storage()
    sources = jnp.zeros((1, 2, 5), bool).at[0, :, 0].set(True)
    state = records.insert_coverage(
        state, jnp.asarray([0]), jnp.asarray([0]), jnp.asarray([1], jnp.uint32),
        sources, jnp.asarray([[False, True]]), shared=True,
    )
    masks = jnp.asarray([3, 4, 8, 16, 32], jnp.uint32)
    solve = lambda physical: propagation.propagate(
        state.relation_words[0], state.hand_card_ids[0, 1], masks, jnp.int32(1),
        state.hand_card_ids[0, 0], jnp.asarray(physical, jnp.uint32),
    )
    assert solve([1, 4, 8, 16, 32])[0].tolist() == masks.tolist()
    assert solve([2, 4, 8, 16, 32])[0].tolist() == [1, 4, 8, 16, 32]


@pytest.mark.jax
def test_count_bundle_limits_propagate_without_combining_identity_worlds():
    """Two retained quotas independently exclude saturated identities."""
    state = _storage()
    sources = jnp.zeros((1, 2, 5), bool).at[0, 1, :3].set(True)
    state = records.insert_count_limits(
        state, jnp.asarray([0]), jnp.asarray([0]),
        jnp.asarray([[1, 2, 0, 0]], jnp.uint32), sources,
        jnp.ones((1, 2, 4), jnp.int32), jnp.asarray([[False, True]]),
        excluded_sources=jnp.zeros((1, 2, 5, 4), bool),
    )
    result, feasible = _run(state, [1, 2, 7, 8, 16])
    assert bool(feasible)
    assert result.tolist() == [1, 2, 4, 8, 16]


def _connection_boundary(kind):
    """Arrange one visible focus with an ambiguous hidden supplier.

    Args:
        kind: Existing Play dependency or instructed Prompt stage.

    Returns:
        Production state, literal domains and physical identities.
    """
    from rl.conventions import h_group
    from rl.conventions.h_group import candidate_storage, game_topology, hsm_types
    from tests.src.rl.conventions.h_group import semantic_test_fixtures as cases

    # Only the supplier's own mask is ambiguous; its physical value is hidden.
    public = cases.authority_boundary(
        2, {0: (1, 2, 3, 4, 5), 1: (0, 6, 7, 8, 9)}, fireworks=(0, 0, 0, 0, 0)
    )
    state = h_group.HSM(game_topology.Topology.standard(2)).initialize(public)
    state = candidate_storage.update(state,
        route_variant_bits=state.route_variant_bits.at[0, 0].set(3),
        route_group_id=state.route_group_id.at[0, 0].set(0),
        route_focus_card_id=state.route_focus_card_id.at[0, 0].set(0),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(2),
        route_final_kind=state.route_final_kind.at[0, 0].set(hsm_types.RouteKind.PLAY),
        route_prerequisite_count=state.route_prerequisite_count.at[0, 0].set(1),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, 0, 0, 0].set(5),
        route_candidate_counts=state.route_candidate_counts.at[0, 0, 0].set(1),
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks.at[0, 0, 0].set(1),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 0, 0].set(kind),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, 0, 0].set(1),
    )
    literal = jnp.full((1, 2, 5), 3, jnp.uint32)
    physical = jnp.ones((1, 2, 5), jnp.uint32).at[0, 0, 0].set(2)
    return state, literal, physical


@pytest.mark.jax
@pytest.mark.parametrize("kind,expected", [(RouteKind.PLAY, 3), (RouteKind.PROMPT, 1)])
def test_existing_play_connection_does_not_create_a_supplier_identity(kind, expected):
    """Only an instructed response proves the supplier's identity.

    Args:
        kind: Play or Prompt, using the public RouteKind values.
        expected: Supplier mask allowed by that role's existing semantics.
    """
    from rl.conventions.h_group import constraint_propagation

    # Reusing a playable card as a possible connection is not a new Prompt.
    state, literal, physical = _connection_boundary(kind)
    result = jax.jit(constraint_propagation.advance)(state, literal, physical)
    assert int(result.variant_guard_masks[0, 1, 0]) == expected


@pytest.mark.jax
@pytest.mark.parametrize("alternate", [False, True])
def test_observer_visibility_does_not_erase_another_players_route_alternative(alternate):
    """Shared Route records must still describe the focus owner's knowledge.

    Args:
        alternate: Whether a second explanation agrees with visible truth.
    """
    from rl.conventions.h_group import constraint_propagation

    state, literal, physical = _connection_boundary(RouteKind.PLAY)
    # Bob seeing identity 2 cannot erase identity 1 from Alice's own model,
    # whether or not that model also includes the actual identity as an option.
    state = state.replace(
        route_prerequisite_count=jnp.zeros_like(state.route_prerequisite_count),
        route_identity_mask=state.route_identity_mask.at[0, :2].set(jnp.asarray([1, 2], jnp.uint32)),
        route_variant_bits=state.route_variant_bits.at[0, 1].set(3 if alternate else 0),
        route_group_id=state.route_group_id.at[0, 1].set(0),
        route_focus_card_id=state.route_focus_card_id.at[0, 1].set(0),
        route_final_kind=state.route_final_kind.at[0, 1].set(RouteKind.PLAY),
    )
    result = jax.jit(constraint_propagation.advance)(state, literal, physical)
    assert jnp.array_equal(result.route_variant_bits, state.route_variant_bits)

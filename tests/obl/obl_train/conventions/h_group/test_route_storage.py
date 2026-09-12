"""Compact observer-membership Route storage behavior."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from obl.obl_train.conventions.h_group import HSM
from obl.obl_train.conventions.h_group.card_notes import project_card_notes
from obl.obl_train.conventions.h_group.perspective_state import (
    condition_revealed_variants,
    merge_variants,
    split_all_variants_with_membership,
)
from obl.obl_train.conventions.h_group.relationship_lifecycle import (
    advance_route_lifecycle,
)
from obl.obl_train.conventions.h_group.route_store import (
    clear_route_membership,
    insert_route,
)
from obl.obl_train.conventions.h_group.topology import Topology
from obl.obl_train.conventions.h_group.route_state import current_routes
from obl.obl_train.conventions.h_group.types import (
    SAVE_FIVE_FLAG,
    SAVE_TWO_FLAG,
    ActionKind,
    CardNoteKind,
    RouteKind,
    _PublicTransition,
)


def _state() -> object:
    """Return one reset lane with two Route rows."""

    environment = jaxmarl.make("hanabi", num_agents=2, shuffle_player_order=False)
    _, authority = environment.reset(jax.random.PRNGKey(0))
    authority = jax.tree.map(lambda value: value[None], authority)
    return HSM(Topology.standard(2), route_capacity=2).initialize(authority)


def _insert_play_route(
    state: object,
    identity_mask: int,
    variant_bits: int,
    final_kind: int = int(RouteKind.PLAY),
) -> object:
    """Insert one otherwise-identical direct Play Route."""

    topology = Topology.standard(2)
    prerequisites = (1, 4)
    candidates = prerequisites + (topology.hand_size,)
    return insert_route(
        state,
        valid=jnp.asarray([True]),
        variant_bits=jnp.asarray([variant_bits], dtype=jnp.uint32),
        focus_card_id=jnp.asarray([5], dtype=jnp.int8),
        identity_mask=jnp.asarray([identity_mask], dtype=jnp.uint32),
        final_kind=jnp.asarray([final_kind], dtype=jnp.int8),
        prerequisite_masks=jnp.zeros(prerequisites, dtype=jnp.uint32),
        candidate_card_ids=jnp.full(candidates, -1, dtype=jnp.int8),
        candidate_counts=jnp.zeros(prerequisites, dtype=jnp.int8),
        candidate_indices=jnp.zeros(prerequisites, dtype=jnp.int8),
        prerequisite_kinds=jnp.zeros(prerequisites, dtype=jnp.int8),
        prerequisite_owners=jnp.full(prerequisites, -1, dtype=jnp.int8),
        prerequisite_count=jnp.zeros((1,), dtype=jnp.int8),
    )


def _connection_route(
    state: object,
    candidates: tuple[int, ...],
    final_kind: int = int(RouteKind.PLAY),
) -> object:
    """Insert one R1 Prompt route ending in the requested final meaning."""

    hand_size = Topology.standard(2).hand_size
    cards = jnp.full((1, 4, hand_size), -1, dtype=jnp.int8)
    cards = cards.at[0, 0, : len(candidates)].set(
        jnp.asarray(candidates, dtype=jnp.int8)
    )
    return insert_route(
        state,
        valid=jnp.asarray([True]),
        variant_bits=jnp.asarray([1], dtype=jnp.uint32),
        focus_card_id=jnp.asarray([5], dtype=jnp.int8),
        identity_mask=jnp.asarray([1], dtype=jnp.uint32),
        final_kind=jnp.asarray([final_kind], dtype=jnp.int8),
        prerequisite_masks=jnp.asarray([[1, 0, 0, 0]], dtype=jnp.uint32),
        candidate_card_ids=cards,
        candidate_counts=jnp.asarray([[len(candidates), 0, 0, 0]], dtype=jnp.int8),
        candidate_indices=jnp.zeros((1, 4), dtype=jnp.int8),
        prerequisite_kinds=jnp.asarray(
            [[int(RouteKind.PROMPT), 0, 0, 0]], dtype=jnp.int8
        ),
        prerequisite_owners=jnp.asarray([[0, -1, -1, -1]], dtype=jnp.int8),
        prerequisite_count=jnp.asarray([1], dtype=jnp.int8),
    )


def _transition(
    *, revealed: int, successful: bool, fireworks: int
) -> _PublicTransition:
    """Build the public fields needed by compact Route lifecycle tests."""

    return _PublicTransition(
        accepted=jnp.asarray([True]),
        next_player=jnp.asarray([1], dtype=jnp.int8),
        next_hand_card_ids=jnp.zeros((1, 2, 5), dtype=jnp.int8),
        owner_identity_masks=jnp.full((1, 2, 5), (1 << 25) - 1, dtype=jnp.uint32),
        removed_card_id=jnp.asarray([0], dtype=jnp.int8),
        removed_slot=jnp.asarray([0], dtype=jnp.int8),
        public_fireworks=jnp.asarray([[fireworks, 0, 0, 0, 0]], dtype=jnp.int8),
        public_discards=jnp.zeros((1, 25), dtype=jnp.int8),
        public_tokens=jnp.asarray([8], dtype=jnp.int8),
        terminal=jnp.asarray([False]),
        revealed_identity=jnp.asarray([revealed], dtype=jnp.int8),
        play_successful=jnp.asarray([successful]),
        drawn_card_id=jnp.asarray([-1], dtype=jnp.int8),
        discarded_unclued=jnp.asarray([False]),
    )


def _card(identity: int) -> jax.Array:
    """Return one physical card tensor for an identity index."""

    return jax.nn.one_hot(identity, 25, dtype=jnp.float32).reshape(5, 5)


def _reveal_case(revealed: int) -> tuple[HSM, object, object]:
    """Return the exact ``A={x,y}, B={x}, C={x}`` reveal boundary."""

    environment = jaxmarl.make("hanabi", num_agents=2, shuffle_player_order=False)
    _, authority = environment.reset(jax.random.PRNGKey(7))
    hands = jnp.zeros_like(authority.player_hands)
    hands = hands.at[0].set(
        jnp.stack((_card(revealed), _card(1), _card(1), _card(2), _card(3)))
    )
    hands = hands.at[1].set(jnp.stack(tuple(_card(value) for value in range(10, 15))))
    authority = jax.tree.map(
        lambda value: value[None], authority.replace(player_hands=hands)
    )
    machine = HSM(Topology.standard(2))
    state = machine.initialize(authority)
    guards = state.variant_guard_masks[0, 0]
    guards = guards.at[0].set((1 << 1) | (1 << 4))
    guards = guards.at[1:3].set(jnp.uint32(1 << 1))
    guards = guards.at[3:].set(jnp.asarray((1 << 2, 1 << 3), dtype=jnp.uint32))
    state = state.replace(
        variant_guard_masks=state.variant_guard_masks.at[0, 0].set(guards),
    )
    return machine, authority, state


def _after_reveal(authority: object, *, draw: bool) -> object:
    """Compact actor zero's hand and optionally append one unknown draw."""

    hands = authority.player_hands.at[:, 0, :-1].set(
        authority.player_hands[:, 0, 1:]
    )
    hands = hands.at[:, 0, -1].set(_card(20) if draw else 0)
    knowledge = authority.card_knowledge.at[:, 0, :-1].set(
        authority.card_knowledge[:, 0, 1:]
    )
    knowledge = knowledge.at[:, 0, -1].set(1 if draw else 0)
    colors = authority.colors_revealed.at[:, 0, :-1].set(
        authority.colors_revealed[:, 0, 1:]
    )
    colors = colors.at[:, 0, -1].set(0)
    ranks = authority.ranks_revealed.at[:, 0, :-1].set(
        authority.ranks_revealed[:, 0, 1:]
    )
    ranks = ranks.at[:, 0, -1].set(0)
    current = jnp.zeros_like(authority.cur_player_idx).at[:, 1].set(1)
    return authority.replace(
        player_hands=hands,
        card_knowledge=knowledge,
        colors_revealed=colors,
        ranks_revealed=ranks,
        cur_player_idx=current,
        num_cards_dealt=authority.num_cards_dealt + int(draw),
        turn=authority.turn + 1,
    )


@pytest.mark.jax
def test_compatible_identity_lanes_share_one_variant_tagged_route() -> None:
    """Equal future behavior and membership share one compact Route row."""

    merged = _insert_play_route(_insert_play_route(_state(), 1, 1), 1 << 5, 1)

    assert int(jnp.sum(merged.route_variant_bits != 0)) == 1
    assert int(merged.route_variant_bits[0, 0]) == 1
    assert int(merged.route_identity_mask[0, 0]) == (1 | (1 << 5))
    assert not bool(merged.capacity_overflow[0])


@pytest.mark.jax
def test_prompt_and_finesse_project_to_distinct_authoritative_lanes() -> None:
    """Prompt and Finesse retain independent card-note identity masks."""

    state = _insert_play_route(_state(), 1, 1, int(RouteKind.PROMPT))
    state = _insert_play_route(state, 1 << 5, 1, int(RouteKind.FINESSE))
    domains = jnp.full((1, 1, 2, 5), (1 << 25) - 1, dtype=jnp.uint32)
    notes = project_card_notes(
        state,
        grounded_masks=domains,
        semantic_identity_masks=domains,
        trash_identity_masks=jnp.zeros((1, 1, 2), dtype=jnp.uint32),
        hand_card_ids=state.hand_card_ids[:, None],
        active=jnp.asarray([[True]]),
        variant_limit=1,
    ).masks[0, 0, 1, 0]

    assert int(notes[int(CardNoteKind.PROMPT)]) == 1
    assert int(notes[int(CardNoteKind.FINESSE)]) == 1 << 5


@pytest.mark.jax
def test_distinct_save_provenance_uses_the_existing_route_byte() -> None:
    """Save flags survive projection and prevent incompatible route merging."""

    state = _insert_play_route(
        _state(), 1 << 1, 1, int(RouteKind.SAVE) | SAVE_FIVE_FLAG
    )
    state = _insert_play_route(
        state, 1 << 1, 1, int(RouteKind.SAVE) | SAVE_TWO_FLAG
    )
    routes = current_routes(state, jnp.asarray([0]))
    active = routes.active[0]
    combined = _insert_play_route(
        _state(),
        1 << 1,
        1,
        int(RouteKind.SAVE) | SAVE_FIVE_FLAG | SAVE_TWO_FLAG,
    )
    combined_routes = current_routes(combined, jnp.asarray([0]))

    assert int(jnp.sum(active)) == 2
    assert sorted(routes.save_reasons[0, active].tolist()) == [
        SAVE_FIVE_FLAG,
        SAVE_TWO_FLAG,
    ]
    assert int(combined_routes.save_reasons[0, 0]) == (
        SAVE_FIVE_FLAG | SAVE_TWO_FLAG
    )
    assert _state().route_final_kind.nbytes == state.route_final_kind.nbytes


@pytest.mark.jax
def test_exactly_converged_variants_reclaim_the_later_row() -> None:
    """Equal guards with equal semantic membership converge exactly."""

    state = _state()
    state = state.replace(
        variant_outer=state.variant_outer.at[0, 1].set(0),
        variant_guard_masks=state.variant_guard_masks.at[0, 1].set(
            state.variant_guard_masks[0, 0]
        ),
    )
    state = _insert_play_route(state, 1, 3)

    merged = merge_variants(state)

    assert merged.variant_outer[0, :2].tolist() == [0, -1]
    assert int(merged.route_variant_bits[0, 0]) == 1
    assert int(jnp.sum(merged.variant_outer >= 0)) == 1


@pytest.mark.jax
def test_one_slot_sibling_guards_recombine_without_losing_correlation() -> None:
    """Exhausted semantic siblings union only their one differing guard slot."""

    state = _state()
    red_one = jnp.uint32(1)
    blue_one = jnp.uint32(1 << 20)
    first = state.variant_guard_masks[0, 0].at[0].set(red_one)
    second = first.at[0].set(blue_one)
    state = state.replace(
        variant_outer=state.variant_outer.at[0, 1].set(0),
        variant_guard_masks=state.variant_guard_masks.at[0, 0]
        .set(first)
        .at[0, 1]
        .set(second),
    )

    merged = merge_variants(state)

    assert merged.variant_outer[0, :2].tolist() == [0, -1]
    assert int(merged.variant_guard_masks[0, 0, 0]) == int(red_one | blue_one)
    assert merged.variant_guard_masks[0, 0, 1:].tolist() == first[1:].tolist()


@pytest.mark.jax
def test_proven_infeasible_parent_is_retracted_without_capacity_overflow() -> None:
    """The allocator retracts a parent whose partitions were all rejected."""

    state = _state()
    partitions = jnp.full((1, 32, 1, 5), (1 << 25) - 1, dtype=jnp.uint32)
    valid = jnp.zeros((1, 32, 1), dtype=jnp.bool_)
    selected = jnp.zeros((1, 32), dtype=jnp.bool_).at[0, 0].set(True)

    retracted, memberships = split_all_variants_with_membership(
        state,
        partition_guard_masks=partitions,
        partition_valid=valid,
        selected_parents=selected,
    )

    assert int(retracted.variant_outer[0, 0]) == -1
    assert not bool(retracted.capacity_overflow[0])
    assert not bool(jnp.any(memberships))


@pytest.mark.jax
def test_revealed_identity_retracts_exactly_unsupported_outer_variant() -> None:
    """A reveal contradicting exact O/O support clears variant memberships."""

    state = _insert_play_route(_state(), 1, 1)
    state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, 0].set(0),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 0].set(1),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(1),
    )
    observer_domains = jnp.zeros((1, 2, 10), dtype=jnp.uint32)
    observer_domains = observer_domains.at[0, 0, 0].set(1 << 1)

    supported = condition_revealed_variants(
        state,
        actor=jnp.asarray([0], dtype=jnp.int8),
        removed_slot=jnp.asarray([0], dtype=jnp.int8),
        revealed_identity=jnp.asarray([1], dtype=jnp.int8),
        accepted=jnp.asarray([True]),
        observer_domains=observer_domains,
        variant_limit=2,
    )

    conditioned = condition_revealed_variants(
        state,
        actor=jnp.asarray([0], dtype=jnp.int8),
        removed_slot=jnp.asarray([0], dtype=jnp.int8),
        revealed_identity=jnp.asarray([0], dtype=jnp.int8),
        accepted=jnp.asarray([True]),
        observer_domains=observer_domains,
        variant_limit=2,
    )

    assert supported.variant_outer[0, :2].tolist() == [0, 1]
    assert int(supported.good_touch_variant_bits[0, 0]) == 1
    assert int(supported.route_variant_bits[0, 0]) == 1
    assert conditioned.variant_outer[0, :2].tolist() == [-1, 1]
    assert int(conditioned.good_touch_variant_bits[0, 0]) == 0
    assert int(conditioned.route_variant_bits[0, 0]) == 0
    assert not bool(conditioned.capacity_overflow[0])


@pytest.mark.jax
@pytest.mark.parametrize(
    ("action_id", "revealed", "draw", "variant_survives"),
    ((0, 1, False, False), (5, 4, True, True)),
)
def test_selected_card_action_conditions_reveal_before_compaction(
    action_id: int,
    revealed: int,
    draw: bool,
    variant_survives: bool,
) -> None:
    """Public discard/play transitions condition exact support before movement."""

    machine, before, state = _reveal_case(revealed)
    drawn_card_id = int(before.num_cards_dealt[0])

    update = machine.step_selected(
        state,
        before,
        _after_reveal(before, draw=draw),
        jnp.asarray([action_id], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )

    assert bool(update.next_state.variant_outer[0, 0] >= 0) is variant_survives
    expected_hand = [1, 2, 3, 4, drawn_card_id if draw else -1]
    assert update.next_state.hand_card_ids[0, 0].tolist() == expected_hand
    if variant_survives:
        assert update.next_state.variant_guard_masks[0, 0].tolist() == [
            1 << 1,
            1 << 1,
            1 << 2,
            1 << 3,
            (1 << 25) - 1 if draw else 0,
        ]
    else:
        assert not bool(jnp.any(update.next_state.variant_guard_masks[0, 0]))
    assert not bool(update.next_state.capacity_overflow[0])


@pytest.mark.jax
def test_save_provenance_survives_split_lifecycle_and_clear() -> None:
    """Packed Save reasons follow children, activate, and clear atomically."""

    encoded = int(RouteKind.SAVE) | SAVE_FIVE_FLAG | SAVE_TWO_FLAG
    state = _connection_route(_state(), (0,), encoded)
    partitions = jnp.full((1, 2, 2, 5), (1 << 25) - 1, dtype=jnp.uint32)
    partitions = partitions.at[0, 0, 0, 0].set(1)
    partitions = partitions.at[0, 0, 1, 0].set(1 << 5)
    valid = jnp.zeros((1, 2, 2), dtype=jnp.bool_).at[0, 0].set(True)
    selected = jnp.asarray([[True, False]])
    split, memberships = split_all_variants_with_membership(
        state,
        partition_guard_masks=partitions,
        partition_valid=valid,
        selected_parents=selected,
    )
    child_bits = int(jnp.bitwise_or.reduce(memberships[0, 0]))

    advanced = advance_route_lifecycle(
        split,
        jnp.asarray([0]),
        jnp.asarray([int(ActionKind.PLAY)]),
        jnp.asarray([0]),
        _transition(revealed=0, successful=True, fireworks=1),
    )
    first = current_routes(advanced, jnp.asarray([0]))
    second = current_routes(advanced, jnp.asarray([2]))
    partial = clear_route_membership(advanced, jnp.asarray([1], dtype=jnp.uint32))
    reclaimed = clear_route_membership(partial, jnp.asarray([4], dtype=jnp.uint32))

    assert child_bits == 5
    assert int(advanced.route_variant_bits[0, 0]) == child_bits
    assert int(first.kind[0, 0]) == int(RouteKind.SAVE)
    assert int(second.kind[0, 0]) == int(RouteKind.SAVE)
    assert int(first.save_reasons[0, 0]) == SAVE_FIVE_FLAG | SAVE_TWO_FLAG
    assert int(second.save_reasons[0, 0]) == SAVE_FIVE_FLAG | SAVE_TWO_FLAG
    assert int(partial.route_variant_bits[0, 0]) == 4
    assert int(partial.route_final_kind[0, 0]) == encoded
    assert int(reclaimed.route_variant_bits[0, 0]) == 0
    assert int(reclaimed.route_focus_card_id[0, 0]) == -1
    assert int(reclaimed.route_final_kind[0, 0]) == 0


@pytest.mark.jax
def test_incompatible_guard_memberships_never_merge() -> None:
    """Equal future plans with different guard applicability remain separate."""

    guarded = _insert_play_route(_insert_play_route(_state(), 1, 1), 1, 2)

    assert int(jnp.sum(guarded.route_variant_bits != 0)) == 2
    assert guarded.route_variant_bits[0, :2].tolist() == [1, 2]


@pytest.mark.jax
def test_successful_prompt_advances_to_the_publicly_ready_focus() -> None:
    """Completing a prerequisite exposes the final focus prescription."""

    advanced = advance_route_lifecycle(
        _connection_route(_state(), (0,)),
        jnp.asarray([0]),
        jnp.asarray([int(ActionKind.PLAY)]),
        jnp.asarray([0]),
        _transition(revealed=0, successful=True, fireworks=1),
    )
    routes = current_routes(advanced, jnp.asarray([0]))

    assert int(advanced.route_cursor[0, 0]) == 1
    assert int(routes.kind[0, 0]) == int(RouteKind.PLAY)
    assert int(routes.priority[0, 0]) == 2
    assert int(routes.owner[0, 0]) == 1
    assert int(routes.candidate_card_id[0, 0]) == 5


@pytest.mark.jax
def test_wrong_successful_prompt_advances_to_the_next_candidate() -> None:
    """A wrong Prompt play keeps the route and advances its candidate cursor."""

    advanced = advance_route_lifecycle(
        _connection_route(_state(), (0, 1)),
        jnp.asarray([0]),
        jnp.asarray([int(ActionKind.PLAY)]),
        jnp.asarray([0]),
        _transition(revealed=5, successful=True, fireworks=0),
    )
    routes = current_routes(advanced, jnp.asarray([0]))

    assert int(advanced.route_candidate_indices[0, 0, 0]) == 1
    assert int(advanced.route_variant_bits[0, 0]) == 1
    assert int(routes.candidate_card_id[0, 0]) == 1
    assert int(routes.priority[0, 0]) == 4


@pytest.mark.jax
def test_effective_prompt_candidate_advances_only_supporting_membership() -> None:
    """Variant-specific Prompt skipping retains only the selected meaning."""

    base = _state()
    state = _connection_route(base, (0, 1)).replace(
        variant_outer=base.variant_outer.at[0, 1].set(0),
        route_variant_bits=jnp.asarray([[3, 0]], dtype=jnp.uint32),
    )
    effective = jnp.zeros((1, 2, 2), dtype=jnp.int8).at[0, 1, 0].set(1)
    advanced = advance_route_lifecycle(
        state,
        jnp.asarray([0]),
        jnp.asarray([int(ActionKind.PLAY)]),
        jnp.asarray([1]),
        _transition(revealed=0, successful=True, fireworks=1),
        effective,
        jnp.asarray([[True, True]]),
    )

    assert int(advanced.route_variant_bits[0, 0]) == 2
    assert int(advanced.route_cursor[0, 0]) == 1


@pytest.mark.jax
def test_prompt_advance_reclaims_unprojectable_shared_membership() -> None:
    """A shared Prompt row never mutates beneath an inactive variant."""

    base = _state()
    state = _connection_route(base, (0, 1)).replace(
        variant_outer=base.variant_outer.at[0, 1].set(0),
        route_variant_bits=jnp.asarray([[3, 0]], dtype=jnp.uint32),
    )
    advanced = advance_route_lifecycle(
        state,
        jnp.asarray([0]),
        jnp.asarray([int(ActionKind.PLAY)]),
        jnp.asarray([0]),
        _transition(revealed=1, successful=True, fireworks=0),
        jnp.zeros((1, 2, 2), dtype=jnp.int8),
        jnp.asarray([[True, False]]),
    )

    assert int(advanced.route_variant_bits[0, 0]) == 1
    assert int(advanced.route_candidate_indices[0, 0, 0]) == 1

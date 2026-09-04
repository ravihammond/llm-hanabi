"""Public authority projection tests for the forward HSM."""

from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from llm_hanabi.game_seed import key_from_game_seed
from obl.obl_train.conventions.h_group import HSM
from obl.obl_train.conventions.h_group.authority import _project_safe_actions
from obl.obl_train.conventions.h_group.copy_grounding import (
    ground_domains,
    repair_grounding,
)
from obl.obl_train.conventions.h_group.good_touch_semantics import good_touch_context
from obl.obl_train.conventions.h_group.machine import (
    _boundary_pre,
    _classify_action_matrix,
    _evaluate_actions_profiled,
    _profile_card_notes,
)
from obl.obl_train.conventions.h_group.topology import Topology
from obl.obl_train.conventions.h_group.types import CardNoteKind, RouteKind


def _brute_required_identity_mask(
    domains: list[int],
    valid: list[bool],
    capacities: list[int],
    gotten: list[bool],
) -> int:
    """Enumerate complete assignments and intersect gotten-group identities."""

    cards = [card for card, is_valid in enumerate(valid) if is_valid]
    choices = [
        [identity for identity in range(25) if domains[card] & (1 << identity)]
        for card in cards
    ]
    required: set[int] | None = None
    for assignment in itertools.product(*choices):
        counts = [0] * 25
        for identity in assignment:
            counts[identity] += 1
        if any(count > capacity for count, capacity in zip(counts, capacities)):
            continue
        present = {
            identity
            for card, identity in zip(cards, assignment)
            if gotten[card]
        }
        required = present if required is None else required & present

    assert required is not None, "test relation must have a complete assignment"
    return sum(1 << identity for identity in required)


def _prompt_projection_case(force_first: bool) -> tuple[object, object, Topology]:
    """Build a two-candidate R1 Prompt with optional first-card exclusion."""

    environment = jaxmarl.make("hanabi", num_agents=2, shuffle_player_order=False)
    _, authority = environment.reset(jax.random.PRNGKey(63))
    own_domains = authority.card_knowledge.at[0, 0].set(
        jax.nn.one_hot(0, 25) + jax.nn.one_hot(20, 25)
    ).at[0, 1].set(jax.nn.one_hot(0, 25) + jax.nn.one_hot(10, 25))
    visible = jnp.stack(
        tuple(
            jax.nn.one_hot(identity, 25, dtype=jnp.float32).reshape(5, 5)
            for identity in (1, 6, 11, 16, 21)
        )
    )
    authority = authority.replace(
        card_knowledge=own_domains,
        player_hands=authority.player_hands.at[1].set(visible),
    )
    authority = jax.tree.map(lambda value: value[None], authority)
    topology = Topology.standard(2)
    state = HSM(topology).initialize(authority)
    state = state.replace(
        route_variant_bits=state.route_variant_bits.at[0, 0].set(1),
        route_focus_card_id=state.route_focus_card_id.at[0, 0].set(5),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(1 << 1),
        route_final_kind=state.route_final_kind.at[0, 0].set(int(RouteKind.PLAY)),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, 0, 0, :2].set(
            jnp.asarray([0, 1], dtype=jnp.int8)
        ),
        route_candidate_counts=state.route_candidate_counts.at[0, 0, 0].set(2),
        route_prerequisite_identity_masks=(
            state.route_prerequisite_identity_masks.at[0, 0, 0].set(1)
        ),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 0, 0].set(
            int(RouteKind.PROMPT)
        ),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, 0, 0].set(0),
        route_prerequisite_count=state.route_prerequisite_count.at[0, 0].set(1),
    )
    if force_first:
        state = state.replace(
            route_variant_bits=state.route_variant_bits.at[0, 1].set(1),
            route_focus_card_id=state.route_focus_card_id.at[0, 1].set(0),
            route_identity_mask=state.route_identity_mask.at[0, 1].set(1 << 20),
            route_final_kind=state.route_final_kind.at[0, 1].set(
                int(RouteKind.PLAY)
            ),
        )
    return state, authority, topology


def _future_prompt_reuse_case() -> tuple[object, object, Topology]:
    """Build a trusted R3 clue that reuses a waiting R2 Prompt promise."""

    environment = jaxmarl.make("hanabi", num_agents=3, shuffle_player_order=False)
    _, authority = environment.reset(jax.random.PRNGKey(64))
    identities = (
        (24, 6, 12, 18, 9),
        (0, 1, 13, 19, 20),
        (2, 7, 14, 21, 23),
    )
    hands = jax.nn.one_hot(
        jnp.asarray(identities), 25, dtype=jnp.float32
    ).reshape(3, 5, 5, 5)
    players = jnp.asarray([1, 1, 2])
    slots = jnp.asarray([0, 1, 0])
    ranks = jnp.asarray([0, 1, 2])
    identity_ranks = jnp.arange(25) % 5
    rank_masks = (identity_ranks[None] == ranks[:, None]).astype(jnp.float32)
    authority = authority.replace(
        player_hands=hands,
        card_knowledge=authority.card_knowledge.at[players, slots].set(rank_masks),
        ranks_revealed=authority.ranks_revealed.at[players, slots, ranks].set(1),
    )
    authority = jax.tree.map(lambda value: value[None], authority)
    topology = Topology.standard(3)
    state = HSM(topology).initialize(authority)
    bob_r1, bob_r2 = state.hand_card_ids[0, 1, :2]
    cathy_r3 = state.hand_card_ids[0, 2, 0]
    state = state.replace(
        route_variant_bits=state.route_variant_bits.at[0, 0].set(1 << 2),
        route_focus_card_id=state.route_focus_card_id.at[0, 0].set(cathy_r3),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(1 << 2),
        route_final_kind=state.route_final_kind.at[0, 0].set(int(RouteKind.PLAY)),
        route_candidate_card_ids=state.route_candidate_card_ids.at[
            0, 0, :2, 0
        ].set(jnp.asarray([bob_r1, bob_r2], dtype=jnp.int8)),
        route_candidate_counts=state.route_candidate_counts.at[0, 0, :2].set(1),
        route_prerequisite_identity_masks=(
            state.route_prerequisite_identity_masks.at[0, 0, :2].set(
                jnp.asarray([1 << 0, 1 << 1], dtype=jnp.uint32)
            )
        ),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[
            0, 0, :2
        ].set(int(RouteKind.PROMPT)),
        route_prerequisite_owners=state.route_prerequisite_owners.at[
            0, 0, :2
        ].set(1),
        route_prerequisite_count=state.route_prerequisite_count.at[0, 0].set(2),
    )
    return state, authority, topology


def test_standard_topologies_have_exact_action_geometry() -> None:
    """Each player count has its own standard hand and action axes."""

    observed = {
        players: (
            Topology.standard(players).hand_size,
            Topology.standard(players).action_count,
            Topology.standard(players).noop_action_id,
        )
        for players in range(2, 6)
    }

    assert observed == {
        2: (5, 21, 20),
        3: (5, 31, 30),
        4: (4, 39, 38),
        5: (4, 49, 48),
    }


@pytest.mark.parametrize("num_players", (2, 3, 4, 5))
@pytest.mark.jax
def test_every_topology_projects_all_observer_owner_frames(
    num_players: int,
) -> None:
    """Every topology grounds its complete observer-by-owner frame grid."""

    environment = jaxmarl.make(
        "hanabi", num_agents=num_players, shuffle_player_order=False
    )
    _, authority = environment.reset(jax.random.PRNGKey(num_players))
    authority = jax.tree.map(lambda value: value[None], authority)
    topology = Topology.standard(num_players)
    state = HSM(topology).initialize(authority)

    views, _ = _project_safe_actions(
        state,
        authority,
        jnp.asarray([[0]], dtype=jnp.int32),
        topology,
        all_outer=True,
        variant_limit=num_players,
    )

    assert views.grounded_masks.shape == (
        1,
        num_players,
        num_players,
        topology.hand_size,
    )
    assert views.grounding.subject_domains.shape == (
        1,
        num_players,
        2 * topology.hand_size,
    )
    assert views.variant_active.tolist() == [[True] * num_players]


@pytest.mark.jax
def test_initialize_retains_only_guarded_root_variants() -> None:
    """Initial state stores no outsider Physical Card Identities."""

    environment = jaxmarl.make("hanabi", num_agents=2, shuffle_player_order=False)
    _, authority = environment.reset(jax.random.PRNGKey(0))
    authority_batch = jax.tree.map(lambda value: value[None], authority)

    topology = Topology.standard(2)
    machine = HSM(topology)
    state = machine.initialize(authority_batch)
    changed_hands = authority.player_hands.at[1, 0].set(
        jax.nn.one_hot(24, 25, dtype=jnp.float32).reshape(5, 5)
    )
    changed = machine.initialize(
        jax.tree.map(
            lambda value: value[None], authority.replace(player_hands=changed_hands)
        )
    )

    assert state.hand_card_ids.tolist() == [[list(range(5)), list(range(5, 10))]]
    assert state.hand_card_ids.shape == (1, 2, 5)
    assert state.variant_outer.shape == (1, 32)
    assert state.variant_outer[0, :2].tolist() == [0, 1]
    assert state.variant_outer[0, 2:].tolist() == [-1] * 30
    assert state.variant_guard_masks.shape == (1, 32, 5)
    assert state.variant_guard_masks[0, :2].tolist() == [[(1 << 25) - 1] * 5] * 2
    assert state.variant_early_game[0, :2].tolist() == [True, True]
    assert not hasattr(state, "literal_identity_masks")
    assert not hasattr(state, "meaning_identity_masks")
    assert not hasattr(state, "source_active")
    assert all(
        jnp.array_equal(left, right)
        for left, right in zip(jax.tree.leaves(state), jax.tree.leaves(changed))
    )


@pytest.mark.jax
def test_hidden_own_physical_identity_cannot_change_classification() -> None:
    """Classification uses owner knowledge rather than hidden physical truth."""

    environment = jaxmarl.make("hanabi", num_agents=2, shuffle_player_order=False)
    _, authority = environment.reset(jax.random.PRNGKey(17))
    red_one = jax.nn.one_hot(0, 25, dtype=jnp.float32).reshape(5, 5)
    blue_five = jax.nn.one_hot(24, 25, dtype=jnp.float32).reshape(5, 5)
    first = authority.replace(player_hands=authority.player_hands.at[0, 0].set(red_one))
    second = authority.replace(
        player_hands=authority.player_hands.at[0, 0].set(blue_five)
    )
    first = jax.tree.map(lambda value: value[None], first)
    second = jax.tree.map(lambda value: value[None], second)
    topology = Topology.standard(2)
    machine = HSM(topology)
    action_ids = jnp.arange(topology.action_count, dtype=jnp.int32)[None, :]
    legal = environment.get_legal_moves(authority)["agent_0"][None, :].astype(jnp.bool_)

    first_result = machine.evaluate_actions(
        machine.initialize(first), first, action_ids, legal
    )
    second_result = machine.evaluate_actions(
        machine.initialize(second), second, action_ids, legal
    )

    assert jnp.array_equal(first_result.follows, second_result.follows)
    assert jnp.array_equal(first_result.violations, second_result.violations)
    assert jnp.array_equal(
        first_result.capacity_overflow, second_result.capacity_overflow
    )


@pytest.mark.jax
def test_outer_guard_blocks_same_touch_identity_leak_into_nested_model() -> None:
    """Bob's Cathy-model is invariant while Cathy's permitted view can change."""

    environment = jaxmarl.make("hanabi", num_agents=3, shuffle_player_order=False)
    _, authority = environment.reset(jax.random.PRNGKey(31))
    current = jnp.zeros_like(authority.cur_player_idx).at[2].set(1)
    red_one = jax.nn.one_hot(0, 25, dtype=jnp.float32).reshape(5, 5)
    blue_one = jax.nn.one_hot(20, 25, dtype=jnp.float32).reshape(5, 5)
    first = authority.replace(
        cur_player_idx=current,
        player_hands=authority.player_hands.at[1, 0].set(red_one),
    )
    second = authority.replace(
        cur_player_idx=current,
        player_hands=authority.player_hands.at[1, 0].set(blue_one),
    )
    first = jax.tree.map(lambda value: value[None], first)
    second = jax.tree.map(lambda value: value[None], second)
    topology = Topology.standard(3)
    machine = HSM(topology)
    state = machine.initialize(first)
    rank_one_to_bob = jnp.asarray([[25]], dtype=jnp.int32)
    first_views, first_actions = _project_safe_actions(
        state, first, rank_one_to_bob, topology, all_outer=True
    )
    second_views, second_actions = _project_safe_actions(
        state, second, rank_one_to_bob, topology, all_outer=True
    )
    bob_card = int(state.hand_card_ids[0, 1, 0])

    assert jnp.array_equal(first_actions.touched_slots, second_actions.touched_slots)
    assert (
        first_views.subject_identity_masks[0, 1, bob_card]
        == second_views.subject_identity_masks[0, 1, bob_card]
    )
    assert (
        first_views.subject_identity_masks[0, 2, bob_card]
        != second_views.subject_identity_masks[0, 2, bob_card]
    )

    first_work = _classify_action_matrix(
        state,
        first,
        rank_one_to_bob,
        jnp.asarray([[True]]),
        topology,
        all_outer=True,
    )
    second_work = _classify_action_matrix(
        state,
        second,
        rank_one_to_bob,
        jnp.asarray([[True]]),
        topology,
        all_outer=True,
    )
    assert all(
        jnp.array_equal(left[1], right[1])
        for left, right in zip(
            jax.tree.leaves(first_work.variants.analysis),
            jax.tree.leaves(second_work.variants.analysis),
        )
    )


@pytest.mark.jax
def test_selected_all_observer_projection_contains_each_outer_model_once() -> None:
    """One selected projection contains actor and non-actor outer models."""

    environment = jaxmarl.make("hanabi", num_agents=3, shuffle_player_order=False)
    _, authority = environment.reset(jax.random.PRNGKey(41))
    authority = jax.tree.map(lambda value: value[None], authority)
    topology = Topology.standard(3)
    machine = HSM(topology)
    state = machine.initialize(authority)
    work = _classify_action_matrix(
        state,
        authority,
        jnp.asarray([[topology.hand_size]], dtype=jnp.int32),
        jnp.asarray([[True]]),
        topology,
        all_outer=True,
    )
    active = work.variants.pre.active.reshape(work.shape)[0, 0]

    assert active[:3].tolist() == [True, True, True]
    assert not bool(jnp.any(active[3:]))


@pytest.mark.jax
def test_safe_projection_returns_batch_aligned_repairable_subject_witnesses() -> None:
    """Subject frame witnesses can be repaired without reprojecting authority."""

    environment = jaxmarl.make("hanabi", num_agents=3, shuffle_player_order=False)
    keys = jax.random.split(jax.random.PRNGKey(43), 2)
    _, authority = jax.vmap(environment.reset)(keys)
    authority = authority.replace(
        cur_player_idx=jax.nn.one_hot(jnp.asarray([0, 1]), 3, dtype=jnp.float32)
    )
    topology = Topology.standard(3)
    state = HSM(topology).initialize(authority)

    views, _ = _project_safe_actions(
        state,
        authority,
        jnp.zeros((2, 1), dtype=jnp.int32),
        topology,
        all_outer=True,
        variant_limit=3,
    )

    grounding = views.grounding
    assert grounding.subject_domains.shape == (2, 3, 10)
    assert grounding.subject_matching.shape == (2, 3, 10)
    matched = grounding.subject_matching[..., 0].astype(jnp.int32)
    matched_bit = jnp.left_shift(
        jnp.uint32(1), jnp.maximum(matched, 0).astype(jnp.uint32)
    )
    restricted = grounding.subject_domains.at[..., 0].set(
        grounding.subject_domains[..., 0] & ~matched_bit
    )
    repaired = repair_grounding(
        restricted,
        grounding.subject_valid,
        grounding.subject_capacities,
        grounding.subject_feasible,
        grounding.subject_matching,
        max_repairs=1,
    )
    fresh = ground_domains(
        restricted,
        grounding.subject_valid,
        grounding.subject_capacities,
    )

    assert repaired.feasible.tolist() == fresh.feasible.tolist()
    assert repaired.identity_masks.tolist() == fresh.identity_masks.tolist()

    work = _classify_action_matrix(
        state,
        authority,
        jnp.zeros((2, 1), dtype=jnp.int32),
        jnp.ones((2, 1), dtype=jnp.bool_),
        topology,
        all_outer=True,
        variant_limit=3,
    )
    action_grounding = work.variants.pre.view.grounding
    assert action_grounding.subject_domains.shape == (6, 0)
    assert action_grounding.subject_matching.shape == (6, 0)


@pytest.mark.jax
def test_required_actor_identities_match_complete_assignment_enumeration() -> None:
    """Witness repair finds identities required only by gotten-card capacity."""

    environment = jaxmarl.make("hanabi", num_agents=2, shuffle_player_order=False)
    _, authority = environment.reset(jax.random.PRNGKey(47))
    red_or_yellow_one = (
        jax.nn.one_hot(0, 25, dtype=jnp.float32)
        + jax.nn.one_hot(5, 25, dtype=jnp.float32)
    )
    visible_hand = jax.nn.one_hot(
        jnp.arange(20, 25), 25, dtype=jnp.float32
    ).reshape(5, 5, 5)
    authority = authority.replace(
        player_hands=authority.player_hands.at[1].set(visible_hand),
        card_knowledge=authority.card_knowledge.at[0].set(
            jnp.broadcast_to(red_or_yellow_one, (5, 25))
        ),
        ranks_revealed=authority.ranks_revealed.at[0, :, 0].set(1),
    )
    authority = jax.tree.map(lambda value: value[None], authority)
    topology = Topology.standard(2)
    state = HSM(topology).initialize(authority)
    views, _ = _project_safe_actions(
        state,
        authority,
        jnp.asarray([[0]], dtype=jnp.int32),
        topology,
        all_outer=True,
        variant_limit=1,
    )
    view = jax.tree.map(lambda value: value[:, 0], views)
    actor = jnp.zeros((1,), dtype=jnp.int8)
    context = good_touch_context(view, _boundary_pre(view, actor))
    grounding = view.grounding
    actor_cards = view.hand_card_ids[0, 0]
    actor_gotten = view.gotten[0, actor_cards]
    frame_gotten = jnp.concatenate(
        (actor_gotten, jnp.zeros_like(actor_gotten)), axis=0
    )
    expected = _brute_required_identity_mask(
        [int(mask) for mask in grounding.subject_domains[0]],
        [bool(value) for value in grounding.subject_valid[0]],
        [int(value) for value in grounding.subject_capacities[0]],
        [bool(value) for value in frame_gotten],
    )
    both_identities = (1 << 0) | (1 << 5)

    assert grounding.subject_domains[0, :5].tolist() == [both_identities] * 5
    assert expected == both_identities
    assert int(context.actor_required_identity_mask[0]) == expected


@pytest.mark.jax
def test_profiler_separates_literal_grounding_from_actor_guards() -> None:
    """Semantic guards narrow Posterior without changing Grounded."""

    environment = jaxmarl.make("hanabi", num_agents=2, shuffle_player_order=False)
    _, authority = environment.reset(jax.random.PRNGKey(53))
    authority = jax.tree.map(lambda value: value[None], authority)
    topology = Topology.standard(2)
    machine = HSM(topology)
    state = machine.initialize(authority)
    red_or_blue_one = (1 << 0) | (1 << 20)
    state = state.replace(
        variant_guard_masks=state.variant_guard_masks.at[0, 0, 0].set(red_or_blue_one)
    )

    profiled = _evaluate_actions_profiled(
        state,
        authority,
        jnp.asarray([[0]], dtype=jnp.int32),
        jnp.asarray([[True]]),
        topology,
    )
    views, _ = _project_safe_actions(
        state,
        authority,
        jnp.asarray([[0]], dtype=jnp.int32),
        topology,
    )
    expected = jnp.bitwise_or.reduce(
        jnp.where(
            views.variant_active[..., None, None, None],
            views.card_notes.masks,
            jnp.uint32(0),
        ),
        axis=1,
    )

    notes = profiled.evidence.card_note_masks
    assert jnp.array_equal(notes, expected)
    assert int(notes[0, 0, 0, int(CardNoteKind.GROUNDED)]) == (1 << 25) - 1
    assert int(notes[0, 0, 0, int(CardNoteKind.POSTERIOR)]) == red_or_blue_one
    assert int(notes[0, 1, 0, int(CardNoteKind.GROUNDED)]) == (1 << 25) - 1


@pytest.mark.jax
def test_trusted_variants_union_support_and_intersect_convention_trash() -> None:
    """Ambiguous promises stay broad and one variant cannot establish Trash."""

    environment = jaxmarl.make("hanabi", num_agents=2, shuffle_player_order=False)
    _, authority = environment.reset(jax.random.PRNGKey(59))
    visible = jnp.stack(
        tuple(jax.nn.one_hot(index, 25).reshape(5, 5) for index in range(5))
    )
    authority = authority.replace(player_hands=authority.player_hands.at[1].set(visible))
    authority = jax.tree.map(lambda value: value[None], authority)
    topology = Topology.standard(2)
    state = HSM(topology).initialize(authority)
    blue_four_five = (1 << 23) | (1 << 24)
    state = state.replace(
        variant_outer=state.variant_outer.at[0, 2].set(0),
        variant_guard_masks=state.variant_guard_masks.at[0, 2].set(
            state.variant_guard_masks[0, 0]
        ),
        variant_early_game=state.variant_early_game.at[0, 2].set(True),
        good_touch_card_id=state.good_touch_card_id.at[0, :2].set(
            jnp.asarray([0, 1], dtype=jnp.int8)
        ),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, :2].set(
            blue_four_five
        ),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, :2].set(5),
        route_variant_bits=state.route_variant_bits.at[0, 0].set(1),
        route_focus_card_id=state.route_focus_card_id.at[0, 0].set(0),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(1 << 23),
        route_final_kind=state.route_final_kind.at[0, 0].set(int(RouteKind.PLAY)),
    )

    views, _ = _project_safe_actions(
        state, authority, jnp.asarray([[0]]), topology, all_outer=False
    )
    notes, _ = _profile_card_notes(views)

    assert views.posterior_masks[0, 0, 0, :2].tolist() == [1 << 23, 1 << 24]
    assert views.posterior_masks[0, 2, 0, :2].tolist() == [blue_four_five] * 2
    assert jnp.array_equal(
        views.grounded_masks[0, 0], views.grounded_masks[0, 2]
    )
    assert int(notes[0, 0, 1, int(CardNoteKind.POSTERIOR)]) == blue_four_five
    assert int(notes[0, 0, 1, int(CardNoteKind.GOOD_TOUCH)]) == blue_four_five
    assert int(notes[0, 0, 1, int(CardNoteKind.TRASH)] & (1 << 23)) == 0


@pytest.mark.jax
def test_prompt_preserves_the_ordered_candidate_disjunction() -> None:
    """A Prompt requires one q without forcing its first candidate to q."""

    state, authority, topology = _prompt_projection_case(False)
    views, _ = _project_safe_actions(
        state, authority, jnp.asarray([[0]]), topology, variant_limit=1
    )

    first = (1 << 0) | (1 << 20)
    second = (1 << 0) | (1 << 10)
    assert views.posterior_masks[0, 0, 0, :2].tolist() == [first, second]
    assert int(views.card_notes.masks[0, 0, 0, 0, CardNoteKind.PROMPT]) == 1
    assert int(views.card_notes.masks[0, 0, 0, 1, CardNoteKind.PROMPT]) == 0


@pytest.mark.jax
def test_later_promise_redirects_the_current_prompt_candidate() -> None:
    """A later exact promise selects the first remaining q-capable candidate."""

    state, authority, topology = _prompt_projection_case(True)
    views, _ = _project_safe_actions(
        state, authority, jnp.asarray([[0]]), topology, variant_limit=1
    )

    assert views.posterior_masks[0, 0, 0, :2].tolist() == [1 << 20, 1]
    prompt = views.card_notes.masks[0, 0, 0, :2, CardNoteKind.PROMPT]
    assert prompt.tolist() == [0, 1]


@pytest.mark.jax
def test_future_prompt_is_not_charged_twice_by_a_prospective_clue() -> None:
    """A trusted connection may reuse a waiting visible Prompt promise."""

    state, authority, topology = _future_prompt_reuse_case()
    action = jnp.asarray([[15]], dtype=jnp.int32)
    legal = jnp.asarray([[True]])
    views, _ = _project_safe_actions(
        state,
        authority,
        action,
        topology,
        all_outer=True,
        variant_limit=3,
    )
    bob_r2 = int(state.hand_card_ids[0, 1, 1])

    assert int(views.card_notes.masks[0, 2, 1, 1, CardNoteKind.PROMPT]) == 0
    assert bool(views.grounding.stable_promised[0, 2, bob_r2])
    assert int(views.grounding.recipient_promise_capacities[0, 2, 1]) == 0

    work = _classify_action_matrix(
        state,
        authority,
        action,
        legal,
        topology,
        all_outer=True,
        variant_limit=3,
    )
    plan = work.variants.analysis.connection_plan
    cathy_supports_r3 = plan.valid[2] & (plan.identity_mask[2] == 1 << 2)

    assert work.result.follows.tolist() == [[True]]
    assert work.result.violations.tolist() == [[False]]
    assert work.result.capacity_overflow.tolist() == [[False]]
    assert bool(jnp.any(cathy_supports_r3))


@pytest.mark.jax
def test_profiler_retains_literal_beliefs_without_a_semantic_variant() -> None:
    """Literal Grounded and Trash survive an exhausted semantic disjunction."""

    environment = jaxmarl.make("hanabi", num_agents=2, shuffle_player_order=False)
    _, authority = environment.reset(jax.random.PRNGKey(61))
    authority = authority.replace(fireworks=authority.fireworks.at[0, 0].set(1))
    authority = jax.tree.map(lambda value: value[None], authority)
    topology = Topology.standard(2)
    state = HSM(topology).initialize(authority).replace(
        variant_outer=jnp.full((1, 32), -1, dtype=jnp.int8),
        variant_guard_masks=jnp.zeros((1, 32, 5), dtype=jnp.uint32),
        variant_early_game=jnp.zeros((1, 32), dtype=jnp.bool_),
    )

    profiled = _evaluate_actions_profiled(
        state,
        authority,
        jnp.asarray([[0]], dtype=jnp.int32),
        jnp.asarray([[True]]),
        topology,
    )

    notes = profiled.evidence.card_note_masks[0, 0]
    assert bool(jnp.all(notes[..., int(CardNoteKind.GROUNDED)] != 0))
    assert not bool(jnp.any(notes[..., int(CardNoteKind.POSTERIOR)]))
    assert bool(
        jnp.all(notes[:, int(CardNoteKind.TRASH)] & jnp.uint32(1) != 0)
    )


@pytest.mark.jax
def test_every_observer_subject_frame_grounds_the_visible_unique_copy() -> None:
    """All O/S frames retain B5 exactly when Donald's hand is uncertain."""

    environment = jaxmarl.make("hanabi", num_agents=5)
    _, authority = environment.reset(key_from_game_seed(1))
    topology = Topology.standard(5)
    batched = jax.tree.map(lambda value: value[None], authority)
    state = HSM(topology).initialize(batched)
    blue_five = 1 << 24
    holder = 3

    for subject in range(5):
        subject_state = authority.replace(
            cur_player_idx=jax.nn.one_hot(subject, 5, dtype=jnp.float32)
        )
        subject_batch = jax.tree.map(lambda value: value[None], subject_state)
        views, _ = _project_safe_actions(
            state,
            subject_batch,
            jnp.asarray([[0]], dtype=jnp.int32),
            topology,
            all_outer=True,
        )
        for observer in range(5):
            assert bool(views.variant_active[0, observer])
            assert int(views.grounding.subject_capacities[0, observer, 24]) == int(
                holder in (observer, subject)
            )
            assert int(views.grounding.observer_capacities[0, observer, 24]) == int(
                observer == holder
            )
            for modeled_owner in range(5):
                masks = views.grounded_masks[0, observer, modeled_owner]
                expected = observer == holder or modeled_owner == holder
                assert bool(jnp.all((masks & blue_five != 0) == expected))

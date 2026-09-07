"""Retained Prompt meanings and owner-relative response behavior."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from obl.obl_train.conventions.h_group import HSM
from obl.obl_train.conventions.h_group.authority import _project_safe_actions
from obl.obl_train.conventions.h_group.machine import _classify_action_matrix
from obl.obl_train.conventions.h_group.topology import Topology
from obl.obl_train.conventions.h_group.types import (
    FULL_IDENTITY_MASK,
    CardNoteKind,
    RouteKind,
)


def _prompt_projection_case(force_first: bool) -> tuple[object, object, Topology]:
    """Build a two-candidate R1 Prompt with optional first-card exclusion."""

    environment = jaxmarl.make("hanabi", num_agents=2, shuffle_player_order=False)
    _, authority = environment.reset(jax.random.PRNGKey(63))
    own_domains = (
        authority.card_knowledge.at[0, 0]
        .set(jax.nn.one_hot(0, 25) + jax.nn.one_hot(20, 25))
        .at[0, 1]
        .set(jax.nn.one_hot(0, 25) + jax.nn.one_hot(10, 25))
    )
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
            route_final_kind=state.route_final_kind.at[0, 1].set(int(RouteKind.PLAY)),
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
    hands = jax.nn.one_hot(jnp.asarray(identities), 25, dtype=jnp.float32).reshape(
        3, 5, 5, 5
    )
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
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, 0, :2, 0].set(
            jnp.asarray([bob_r1, bob_r2], dtype=jnp.int8)
        ),
        route_candidate_counts=state.route_candidate_counts.at[0, 0, :2].set(1),
        route_prerequisite_identity_masks=(
            state.route_prerequisite_identity_masks.at[0, 0, :2].set(
                jnp.asarray([1 << 0, 1 << 1], dtype=jnp.uint32)
            )
        ),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 0, :2].set(
            int(RouteKind.PROMPT)
        ),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, 0, :2].set(1),
        route_prerequisite_count=state.route_prerequisite_count.at[0, 0].set(2),
    )
    return state, authority, topology


@pytest.mark.jax
def test_prompt_preserves_the_ordered_candidate_disjunction() -> None:
    """A Prompt requires one q without forcing its first candidate to q."""

    state, authority, topology = _prompt_projection_case(False)
    views, _ = _project_safe_actions(
        state, authority, jnp.asarray([[0]]), topology, variant_limit=1
    )

    first = (1 << 0) | (1 << 20)
    second = (1 << 0) | (1 << 10)
    assert views.semantic_identity_masks[0, 0, 0, :2].tolist() == [first, second]
    assert int(views.card_notes.masks[0, 0, 0, 0, CardNoteKind.PROMPT]) == 1
    assert int(views.card_notes.masks[0, 0, 0, 1, CardNoteKind.PROMPT]) == 1


@pytest.mark.jax
def test_later_promise_redirects_the_current_prompt_candidate() -> None:
    """A later exact promise selects the first remaining q-capable candidate."""

    state, authority, topology = _prompt_projection_case(True)
    views, _ = _project_safe_actions(
        state, authority, jnp.asarray([[0]]), topology, variant_limit=1
    )

    assert views.semantic_identity_masks[0, 0, 0, :2].tolist() == [1 << 20, 1]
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

    assert int(views.card_notes.masks[0, 2, 1, 1, CardNoteKind.PROMPT]) == 2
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
def test_waiting_prompt_is_visible_without_authorizing_premature_responses() -> None:
    """Bob waits on R2 while Alice may play independently of Bob's R1 Prompt."""

    state, authority, topology = _future_prompt_reuse_case()
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 0, 0].set(
            jax.nn.one_hot(20, 25).reshape(5, 5)
        ),
        card_knowledge=authority.card_knowledge.at[0, 0, 0].set(jax.nn.one_hot(20, 25)),
    )
    state = state.replace(route_variant_bits=state.route_variant_bits.at[0, 0].set(7))
    state = jax.tree.map(lambda value: jnp.repeat(value, 2, axis=0), state)
    authority = jax.tree.map(lambda value: jnp.repeat(value, 2, axis=0), authority)
    authority = authority.replace(cur_player_idx=jax.nn.one_hot(jnp.asarray([0, 1]), 3))
    work = _classify_action_matrix(
        state,
        authority,
        jnp.asarray([[5, 6], [5, 6]]),
        jnp.ones((2, 2), dtype=jnp.bool_),
        topology,
        variant_limit=3,
    )

    assert int(work.views.card_notes.masks[0, 0, 1, 1, CardNoteKind.PROMPT]) == 2
    assert work.result.follows.tolist() == [[True, False], [True, False]]
    assert work.result.violations.tolist() == [[False, True], [False, True]]
    assert not bool(jnp.any(work.result.capacity_overflow))


@pytest.mark.jax
def test_waiting_finesse_is_gotten_only_in_its_observer_membership() -> None:
    """A waiting invisible clue protects its card before becoming actionable."""

    state, authority, topology = _future_prompt_reuse_case()
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 1, 1].set(1),
        ranks_revealed=authority.ranks_revealed.at[0, 1, 1].set(0),
    )
    state = state.replace(
        variant_guard_masks=state.variant_guard_masks.at[0, 1, 1].set(
            FULL_IDENTITY_MASK
        ),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 0, 1].set(
            int(RouteKind.FINESSE)
        ),
    )
    views, _ = _project_safe_actions(
        state,
        authority,
        jnp.asarray([[5]]),
        topology,
        all_outer=True,
        variant_limit=3,
    )
    bob_r2 = int(state.hand_card_ids[0, 1, 1])

    assert views.variant_active[0].tolist() == [True, True, True]
    assert int(views.card_notes.masks[0, 2, 1, 1, CardNoteKind.FINESSE]) == 2
    assert int(views.card_notes.ready_masks[0, 2, 1, 1, 2]) == 0
    assert views.gotten[0, :, bob_r2].tolist() == [False, False, True]

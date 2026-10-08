# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check clue meanings that depend on an observer's hidden cards.

Replay the reported rank-three clue and build smaller cases with ambiguous older
promises. Check each surviving interpretation, later literal resolution, and
storage use when some proposed meanings cannot fit the card copies.
"""

from __future__ import annotations

import functools
import time

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from rl.game import game_seed
from rl.conventions import h_group
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import rule_hierarchy
from rl.conventions.h_group import semantic_model
from rl.hsm_profiler import boundary_inspection
from rl.hsm_profiler import compilation
from tests.src.rl.conventions.h_group import (
    semantic_test_fixtures as semantic_cases,
)
from tests.src.rl.conventions.h_group import test_single_useful_clues

_step = jax.jit(h_group.HSM.step_selected, static_argnums=(0,))


@pytest.fixture(scope="module")
def rank_three_states() -> (
    tuple[h_group.HSM, object, hsm_types.HSMState, object, hsm_types.HSMState]
):
    """Replay the reported game through Bob's rank-three clue.

    Reset seed zero, compile the selected step, and replay the saved prefix and
    clue. Run the last update again to check its classification and print
    compilation, execution, and memory measurements.

    Returns:
        A tuple (machine, authority, before, after_authority, after) with the
        HSM, unbatched engine states, and matching batched HSM states before and
        after the clue.
    """

    # Replay the recorded prefix and retain the boundaries around Bob’s rank-three clue.
    environment = jaxmarl.make("hanabi", num_agents=5)
    _, authority = environment.reset(game_seed.key_from_game_seed(0))
    machine = h_group.HSM(game_topology.Topology.standard(5))
    initial = machine.initialize(boundary_inspection.batch(authority))
    started = time.perf_counter()
    selected_step = compilation.compile_selected_step(
        machine, initial, boundary_inspection.batch(authority)
    )
    compilation_seconds = time.perf_counter() - started
    authority, before, rng = boundary_inspection.replay_prefix(
        environment,
        selected_step,
        authority,
        initial,
        test_single_useful_clues.PREFIX,
        game_seed.runtime_key_from_game_seed(0),
    )
    after_authority, after, _ = boundary_inspection.replay_prefix(
        environment, selected_step, authority, before, (40,), rng
    )
    started = time.perf_counter()
    update = selected_step(
        before,
        boundary_inspection.batch(authority),
        boundary_inspection.batch(after_authority),
        jnp.asarray([40]),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    jax.block_until_ready(update)
    elapsed = time.perf_counter() - started
    print(
        f"selected compilation={compilation_seconds:.3f}s warm={elapsed:.3f}s"
    )
    print(f"selected memory={selected_step.memory_analysis()}")
    assert update.follows.tolist() == [True]
    assert update.violations.tolist() == [False]
    assert update.capacity_overflow.tolist() == [False]
    return machine, authority, before, after_authority, after


@pytest.fixture(scope="module")
def rank_three_views(
    rank_three_states: tuple[
        h_group.HSM, object, hsm_types.HSMState, object, hsm_types.HSMState
    ],
) -> hsm_types.SafeProjection:
    """Project all observers after the accepted rank-three clue.

    Read the final engine and HSM states from the shared replay fixture. Project
    one action with all 32 interpretation slots available so tests can inspect
    each observer's kept meanings.

    Args:
        rank_three_states: Shared tuple containing the HSM and engine/HSM states
            before and after the reported rank-three clue.

    Returns:
        SafeProjection with one game and all saved observer interpretation
        slots.
    """

    # Project each observer’s knowledge from the accepted rank-three boundary.
    machine, _, _, authority, state = rank_three_states
    views, _ = semantic_cases.project_views(
        state,
        boundary_inspection.batch(authority),
        jnp.asarray([[0]], dtype=jnp.int32),
        machine.topology,
        all_outer=True,
        variant_limit=hsm_types.MAX_OBSERVER_VARIANTS,
    )
    return views


@pytest.mark.jax
def test_rank_three_clue_preserves_donald_b3(
    rank_three_states: tuple[
        h_group.HSM, object, hsm_types.HSMState, object, hsm_types.HSMState
    ],
    rank_three_views: hsm_types.SafeProjection,
) -> None:
    """Check that Donald keeps his useful B3 after the side touch.

    Combine Donald's surviving card possibilities and verify that B3 and Emily's
    G3 promise remain possible without overflow. Check that Donald's B3 receives
    neither a Prompt nor a Finesse note.

    Args:
        rank_three_states: Shared tuple containing the HSM and engine/HSM states
            before and after the reported rank-three clue.
        rank_three_views: All observer views projected after the reported
            rank-three clue.
    """

    # Inspect Donald’s side-touched B3 and require its useful meaning to remain.
    views = rank_three_views
    state = rank_three_states[-1]
    donald = views.variant_active[0] & (views.outer_observer[0] == 3)
    support = jnp.bitwise_or.reduce(
        jnp.where(donald, views.semantic_identity_masks[0, :, 3, 1], 0)
    )
    assert bool(jnp.any(donald))
    assert int(support) & (1 << 22)
    assert not bool(jnp.any(state.capacity_overflow))
    focus = jnp.bitwise_or.reduce(
        jnp.where(
            donald,
            views.card_notes.masks[
                0, :, 4, 1, hsm_types.CardNoteKind.GOOD_TOUCH
            ],
            0,
        )
    )
    assert int(focus) & (1 << 12), "Donald must retain Emily's G3 clue meaning"
    notes, _ = semantic_cases.observer_card_notes(views, observer=3)
    assert int(notes[3, 1, hsm_types.CardNoteKind.PROMPT]) == 0
    assert int(notes[3, 1, hsm_types.CardNoteKind.FINESSE]) == 0


@pytest.mark.jax
def test_rank_three_clue_preserves_recipient_and_finesse_meanings(
    rank_three_views: hsm_types.SafeProjection,
) -> None:
    """Check the G2 Finesse, waiting G3 Play, and expendable side card.

    Read Cathy and Emily's notes from their own surviving views. Check Cathy's
    ready G2 Finesse, Emily's waiting G3 focus, and the side card's fully expendable
    possibilities without new useful meanings.

    Args:
        rank_three_views: All observer views projected after the reported
            rank-three clue.
    """

    # Inspect the same clue's recipient and supplier meanings, including its expendable side
    # card.
    green_two, green_three = 1 << 11, 1 << 12
    cathy_notes, cathy_ready = semantic_cases.observer_card_notes(
        rank_three_views, observer=2
    )
    assert int(cathy_notes[2, 3, hsm_types.CardNoteKind.FINESSE]) == green_two
    assert int(cathy_ready[2, 3, 2]) == green_two

    emily_notes, emily_ready = semantic_cases.observer_card_notes(
        rank_three_views, observer=4
    )
    assert (
        int(emily_notes[4, 1, hsm_types.CardNoteKind.GOOD_TOUCH]) == green_three
    )
    assert int(emily_notes[4, 1, hsm_types.CardNoteKind.PLAY]) == green_three
    assert int(emily_ready[4, 1, 0]) == 0
    side = emily_notes[4, 2]
    grounded = int(side[hsm_types.CardNoteKind.GROUNDED])
    assert grounded != 0
    expendable = int(side[hsm_types.CardNoteKind.TRASH] | side[hsm_types.CardNoteKind.DUPLICATED])
    assert grounded & ~expendable == 0
    assert int(side[hsm_types.CardNoteKind.GOOD_TOUCH]) == 0
    assert int(side[hsm_types.CardNoteKind.PLAY]) == 0
    assert int(side[hsm_types.CardNoteKind.PROMPT]) == 0
    assert int(side[hsm_types.CardNoteKind.FINESSE]) == 0


def _conditional_side_boundary(
    old_identity: int,
) -> tuple[h_group.HSM, object, hsm_types.HSMState]:
    """Build a G3 clue with an ambiguous older B3/B4 promise.

    Place the older blue card in Bob's hand and a G3 focus with a B3 side in
    Cathy's hand. Add literal knowledge and a shared useful promise that leaves
    the older blue rank unresolved.

    Args:
        old_identity: Actual identity of the older blue donor: 22 for B3 or 23
            for B4.

    Returns:
        A tuple (machine, authority, state) containing the three-player HSM and
        size-one batched engine and HSM states.
    """

    # Build the older ambiguous promise before introducing the green-three side clue.
    authority = semantic_cases.authority_boundary(
        3,
        {
            0: (0, 5, 10, 15, 20),
            1: (1, old_identity, 6, 16, 21),
            2: (12, 22, 3, 8, 18),
        },
        fireworks=(3, 3, 2, 3, 2),
    )
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 1, 0]
        .set(jax.nn.one_hot(1, 25))
        .at[0, 1, 1]
        .set(jax.nn.one_hot(22, 25) + jax.nn.one_hot(23, 25))
        .at[0, 2, 0]
        .set(jax.nn.one_hot(12, 25)),
        colors_revealed=authority.colors_revealed.at[0, 1, 1, 4].set(1),
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, 0].set(
            state.hand_card_ids[0, 1, 1]
        ),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 0].set(
            (1 << 22) | (1 << 23)
        ),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(7),
    )
    return machine, authority, state


def _rank_three_transition(
    machine: h_group.HSM, before: object, state: hsm_types.HSMState
) -> tuple[object, hsm_types.SafeProjection]:
    """Apply the rank-three clue and project its resulting meanings.

    Build the accepted clue's public after-state and run the compiled selected
    HSM update. Project every observer from that new state and return both the
    update and views.

    Args:
        machine: Three-player HSM configured for the controlled clue case.
        before: Size-one batched engine state before the rank-three clue.
        state: HSM state containing the older promises and observer
            restrictions.

    Returns:
        A tuple (update, views) containing the selected HSM update and all
        observer views after the clue.
    """

    # Apply the rank-three clue and project the resulting observer meanings.
    after = semantic_cases.after_clue(before, target=2, rank=2)
    update = _step(
        machine,
        state,
        before,
        after,
        jnp.asarray([27]),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    views, _ = semantic_cases.project_views(
        update.next_state,
        after,
        jnp.asarray([[0]]),
        machine.topology,
        all_outer=True,
        variant_limit=hsm_types.MAX_OBSERVER_VARIANTS,
    )
    return update, views


@pytest.mark.jax
@pytest.mark.parametrize("old_identity", (22, 23), ids=("B3", "B4"))
def test_side_promise_depends_on_hidden_older_copy(old_identity: int) -> None:
    """Check both side-card meanings despite the donor's hidden identity.

    Apply the clue with either physical blue donor and inspect Bob's surviving
    interpretations. Check that B3 donors make the side Duplicated, B4 donors keep it
    useful, and all interpretations keep the G3 focus.

    Args:
        old_identity: Actual identity of the older blue donor: 22 for B3 or 23
            for B4.
    """

    # Compare donor possibilities and require both conditional side-card meanings.
    machine, before, state = _conditional_side_boundary(old_identity)
    update, views = _rank_three_transition(machine, before, state)
    observer = views.variant_active[0] & (views.outer_observer[0] == 1)
    donor = views.semantic_identity_masks[0, :, 1, 1]
    redundant = observer & (donor == 1 << 22)
    useful = observer & (donor == 1 << 23)
    notes = views.card_notes.masks[0, :, 2]
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]
    assert bool(jnp.any(redundant)) and bool(jnp.any(useful))
    assert bool(
        jnp.all(notes[redundant, 1, hsm_types.CardNoteKind.GOOD_TOUCH] == 0)
    )
    assert bool(
        jnp.all(notes[redundant, 1, hsm_types.CardNoteKind.DUPLICATED] & (1 << 22))
    )
    assert bool(
        jnp.all(notes[useful, 1, hsm_types.CardNoteKind.GOOD_TOUCH] & (1 << 22))
    )
    assert bool(
        jnp.all(
            notes[observer, 0, hsm_types.CardNoteKind.GOOD_TOUCH] & (1 << 12)
        )
    )


def _add_observer_promise(
    authority: object,
    state: hsm_types.HSMState,
    slot: int,
    actual_identity: int,
    identity_mask: int,
) -> tuple[object, hsm_types.HSMState]:
    """Add an ambiguous useful promise to another observer-hand slot.

    Replace the slot's physical card, literal possibilities, and color mark. Add
    a Good Touch record for that stable card ID with membership in every
    currently occupied interpretation.

    Args:
        authority: Size-one batched engine state to update for the controlled
            case.
        state: HSM state containing the older promises and observer
            restrictions.
        slot: Hand slot in Bob's hand where the additional promise is installed.
        actual_identity: Physical identity index, from 0 through 24, for that
            card.
        identity_mask: Identity bits allowed by the card's knowledge and useful
            promise.

    Returns:
        A tuple (authority, state) with updated engine knowledge and the
        additional Good Touch fact.
    """

    # Attach the ambiguous useful promise to the requested observer-hand slot.
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 1, slot].set(
            jax.nn.one_hot(actual_identity, 25).reshape(5, 5)
        ),
        card_knowledge=authority.card_knowledge.at[0, 1, slot].set(
            (
                identity_mask
                & (jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32))
            )
            != 0
        ),
        colors_revealed=authority.colors_revealed.at[
            0, 1, slot, actual_identity // 5
        ].set(1),
    )
    membership = jnp.bitwise_or.reduce(
        jnp.where(
            state.variant_outer[0] >= 0,
            jnp.uint32(1) << jnp.arange(32, dtype=jnp.uint32),
            0,
        )
    )
    state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, 1].set(
            state.hand_card_ids[0, 1, slot]
        ),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 1].set(
            identity_mask
        ),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 1].set(
            membership
        ),
    )
    return authority, state


@pytest.mark.jax
def test_side_exception_preserves_other_hidden_clue_identity() -> None:
    """Check that the side exception retains its full hidden-card conditions.

    Add an older R3/R4 promise and apply the G3 clue with its blue side card.
    Check the supported red-blue combinations and each side promise, rejecting
    combinations that cannot justify the exception.
    """

    # Apply the side-card exception and inspect the retained conditions for the other
    # hidden identity.
    machine, before, state = _conditional_side_boundary(22)
    before = before.replace(
        fireworks=before.fireworks.at[0, 0, 2].set(0), score=before.score - 1
    )
    before, state = _add_observer_promise(
        before, state, 2, 2, (1 << 2) | (1 << 3)
    )
    update, views = _rank_three_transition(machine, before, state)
    observer = views.variant_active[0] & (views.outer_observer[0] == 1)
    blue = views.semantic_identity_masks[0, :, 1, 1]
    red = views.semantic_identity_masks[0, :, 1, 2]
    redundant = observer & (blue == 1 << 22) & (red == 1 << 2)
    useful = observer & (blue == 1 << 23)
    notes = views.card_notes.masks[0, :, 2]
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]
    assert bool(
        jnp.any(redundant)
    ), "The R3/B3 exception must retain its full meaning"
    assert bool(jnp.any(useful))
    assert bool(
        jnp.all(notes[redundant, 1, hsm_types.CardNoteKind.GOOD_TOUCH] == 0)
    )
    assert bool(
        jnp.all(notes[useful, 1, hsm_types.CardNoteKind.GOOD_TOUCH] & (1 << 22))
    )
    red_four = useful & (red == 1 << 3)
    assert bool(jnp.any(red_four))
    assert bool(
        jnp.all(
            notes[red_four, 1, hsm_types.CardNoteKind.GOOD_TOUCH]
            == ((1 << 2) | (1 << 22))
        )
    )
    assert bool(
        jnp.all(
            notes[observer, 0, hsm_types.CardNoteKind.GOOD_TOUCH] == 1 << 12
        )
    )
    assert not bool(
        jnp.any(observer & (blue == 1 << 22) & ((red & (1 << 3)) != 0))
    )


@pytest.mark.jax
def test_incompatible_conditional_meanings_preserve_literal_observer() -> None:
    """Check that failed clue meanings leave a possible observer alive.

    Add an incompatible G3 promise in Bob's interpretation and apply the clue.
    Check that the action still follows, Bob retains B3/B4 possibilities, and no
    new focus Good Touch meaning is added in his view.
    """

    # Make the semantic meanings conflict and check that literal observer knowledge
    # survives.
    machine, before, state = _conditional_side_boundary(22)
    before, state = _add_observer_promise(
        before, state, 2, 13, (1 << 12) | (1 << 13)
    )
    state = state.replace(
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 1].set(
            1 << 12
        ),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 1].set(
            1 << 1
        ),
    )
    update, views = _rank_three_transition(machine, before, state)
    observer = views.variant_active[0] & (views.outer_observer[0] == 1)
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]
    assert bool(
        jnp.any(observer)
    ), "Semantic contradiction must not erase the literal frame"
    blue = jnp.bitwise_or.reduce(
        jnp.where(observer, views.semantic_identity_masks[0, :, 1, 1], 0)
    )
    assert int(blue) == (1 << 22) | (1 << 23)
    notes = views.card_notes.masks[0, observer, 2]
    assert bool(jnp.all(notes[:, 0, hsm_types.CardNoteKind.GOOD_TOUCH] == 0))


def _discard_observer_chop(authority: object) -> object:
    """Discard Bob's first card and shift his hand without drawing.

    Move Bob's card and clue arrays one slot left and clear the final slot.
    Record the discarded R2, restore a clue token, advance the actor, and
    increment the turn.

    Args:
        authority: Size-one batched engine state to update for the controlled
            case.

    Returns:
        A new engine state with Bob's first card discarded and his hand shifted.
    """

    # Remove Bob’s first card and shift the remaining hand without a replacement draw.
    fields = {}
    for name in (
        "player_hands",
        "card_knowledge",
        "colors_revealed",
        "ranks_revealed",
    ):
        values = getattr(authority, name)
        shifted = values.at[:, 1, :-1].set(values[:, 1, 1:])
        fields[name] = shifted.at[:, 1, -1].set(0)
    return authority.replace(
        **fields,
        discard_pile=authority.discard_pile.at[0, 0, 0, 1].set(1),
        cur_player_idx=jnp.asarray([[0, 0, 1]]),
        info_tokens=authority.info_tokens.at[:, -1].set(1),
        turn=authority.turn + 1,
    )


def _assert_resolved_side_meanings(views, old_identity: int) -> None:
    """Check the donor and side meanings after a later literal clue.

    Select Bob's active interpretations and check that the shifted donor has its
    revealed identity. Require the G3 focus promise and the side's Good Touch
    status appropriate to a B3 or B4 donor.

    Args:
        views: Observer views after the donor's later literal rank clue.
        old_identity: Actual identity of the older blue donor: 22 for B3 or 23
            for B4.
    """

    # Inspect the donor and side card after the later literal clue resolves their
    # meanings.
    observer = views.variant_active[0] & (views.outer_observer[0] == 1)
    donor = views.semantic_identity_masks[0, :, 1, 0]
    notes = views.card_notes.masks[0, :, 2]
    assert bool(jnp.any(observer))
    assert bool(jnp.all(donor[observer] == (1 << old_identity)))
    assert bool(
        jnp.all(
            notes[observer, 0, hsm_types.CardNoteKind.GOOD_TOUCH] & (1 << 12)
        )
    )
    assert bool(
        jnp.all(
            notes[observer, 1, hsm_types.CardNoteKind.GOOD_TOUCH]
            == (0 if old_identity == 22 else 1 << 22)
        )
    )


@pytest.mark.jax
@pytest.mark.parametrize("old_identity", (22, 23), ids=("B3", "B4"))
def test_later_rank_clue_resolves_side_meaning_after_compaction(
    old_identity: int,
) -> None:
    """Check that a later rank clue resolves shifted conditional meanings.

    Apply the original clue, discard Bob's Chop, and verify the donor's stable
    ID after the hand shifts. Reveal the donor's rank and check the resolved
    side meanings without overflow.

    Args:
        old_identity: Actual identity of the older blue donor: 22 for B3 or 23
            for B4.
    """

    # Compact the hand, apply the later rank clue, and inspect the shifted conditional
    # meanings.
    machine, before, state = _conditional_side_boundary(old_identity)
    step = functools.partial(_step, machine)
    legal, reset = jnp.asarray([True]), jnp.asarray([False])
    after = semantic_cases.after_clue(before, target=2, rank=2)
    clued = step(state, before, after, jnp.asarray([27]), legal, reset)
    discarded = _discard_observer_chop(after)
    shifted = step(
        clued.next_state, after, discarded, jnp.asarray([0]), legal, reset
    )
    assert (
        shifted.next_state.hand_card_ids[0, 1, 0]
        == state.hand_card_ids[0, 1, 1]
    )
    revealed = semantic_cases.after_clue(
        discarded, next_player=0, target=1, rank=old_identity % 5
    )
    action = 27 if old_identity == 22 else 28
    resolved = step(
        shifted.next_state,
        discarded,
        revealed,
        jnp.asarray([action]),
        legal,
        reset,
    )
    views, _ = semantic_cases.project_views(
        resolved.next_state,
        revealed,
        jnp.asarray([[0]]),
        machine.topology,
        all_outer=True,
        variant_limit=hsm_types.MAX_OBSERVER_VARIANTS,
    )
    _assert_resolved_side_meanings(views, old_identity)
    assert not bool(jnp.any(resolved.capacity_overflow))


def _fill_actor_variants(
    state: hsm_types.HSMState, count: int
) -> hsm_types.HSMState:
    """Fill interpretation slots with copies of the actor's restrictions.

    Copy the first actor's observer seat and hand restrictions into extra slots
    up to count. Extend the older Good Touch fact's membership to every occupied
    slot in that range.

    Args:
        state: HSM state containing the older promises and observer
            restrictions.
        count: Total occupied interpretation slots, including the three starting
            slots.

    Returns:
        A new HSM state with the copied interpretations and expanded Good Touch
        membership.
    """

    # Populate the available interpretation slots with the actor’s current restrictions.
    return state.replace(
        variant_outer=state.variant_outer.at[0, 3:count].set(0),
        variant_guard_masks=state.variant_guard_masks.at[0, 3:count].set(
            state.variant_guard_masks[0, 0]
        ),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(
            (1 << count) - 1
        ),
    )


@pytest.mark.jax
@pytest.mark.parametrize("active_variants", (31, 32), ids=("fits", "overflows"))
def test_capacity_counts_only_complete_feasible_clue_meanings(
    active_variants: int,
) -> None:
    """Check capacity after rejecting an impossible Finesse branch.

    Add a possible G2 Finesse and fill interpretation storage to the requested
    size. Apply the clue and check whether the remaining complete meanings fit,
    including unchanged Route records and sticky overflow when they do not.

    Args:
        active_variants: Number of occupied slots before the clue: 31 leaves
            room, while 32 causes overflow.
    """

    # Reject the impossible Finesse branch before checking the remaining clue capacity.
    machine, before, state = _conditional_side_boundary(22)
    before = before.replace(
        fireworks=before.fireworks.at[0, 2, 1].set(0),
        score=before.score - 1,
        player_hands=before.player_hands.at[0, 1, 4].set(
            jax.nn.one_hot(11, 25).reshape(5, 5)
        ),
        card_knowledge=before.card_knowledge.at[0, 1, 4].set(
            jax.nn.one_hot(11, 25) + jax.nn.one_hot(0, 25)
        ),
    )
    state = _fill_actor_variants(state, active_variants)
    after = semantic_cases.after_clue(before, target=2, rank=2)
    update = _step(
        machine,
        state,
        before,
        after,
        jnp.asarray([27]),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    overflow = active_variants == 32
    assert update.capacity_overflow.tolist() == [overflow]
    assert update.follows.tolist() == [not overflow]
    assert update.violations.tolist() == [False]
    if overflow:
        retained = update.next_state.good_touch_card_id
        assert bool(
            jnp.all((retained < 0) | (retained == state.hand_card_ids[0, 1, 1]))
        )
        assert jnp.array_equal(
            update.next_state.route_variant_bits, state.route_variant_bits
        )
        assert update.next_state.capacity_overflow.tolist() == [True]


@pytest.mark.jax
def test_infeasible_existing_variant_frees_clue_capacity() -> None:
    """Check that an impossible old interpretation frees clue storage.

    Fill all interpretation slots, then give the last one an empty card
    restriction. Apply the clue and check that the freed space avoids overflow
    while both blue donor identities remain possible.
    """

    # Make an old interpretation impossible and check that its storage can be reused.
    machine, before, state = _conditional_side_boundary(22)
    state = _fill_actor_variants(state, 32)
    state = state.replace(
        variant_guard_masks=state.variant_guard_masks.at[0, -1, 0].set(0)
    )
    update, views = _rank_three_transition(machine, before, state)
    assert update.capacity_overflow.tolist() == [False]
    assert update.follows.tolist() == [True]
    observer = views.variant_active[0] & (views.outer_observer[0] == 1)
    blue = jnp.bitwise_or.reduce(
        jnp.where(observer, views.semantic_identity_masks[0, :, 1, 1], 0)
    )
    assert int(blue) == ((1 << 22) | (1 << 23))


@pytest.mark.jax
def test_literal_clue_releases_incompatible_variant_capacity() -> None:
    """Check that literal clue knowledge frees an incompatible slot.

    Fill storage and add a recipient interpretation whose focus is G2. Apply a
    rank-three clue and check that it succeeds without overflow and leaves only
    G3 focus support in surviving recipient views.
    """

    # Apply literal clue knowledge and inspect the capacity freed by an incompatible
    # interpretation.
    machine, before, state = _conditional_side_boundary(22)
    before = before.replace(
        card_knowledge=before.card_knowledge.at[0, 2, 0].set(
            jax.nn.one_hot(11, 25) + jax.nn.one_hot(12, 25)
        )
    )
    state = _fill_actor_variants(state, 32)
    state = state.replace(
        variant_outer=state.variant_outer.at[0, -1].set(2),
        variant_guard_masks=state.variant_guard_masks.at[0, -1].set(
            state.variant_guard_masks[0, 2].at[0].set(1 << 11)
        ),
    )
    update, views = _rank_three_transition(machine, before, state)
    assert update.capacity_overflow.tolist() == [False]
    assert update.follows.tolist() == [True]
    receiver = views.variant_active[0] & (views.outer_observer[0] == 2)
    assert bool(jnp.any(receiver))
    assert bool(
        jnp.all(views.semantic_identity_masks[0, receiver, 2, 0] == 1 << 12)
    )


@pytest.mark.jax
@pytest.mark.parametrize("supplier_role", ["prompt", "finesse"])
def test_capacity_filters_connections_after_ambiguous_supplier(
    supplier_role: str,
) -> None:
    """Keep feasible side meanings with the publicly justified supplier role.

    Args:
        supplier_role: Prompt for an ambiguous clued G2, or Finesse when the
            clued card is known G4 and therefore cannot supply G2.
    """

    # A possible Prompt takes priority: imagining that its card is G4 cannot
    # justify a Finesse. Rule out that Prompt publicly in the separate blind case.
    machine, before, state = _conditional_side_boundary(22)
    state = _fill_actor_variants(state, 27)
    prompted = supplier_role == "prompt"
    green_two, green_four = 1 << 11, 1 << 13
    before, state = _add_observer_promise(
        before, state, 2, 11 if prompted else 13,
        green_two | green_four if prompted else green_four,
    )
    before = before.replace(
        fireworks=before.fireworks.at[0, 2, 1].set(0),
        score=before.score - 1,
        player_hands=before.player_hands.at[0, 1, 4].set(
            jax.nn.one_hot(11, 25).reshape(5, 5)
        ),
        card_knowledge=before.card_knowledge.at[0, 1, 4].set(
            jax.nn.one_hot(11, 25) + jax.nn.one_hot(0, 25)
        ),
    )
    update, views = _rank_three_transition(machine, before, state)
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]
    observer = views.variant_active[0] & (views.outer_observer[0] == 1)
    clued = views.semantic_identity_masks[0, :, 1, 2]
    finesse = views.semantic_identity_masks[0, :, 1, 4]
    assert bool(jnp.any(observer))
    assert bool(jnp.all(clued[observer] == (green_two if prompted else green_four)))
    notes = views.card_notes.masks[0, observer, 1]
    assert bool(jnp.all(
        notes[:, 2, hsm_types.CardNoteKind.PROMPT] == (green_two if prompted else 0)
    ))
    assert bool(jnp.all(
        notes[:, 4, hsm_types.CardNoteKind.FINESSE] == (0 if prompted else green_two)
    ))
    if not prompted:
        assert bool(jnp.all(finesse[observer] == green_two))

    # Tight capacity must still retain both older-blue explanations and attach
    # the side's useful promise only to the interpretation with no older B3.
    blue = views.semantic_identity_masks[0, observer, 1, 1]
    assert int(jnp.bitwise_or.reduce(blue)) == (1 << 22) | (1 << 23)
    side = views.card_notes.masks[0, observer, 2, 1, hsm_types.CardNoteKind.GOOD_TOUCH]
    assert bool(jnp.all(side == jnp.where(blue == 1 << 22, 0, 1 << 22)))


def _completion_transition(*, fallback: bool = False):
    """Give the ambiguous blue clue before its supplier takes a turn.

    Args:
        fallback: Whether the physical focus and side are B4 and B5 instead.

    Returns:
        The machine, authority after the clue, and selected clue update.
    """
    # Keep Cathy's own cards hidden while Bob can distinguish his response duty.
    authority = test_single_useful_clues.completion_boundary(ambiguous_focus=True)
    if fallback:
        authority = authority.replace(
            player_hands=authority.player_hands.at[0, 2, 3].set(
                semantic_cases.card(23)
            ).at[0, 2, 2].set(semantic_cases.card(24))
        )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    after, clue = semantic_cases.selected_turn(
        machine.initialize(authority), authority, 19, num_players=3
    )
    assert clue.follows.tolist() == [True]
    assert clue.capacity_overflow.tolist() == [False]
    return machine, after, clue


def _completion_views(machine, authority, state):
    """Read each observer's complete retained completion interpretations.

    Args:
        machine: Three-player HSM owning the stored interpretations.
        authority: Matching batched engine boundary.
        state: Convention state after the clue or response.

    Returns:
        Observer views without merging the focus and side meanings.
    """
    # Preserve each interpretation so opposite side meanings cannot hide in a union.
    views, _ = semantic_cases.project_views(
        state, authority, jnp.asarray([[0]]), machine.topology,
        all_outer=True, variant_limit=hsm_types.MAX_OBSERVER_VARIANTS,
    )
    assert not bool(jnp.any(views.capacity_overflow))
    return views


@pytest.mark.jax
def test_completion_keeps_focus_and_side_meanings_in_the_same_interpretation():
    """Keep B5 with a trash side and B4 with a useful B5 side separately."""
    # Cathy sees Bob's potential B4 but has no negative-four clue on her own focus.
    machine, authority, clue = _completion_transition()
    views = _completion_views(machine, authority, clue.next_state)
    recipient = views.variant_active[0] & (views.outer_observer[0] == 2)
    focus = views.semantic_identity_masks[0, :, 2, 3]
    connected = recipient & (focus == 1 << 24)
    fallback = recipient & (focus == 1 << 23)
    notes = views.card_notes.masks[0, :, 2]

    # Each surviving focus identity must retain its matching side consequence.
    assert bool(jnp.any(connected)) and bool(jnp.any(fallback))
    assert bool(jnp.all((connected | fallback)[recipient]))
    assert bool(jnp.all(notes[connected, 2, hsm_types.CardNoteKind.GOOD_TOUCH] == 0))
    assert bool(jnp.all(
        notes[fallback, 2, hsm_types.CardNoteKind.GOOD_TOUCH] == 1 << 24
    ))
    # B5 becomes impossible beside the sole B5 focus, rather than becoming Trash.
    side_support = views.semantic_identity_masks[0, connected, 2, 2]
    assert bool(jnp.all(side_support != 0))
    assert bool(jnp.all((side_support & (1 << 24)) == 0))
    expendable = notes[connected, 2, hsm_types.CardNoteKind.TRASH] | notes[
        connected, 2, hsm_types.CardNoteKind.DUPLICATED
    ]
    assert bool(jnp.all((side_support & ~expendable) == 0))
    assert not bool(jnp.any(views.card_notes.ready_masks[0, recipient, 2, 3]))


@pytest.mark.jax
def test_successful_completion_response_resolves_focus_and_side_together():
    """Resolve the connected B5 and trash side when Bob supplies his B4."""
    # Respond through the real engine so board, card movement, and HSM agree.
    machine, authority, clue = _completion_transition()
    authority, response = semantic_cases.selected_turn(
        clue.next_state, authority, 9, num_players=3
    )
    assert response.follows.tolist() == [True]
    views = _completion_views(machine, authority, response.next_state)
    recipient = views.variant_active[0] & (views.outer_observer[0] == 2)
    notes = views.card_notes.masks[0, :, 2]

    # The resolved five is ready, and its side never inherits fallback's promise.
    assert bool(jnp.any(recipient))
    assert bool(jnp.all(notes[recipient, 3, hsm_types.CardNoteKind.PLAY] == 1 << 24))
    assert bool(jnp.all(notes[recipient, 2, hsm_types.CardNoteKind.GOOD_TOUCH] == 0))
    assert bool(jnp.all(
        views.card_notes.ready_masks[0, recipient, 2, 3, 0] == 1 << 24
    ))


@pytest.mark.jax
def test_completion_refusal_does_not_establish_the_direct_fallback():
    """Keep the connected interpretation when its established supplier refuses."""
    # Bob sees the actual B5, so discarding instead of supplying B4 is a refusal.
    machine, authority, clue = _completion_transition()
    authority, refusal = semantic_cases.selected_turn(
        clue.next_state, authority, 0, num_players=3
    )
    assert refusal.follows.tolist() == [False]
    assert refusal.violations.tolist() == [True]
    views = _completion_views(machine, authority, refusal.next_state)
    recipient = views.variant_active[0] & (views.outer_observer[0] == 2)
    focus = views.card_notes.masks[0, :, 2, 3, hsm_types.CardNoteKind.PLAY]

    # A violation provides no permission to replace B5 with an automatic B4 play.
    assert bool(jnp.any(recipient & ((focus & (1 << 24)) != 0)))
    assert not bool(jnp.all(focus[recipient] == 1 << 23))


@pytest.mark.jax
def test_permitted_nonresponse_keeps_the_direct_focus_and_useful_side():
    """Resolve the B4 focus and B5 side when Bob has no established duty."""
    # Bob sees Cathy's physical B4 and can leave his tentative response unanswered.
    machine, authority, clue = _completion_transition(fallback=True)
    inspected = jax.jit(
        semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
    )(
        clue.next_state, authority, jnp.asarray([[0]]), jnp.asarray([[True]]),
        machine.topology,
    )
    response_rule = int(rule_hierarchy.RuleKind.FINESSE_RESPONSE)
    assert not bool(inspected.evidence.rule_violations[0, 0, response_rule])
    authority, waited = semantic_cases.selected_turn(
        clue.next_state, authority, 0, num_players=3
    )
    views = _completion_views(machine, authority, waited.next_state)
    recipient = views.variant_active[0] & (views.outer_observer[0] == 2)
    notes = views.card_notes.masks[0, :, 2]

    # The ordinary fallback preserves its useful side instead of making it Trash.
    assert bool(jnp.any(recipient))
    assert bool(jnp.all(notes[recipient, 3, hsm_types.CardNoteKind.PLAY] == 1 << 23))
    assert bool(jnp.all(notes[recipient, 2, hsm_types.CardNoteKind.GOOD_TOUCH] == 1 << 24))
    assert bool(jnp.all(
        views.card_notes.ready_masks[0, recipient, 2, 3, 0] == 1 << 23
    ))


def _completion_with_available_facts(available: int):
    """Leave a chosen number of useful-fact rows for an ambiguous completion.

    Args:
        available: Number of initially free Good Touch rows.

    Returns:
        The machine, authority, and state with useful but full existing storage.
    """
    # Repeated valid R1 facts occupy storage without conflicting with blue meanings.
    authority = test_single_useful_clues.completion_boundary(ambiguous_focus=True)
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    occupied = hsm_types.MAX_GOOD_TOUCH_FACTS - available
    state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, :occupied].set(
            state.hand_card_ids[0, 0, 0]
        ),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, :occupied].set(1),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, :occupied].set(7),
    )
    return machine, authority, state


@pytest.mark.jax
@pytest.mark.parametrize("available", [2, 3, 4], ids=["overflows", "exact-fit", "fits"])
def test_completion_capacity_counts_distinct_facts_before_atomic_advancement(available):
    """Count separate focus meanings and side promises before accepting a clue.

    Args:
        available: Two rows overflow; three exactly fit, and four leave room.
    """
    # A recipient's B4 and B5 focus alternatives need distinct retained fact rows.
    machine, authority, state = _completion_with_available_facts(available)
    overflow = available == 2
    actions = jnp.arange(machine.topology.action_count)[None]
    catalogue = jax.jit(
        semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
    )(state, authority, actions, actions == 19, machine.topology)
    narrow = jax.jit(machine.evaluate_actions)(
        state, authority, jnp.asarray([[19]]), jnp.asarray([[True]]),
    )
    assert bool(catalogue.result.capacity_overflow[0, 19]) is overflow
    assert narrow.capacity_overflow.tolist() == [[overflow]]
    assert bool(catalogue.result.follows[0, 19]) is not overflow
    assert narrow.follows.tolist() == [[not overflow]]

    # The real commit agrees and cannot leave half of an explanation in storage.
    _, selected = semantic_cases.selected_turn(state, authority, 19, num_players=3)
    assert selected.capacity_overflow.tolist() == [overflow]
    assert selected.follows.tolist() == [not overflow]
    assert selected.violations.tolist() == [False]
    if overflow:
        assert selected.next_state.capacity_overflow.tolist() == [True]
        for field in state.__dataclass_fields__:
            if field.startswith(("route_", "good_touch_")):
                assert jnp.array_equal(
                    getattr(selected.next_state, field), getattr(state, field)
                )

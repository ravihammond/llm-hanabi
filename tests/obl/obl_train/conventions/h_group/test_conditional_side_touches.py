"""Side-touch exceptions preserve each observer's supported clue meanings."""

from __future__ import annotations

from functools import partial
from time import perf_counter

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from llm_hanabi.game_seed import key_from_game_seed, runtime_key_from_game_seed
from obl.obl_train.conventions.h_group import HSM
from obl.obl_train.conventions.h_group.authority import _project_safe_actions
from obl.obl_train.conventions.h_group.profiler.execution import compile_selected_step
from obl.obl_train.conventions.h_group.profiler.inspection import _batch, _replay_prefix
from obl.obl_train.conventions.h_group.topology import Topology
from obl.obl_train.conventions.h_group.types import (
    MAX_OBSERVER_VARIANTS,
    CardNoteKind,
    HSMState,
    _SafeProjection,
)
from tests.obl.obl_train.conventions.h_group.test_semantic_examples import (
    _after_clue,
    _authority_boundary,
)
from tests.obl.obl_train.conventions.h_group.test_single_useful_clues import PREFIX

_project_views = jax.jit(
    _project_safe_actions,
    static_argnames=("topology", "all_outer", "variant_limit"),
)
_step = jax.jit(HSM.step_selected, static_argnums=(0,))


@pytest.fixture(scope="module")
def rank_three_states() -> tuple[HSM, object, HSMState, object, HSMState]:
    """Replay the real boundary and accept Bob's rank-three clue once."""

    environment = jaxmarl.make("hanabi", num_agents=5)
    _, authority = environment.reset(key_from_game_seed(0))
    machine = HSM(Topology.standard(5))
    initial = machine.initialize(_batch(authority))
    started = perf_counter()
    selected_step = compile_selected_step(machine, initial, _batch(authority))
    compilation = perf_counter() - started
    authority, before, rng = _replay_prefix(
        environment,
        selected_step,
        authority,
        initial,
        PREFIX,
        runtime_key_from_game_seed(0),
    )
    after_authority, after, _ = _replay_prefix(
        environment, selected_step, authority, before, (40,), rng
    )
    started = perf_counter()
    update = selected_step(
        before,
        _batch(authority),
        _batch(after_authority),
        jnp.asarray([40]),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    jax.block_until_ready(update)
    print(f"selected compilation={compilation:.3f}s warm={perf_counter()-started:.3f}s")
    print(f"selected memory={selected_step.memory_analysis()}")
    assert update.follows.tolist() == [True]
    assert update.violations.tolist() == [False]
    assert update.capacity_overflow.tolist() == [False]
    return machine, authority, before, after_authority, after


@pytest.fixture(scope="module")
def rank_three_views(
    rank_three_states: tuple[HSM, object, HSMState, object, HSMState],
) -> _SafeProjection:
    """Project every observer once after the accepted real rank-three clue."""

    machine, _, _, authority, state = rank_three_states
    views, _ = _project_views(
        state,
        _batch(authority),
        jnp.asarray([[0]], dtype=jnp.int32),
        machine.topology,
        all_outer=True,
        variant_limit=MAX_OBSERVER_VARIANTS,
    )
    return views


def _observer_card_notes(
    views: _SafeProjection, observer: int
) -> tuple[jax.Array, jax.Array]:
    """Collect an observer's surviving card meanings and response readiness."""

    active = views.variant_active[0] & (views.outer_observer[0] == observer)
    assert bool(jnp.any(active))
    notes = views.card_notes.masks[0]
    ready = views.card_notes.ready_masks[0]
    return tuple(
        jnp.bitwise_or.reduce(jnp.where(active[:, None, None, None], values, 0), axis=0)
        for values in (notes, ready)
    )


@pytest.mark.jax
def test_rank_three_clue_preserves_donald_b3(
    rank_three_states: tuple[HSM, object, HSMState, object, HSMState],
    rank_three_views: _SafeProjection,
) -> None:
    """An allowed duplicate side touch cannot exclude Donald's useful B3."""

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
            donald, views.card_notes.masks[0, :, 4, 1, CardNoteKind.GOOD_TOUCH], 0
        )
    )
    assert int(focus) & (1 << 12), "Donald must retain Emily's G3 clue meaning"
    notes, _ = _observer_card_notes(views, observer=3)
    assert int(notes[3, 1, CardNoteKind.PROMPT]) == 0
    assert int(notes[3, 1, CardNoteKind.FINESSE]) == 0


@pytest.mark.jax
def test_rank_three_clue_preserves_recipient_and_finesse_meanings(
    rank_three_views: _SafeProjection,
) -> None:
    """Cathy can finesse G2 while Emily holds G3 and identifies her Trash side."""

    green_two, green_three = 1 << 11, 1 << 12
    cathy_notes, cathy_ready = _observer_card_notes(rank_three_views, observer=2)
    assert int(cathy_notes[2, 3, CardNoteKind.FINESSE]) == green_two
    assert int(cathy_ready[2, 3, 2]) == green_two

    emily_notes, emily_ready = _observer_card_notes(rank_three_views, observer=4)
    assert int(emily_notes[4, 1, CardNoteKind.GOOD_TOUCH]) == green_three
    assert int(emily_notes[4, 1, CardNoteKind.PLAY]) == green_three
    assert int(emily_ready[4, 1, 0]) == 0
    side = emily_notes[4, 2]
    grounded = int(side[CardNoteKind.GROUNDED])
    assert grounded != 0
    assert grounded & ~int(side[CardNoteKind.TRASH]) == 0
    assert int(side[CardNoteKind.GOOD_TOUCH]) == 0
    assert int(side[CardNoteKind.PLAY]) == 0
    assert int(side[CardNoteKind.PROMPT]) == 0
    assert int(side[CardNoteKind.FINESSE]) == 0


def _conditional_side_boundary(old_identity: int) -> tuple[HSM, object, HSMState]:
    """Build a hidden B3/B4 promise and a direct G3 clue with a B3 side."""

    authority = _authority_boundary(
        3,
        {0: (0, 5, 10, 15, 20), 1: (1, old_identity, 6, 16, 21), 2: (12, 22, 3, 8, 18)},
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
    machine = HSM(Topology.standard(3))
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
    machine: HSM, before: object, state: HSMState
) -> tuple[object, _SafeProjection]:
    """Apply the controlled rank-three clue and project all observer meanings."""

    after = _after_clue(before, target=2, rank=2)
    update = _step(
        machine,
        state,
        before,
        after,
        jnp.asarray([27]),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    views, _ = _project_views(
        update.next_state,
        after,
        jnp.asarray([[0]]),
        machine.topology,
        all_outer=True,
        variant_limit=MAX_OBSERVER_VARIANTS,
    )
    return update, views


@pytest.mark.jax
@pytest.mark.parametrize("old_identity", (22, 23), ids=("B3", "B4"))
def test_side_promise_depends_on_hidden_older_copy(old_identity: int) -> None:
    """Retain complete clue alternatives independently of hidden truth."""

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
    assert bool(jnp.all(notes[redundant, 1, CardNoteKind.GOOD_TOUCH] == 0))
    assert bool(jnp.all(notes[redundant, 1, CardNoteKind.TRASH] & (1 << 22)))
    assert bool(jnp.all(notes[useful, 1, CardNoteKind.GOOD_TOUCH] & (1 << 22)))
    assert bool(jnp.all(notes[observer, 0, CardNoteKind.GOOD_TOUCH] & (1 << 12)))


def _add_observer_promise(
    authority: object,
    state: HSMState,
    slot: int,
    actual_identity: int,
    identity_mask: int,
) -> tuple[object, HSMState]:
    """Add a second ambiguous clued card to the controlled observer's hand."""

    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 1, slot].set(
            jax.nn.one_hot(actual_identity, 25).reshape(5, 5)
        ),
        card_knowledge=authority.card_knowledge.at[0, 1, slot].set(
            (identity_mask & (jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32))) != 0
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
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 1].set(membership),
    )
    return authority, state


@pytest.mark.jax
def test_side_exception_preserves_other_hidden_clue_identity() -> None:
    """An older R3/R4 also affects whether the receiver knows the B3 side is Trash."""

    machine, before, state = _conditional_side_boundary(22)
    before = before.replace(
        fireworks=before.fireworks.at[0, 0, 2].set(0), score=before.score - 1
    )
    before, state = _add_observer_promise(before, state, 2, 2, (1 << 2) | (1 << 3))
    update, views = _rank_three_transition(machine, before, state)
    observer = views.variant_active[0] & (views.outer_observer[0] == 1)
    blue = views.semantic_identity_masks[0, :, 1, 1]
    red = views.semantic_identity_masks[0, :, 1, 2]
    redundant = observer & (blue == 1 << 22) & (red == 1 << 2)
    useful = observer & (blue == 1 << 23)
    notes = views.card_notes.masks[0, :, 2]
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]
    assert bool(jnp.any(redundant)), "The R3/B3 exception must retain its full meaning"
    assert bool(jnp.any(useful))
    assert bool(jnp.all(notes[redundant, 1, CardNoteKind.GOOD_TOUCH] == 0))
    assert bool(jnp.all(notes[useful, 1, CardNoteKind.GOOD_TOUCH] & (1 << 22)))
    red_four = useful & (red == 1 << 3)
    assert bool(jnp.any(red_four))
    assert bool(
        jnp.all(notes[red_four, 1, CardNoteKind.GOOD_TOUCH] == ((1 << 2) | (1 << 22)))
    )
    assert bool(jnp.all(notes[observer, 0, CardNoteKind.GOOD_TOUCH] == 1 << 12))
    assert not bool(jnp.any(observer & (blue == 1 << 22) & ((red & (1 << 3)) != 0)))


@pytest.mark.jax
def test_incompatible_conditional_meanings_preserve_literal_observer() -> None:
    """Failed conditional interpretations preserve a physically possible observer."""

    machine, before, state = _conditional_side_boundary(22)
    before, state = _add_observer_promise(before, state, 2, 13, (1 << 12) | (1 << 13))
    state = state.replace(
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 1].set(1 << 12),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 1].set(1 << 1),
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
    assert bool(jnp.all(notes[:, 0, CardNoteKind.GOOD_TOUCH] == 0))


def _discard_observer_chop(authority: object) -> object:
    """Discard the observer's known R2 and compact its hand without drawing."""

    fields = {}
    for name in ("player_hands", "card_knowledge", "colors_revealed", "ranks_revealed"):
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


@pytest.mark.jax
@pytest.mark.parametrize("old_identity", (22, 23), ids=("B3", "B4"))
def test_later_rank_clue_resolves_side_meaning_after_compaction(
    old_identity: int,
) -> None:
    """Resolve the conditional promise using literal evidence after a shift."""

    machine, before, state = _conditional_side_boundary(old_identity)
    step = partial(_step, machine)
    legal, reset = jnp.asarray([True]), jnp.asarray([False])
    after = _after_clue(before, target=2, rank=2)
    clued = step(state, before, after, jnp.asarray([27]), legal, reset)
    discarded = _discard_observer_chop(after)
    shifted = step(clued.next_state, after, discarded, jnp.asarray([0]), legal, reset)
    assert shifted.next_state.hand_card_ids[0, 1, 0] == state.hand_card_ids[0, 1, 1]
    revealed = _after_clue(discarded, next_player=0, target=1, rank=old_identity % 5)
    action = 27 if old_identity == 22 else 28
    resolved = step(
        shifted.next_state, discarded, revealed, jnp.asarray([action]), legal, reset
    )
    views, _ = _project_views(
        resolved.next_state,
        revealed,
        jnp.asarray([[0]]),
        machine.topology,
        all_outer=True,
        variant_limit=MAX_OBSERVER_VARIANTS,
    )
    observer = views.variant_active[0] & (views.outer_observer[0] == 1)
    donor = views.semantic_identity_masks[0, :, 1, 0]
    notes = views.card_notes.masks[0, :, 2]
    assert bool(jnp.any(observer))
    assert bool(jnp.all(donor[observer] == (1 << old_identity)))
    assert bool(jnp.all(notes[observer, 0, CardNoteKind.GOOD_TOUCH] & (1 << 12)))
    assert bool(
        jnp.all(
            notes[observer, 1, CardNoteKind.GOOD_TOUCH]
            == (0 if old_identity == 22 else 1 << 22)
        )
    )
    assert not bool(jnp.any(resolved.capacity_overflow))


def _fill_actor_variants(state: HSMState, count: int) -> HSMState:
    """Occupy variant storage with inherited copies of the giver's frame."""

    return state.replace(
        variant_outer=state.variant_outer.at[0, 3:count].set(0),
        variant_guard_masks=state.variant_guard_masks.at[0, 3:count].set(
            state.variant_guard_masks[0, 0]
        ),
        variant_early_game=state.variant_early_game.at[0, 3:count].set(True),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(
            (1 << count) - 1
        ),
    )


@pytest.mark.jax
@pytest.mark.parametrize("active_variants", (31, 32), ids=("fits", "overflows"))
def test_capacity_counts_only_complete_feasible_clue_meanings(
    active_variants: int,
) -> None:
    """Two final meanings fit even when an intermediate finesse branch cannot."""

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
    after = _after_clue(before, target=2, rank=2)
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
    """A physically impossible old frame cannot consume a new clue's capacity."""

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
    """The new literal clue frees incompatible receiver frames before side allocation."""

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
    assert bool(jnp.all(views.semantic_identity_masks[0, receiver, 2, 0] == 1 << 12))


@pytest.mark.jax
def test_capacity_filters_connections_after_an_ambiguous_clued_supplier() -> None:
    """An initially possible clued supplier does not charge impossible finesse leaves."""

    machine, before, state = _conditional_side_boundary(22)
    state = _fill_actor_variants(state, 27)
    before, state = _add_observer_promise(before, state, 2, 13, (1 << 11) | (1 << 13))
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
    assert bool(jnp.any(observer & (clued == 1 << 11)))
    assert bool(jnp.any(observer & (clued == 1 << 13) & (finesse == 1 << 11)))
    assert not bool(jnp.any(observer & (clued == 1 << 13) & ((finesse & 1) != 0)))

"""Documented Level-1 semantics through the public forward-HSM interface."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from obl.obl_train.conventions.h_group import HSM
from obl.obl_train.conventions.h_group.authority import _project_safe_actions
from obl.obl_train.conventions.h_group.machine import _evaluate_actions_profiled
from obl.obl_train.conventions.h_group.topology import Topology
from obl.obl_train.conventions.h_group.types import (
    ROUTE_KIND_MASK,
    SAVE_TWO_FLAG,
    CardNoteKind,
    RouteKind,
)


def _card(identity: int) -> jax.Array:
    """Return one JAXMARL physical card tensor for an identity index."""

    return jax.nn.one_hot(identity, 25, dtype=jnp.float32).reshape(5, 5)


def _authority_boundary(
    num_players: int,
    hands_by_player: dict[int, tuple[int, ...]],
    *,
    fireworks: tuple[int, ...],
) -> object:
    """Build a batched authority boundary with selected physical hands.

    Args:
        num_players: Number of players in the authority topology.
        hands_by_player: Physical identity indices keyed by player seat.
        fireworks: Installed firework height for each color.

    Returns:
        The requested batched JAXMARL authority state.
    """

    environment = jaxmarl.make(
        "hanabi", num_agents=num_players, shuffle_player_order=False
    )
    _, authority = environment.reset(jax.random.PRNGKey(0))
    hands = authority.player_hands
    for player, identities in hands_by_player.items():
        physical = jnp.stack([_card(identity) for identity in identities])
        hands = hands.at[player].set(physical)
    stacks = jnp.zeros_like(authority.fireworks)
    for color, height in enumerate(fireworks):
        stacks = stacks.at[color, :height].set(1)
    authority = authority.replace(
        player_hands=hands,
        fireworks=stacks,
        score=jnp.asarray(sum(fireworks), dtype=jnp.int32),
    )
    return jax.tree.map(lambda value: value[None], authority)


def _boundary(
    recipient_identities: tuple[int, ...], *, fireworks: tuple[int, ...]
) -> object:
    """Build the existing two-player documented authority boundary."""

    return _authority_boundary(2, {1: recipient_identities}, fireworks=fireworks)


def _after_clue(
    authority: object,
    *,
    next_player: int = 1,
    target: int | None = None,
    color: int | None = None,
    rank: int | None = None,
) -> object:
    """Advance public turn and optional literal facts after an accepted clue."""

    current_player = jnp.zeros_like(authority.cur_player_idx)
    current_player = current_player.at[:, next_player].set(1)
    after = authority.replace(
        cur_player_idx=current_player,
        info_tokens=authority.info_tokens.at[:, -1].set(0),
        turn=authority.turn + 1,
    )
    if target is None:
        return after
    identities = jnp.argmax(
        authority.player_hands[:, target].reshape(1, -1, 25), axis=2
    )
    values = identities // 5 if color is not None else identities % 5
    clue_value = color if color is not None else rank
    touched = values == clue_value
    identity_axis = jnp.arange(25)
    matches = (
        identity_axis // 5 == color if color is not None else identity_axis % 5 == rank
    )
    allowed = jnp.where(touched[..., None], matches, ~matches)
    knowledge = after.card_knowledge.at[:, target].set(
        after.card_knowledge[:, target] * allowed
    )
    if color is not None:
        colors = after.colors_revealed.at[:, target, :, color].set(touched)
        return after.replace(card_knowledge=knowledge, colors_revealed=colors)
    ranks = after.ranks_revealed.at[:, target, :, rank].set(touched)
    return after.replace(card_knowledge=knowledge, ranks_revealed=ranks)


@pytest.fixture
def double_chop_twos() -> tuple[HSM, object, object]:
    """Return a three-player boundary with two Y2 chops and one gotten R2."""

    authority = _authority_boundary(
        3,
        {
            0: (0, 5, 10, 15, 20),
            1: (6, 1, 2, 13, 19),
            2: (6, 1, 12, 18, 24),
        },
        fireworks=(0, 0, 0, 0, 0),
    )
    machine = HSM(Topology.standard(3))
    known_r2 = jax.nn.one_hot(1, 25, dtype=jnp.float32)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 1, 1].set(known_r2),
        ranks_revealed=authority.ranks_revealed.at[0, 1, 1, 1].set(1),
    )
    return machine, authority, machine.initialize(authority)


def _after_play(authority: object, *, color: int, rank: int) -> object:
    """Build public post-state facts for a no-draw successful slot-zero play."""

    shifted = authority.player_hands.at[:, 1, :-1].set(authority.player_hands[:, 1, 1:])
    shifted = shifted.at[:, 1, -1].set(0)
    return authority.replace(
        player_hands=shifted,
        fireworks=authority.fireworks.at[:, color, rank].set(1),
        cur_player_idx=jnp.asarray([[1.0, 0.0]], dtype=jnp.float32),
        score=authority.score + 1,
        turn=authority.turn + 1,
    )


def _after_discard(authority: object) -> object:
    """Build public post-state facts for a no-draw slot-zero discard."""

    shifted = authority.player_hands.at[:, 0, :-1].set(authority.player_hands[:, 0, 1:])
    shifted = shifted.at[:, 0, -1].set(0)
    return authority.replace(
        player_hands=shifted,
        cur_player_idx=jnp.asarray([[0.0, 1.0]], dtype=jnp.float32),
        turn=authority.turn + 1,
    )


@pytest.mark.jax
def test_duplicate_green_three_clues_violate_documented_good_touch() -> None:
    """Both color and rank clues fail when they newly touch duplicate green 3s."""

    authority = _boundary((12, 18, 12, 1, 17), fireworks=(0, 0, 2, 0, 0))
    topology = Topology.standard(2)
    machine = HSM(topology)

    result = machine.evaluate_actions(
        machine.initialize(authority),
        authority,
        jnp.asarray([[12, 17]], dtype=jnp.int32),
        jnp.ones((1, 2), dtype=jnp.bool_),
    )

    assert result.follows.tolist() == [[False, False]]
    assert result.violations.tolist() == [[True, True]]
    assert result.capacity_overflow.tolist() == [[False, False]]


@pytest.mark.jax
def test_double_chop_twos_allow_clean_and_side_bad_saves(
    double_chop_twos: tuple[HSM, object, object],
) -> None:
    """Either Y2 chop may be saved despite Cathy's unavoidable side Bad Touch."""

    machine, authority, state = double_chop_twos
    actions = jnp.asarray([[21, 26]], dtype=jnp.int32)
    profiled = _evaluate_actions_profiled(
        state,
        authority,
        actions,
        jnp.ones_like(actions, dtype=jnp.bool_),
        machine.topology,
    )

    assert tuple(
        int(jnp.argmax(authority.player_hands[0, player, 0])) for player in (1, 2)
    ) == (6, 6)
    assert profiled.evidence.focus_slot.tolist() == [[0, 0]]
    assert profiled.evidence.focus_card_id.tolist() == [[5, 10]]
    assert profiled.evidence.two_save_meaning.tolist() == [[True, True]]
    assert profiled.evidence.save_principle.tolist() == [[True, True]]
    assert profiled.evidence.good_touch.tolist() == [[True, False]]
    assert profiled.result.follows.tolist() == [[True, True]]
    assert profiled.result.violations.tolist() == [[False, False]]

    clue = machine.step_selected(
        state,
        authority,
        _after_clue(authority, next_player=1, target=2, rank=1),
        jnp.asarray([26], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    cathy_y2 = int(state.hand_card_ids[0, 2, 0])
    active_save = (
        (clue.next_state.route_variant_bits[0] != 0)
        & (clue.next_state.route_final_kind[0] & ROUTE_KIND_MASK == int(RouteKind.SAVE))
        & (clue.next_state.route_final_kind[0] & SAVE_TWO_FLAG != 0)
        & (clue.next_state.route_focus_card_id[0] == cathy_y2)
    )

    assert clue.follows.tolist() == [True]
    assert clue.violations.tolist() == [False]
    assert bool(jnp.any(active_save))
    assert not bool(jnp.any(clue.next_state.good_touch_variant_bits))


@pytest.mark.jax
def test_accepted_violating_clue_blocks_duplicate_two_save(
    double_chop_twos: tuple[HSM, object, object],
) -> None:
    """Getting either Y2 blocks every later clue to its duplicate."""

    machine, authority, state = double_chop_twos
    after = _after_clue(authority, next_player=1, target=1, color=1)
    clue = machine.step_selected(
        state,
        authority,
        after,
        jnp.asarray([11], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    assert clue.follows.tolist() == [False]
    assert clue.violations.tolist() == [True]
    assert int(after.colors_revealed[0, 1, 0, 1]) == 1
    assert not bool(jnp.any(clue.next_state.good_touch_variant_bits))
    assert not bool(jnp.any(clue.next_state.route_variant_bits))

    actions = jnp.asarray([[11, 21]], dtype=jnp.int32)
    profiled = _evaluate_actions_profiled(
        clue.next_state,
        after,
        actions,
        jnp.ones_like(actions, dtype=jnp.bool_),
        machine.topology,
    )

    assert profiled.result.follows.tolist() == [[False, False]]
    assert profiled.result.violations.tolist() == [[True, True]]
    assert not bool(profiled.evidence.two_save_meaning[0, 1])
    assert not bool(profiled.evidence.save_principle[0, 1])

    known_red_one = jax.nn.one_hot(0, 25, dtype=jnp.float32)
    later = after.replace(
        card_knowledge=after.card_knowledge.at[0, 1, 0].set(known_red_one),
        fireworks=after.fireworks.at[0, 0, 0].set(1),
    )
    later_state = clue.next_state.replace(
        variant_guard_masks=clue.next_state.variant_guard_masks.at[0, 1, 0].set(1)
    )
    later_result = machine.evaluate_actions(
        later_state,
        later,
        jnp.asarray([[0]], dtype=jnp.int32),
        jnp.asarray([[True]]),
    )

    assert later_result.follows.tolist() == [[True]]
    assert later_result.violations.tolist() == [[False]]


@pytest.mark.jax
def test_known_playable_card_follows_without_a_route() -> None:
    """Owner knowledge alone licenses a card whose identities can all play."""

    authority = _authority_boundary(
        2,
        {0: (0, 6, 12, 18, 24)},
        fireworks=(0, 0, 0, 0, 0),
    )
    rank_ones = (jnp.arange(25) % 5 == 0).astype(jnp.float32)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, 0].set(rank_ones)
    )
    topology = Topology.standard(2)
    machine = HSM(topology)

    result = machine.evaluate_actions(
        machine.initialize(authority),
        authority,
        jnp.asarray([[topology.hand_size]], dtype=jnp.int32),
        jnp.asarray([[True]]),
    )

    assert result.follows.tolist() == [[True]]
    assert result.violations.tolist() == [[False]]


@pytest.mark.jax
def test_playable_chop_clue_licenses_play_and_protects_against_discard() -> None:
    """A direct clue to playable chop follows, licenses play, and forbids discard."""

    authority = _boundary((0, 24, 23, 22, 21), fireworks=(0, 0, 0, 0, 0))
    topology = Topology.standard(2)
    machine = HSM(topology)
    after = _after_clue(authority, target=1, rank=0)
    clue = machine.step_selected(
        machine.initialize(authority),
        authority,
        after,
        jnp.asarray([15], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )

    response = machine.evaluate_actions(
        clue.next_state,
        after,
        jnp.asarray([[0, 5]], dtype=jnp.int32),
        jnp.ones((1, 2), dtype=jnp.bool_),
    )

    assert clue.follows.tolist() == [True]
    assert clue.violations.tolist() == [False]
    assert response.follows.tolist() == [[False, True]]
    assert response.violations.tolist() == [[True, False]]


@pytest.mark.jax
def test_runtime_projection_exposes_grounded_good_touch_and_play_notes() -> None:
    """One authoritative projection retains overlapping current card notes."""

    authority = _boundary((0, 24, 23, 22, 21), fireworks=(0, 0, 0, 0, 0))
    topology = Topology.standard(2)
    machine = HSM(topology)
    after = _after_clue(authority, target=1, rank=0)
    clue = machine.step_selected(
        machine.initialize(authority),
        authority,
        after,
        jnp.asarray([15], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    views, _ = _project_safe_actions(
        clue.next_state,
        after,
        jnp.asarray([[topology.hand_size]], dtype=jnp.int32),
        topology,
        variant_limit=2,
    )
    notes = views.card_notes.masks[0, 1, 1, 0]
    rank_ones = sum(1 << identity for identity in range(0, 25, 5))

    assert views.card_notes.masks.shape == (1, 2, 2, 5, 9)
    assert views.card_notes.ready_masks[..., 0].shape == (1, 2, 2, 5)
    assert int(notes[int(CardNoteKind.GROUNDED)]) == rank_ones
    assert int(notes[int(CardNoteKind.GOOD_TOUCH)]) == rank_ones
    assert int(notes[int(CardNoteKind.PLAY)]) == rank_ones
    assert int(notes[int(CardNoteKind.TRASH)]) == 0
    assert int(views.card_notes.ready_masks[0, 1, 1, 0, 0]) == rank_ones


@pytest.mark.jax
def test_trash_is_relative_to_each_modeled_owner() -> None:
    """One observer retains distinct known-duplicate facts for each owner."""

    authority = _authority_boundary(
        3,
        {
            0: (1, 6, 11, 16, 21),
            1: (0, 2, 7, 12, 17),
            2: (0, 0, 3, 8, 13),
        },
        fireworks=(0, 0, 0, 0, 0),
    )
    rank_ones = jnp.asarray(
        [identity % 5 == 0 for identity in range(25)], dtype=jnp.float32
    )
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 2, :2].set(rank_ones),
        ranks_revealed=authority.ranks_revealed.at[0, 2, :2, 0].set(1),
    )
    topology = Topology.standard(3)
    machine = HSM(topology)
    state = machine.initialize(authority)
    state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, 0].set(
            state.hand_card_ids[0, 2, 0]
        ),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 0].set(
            sum(1 << identity for identity in range(0, 25, 5))
        ),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(7),
    )
    views, _ = _project_safe_actions(
        state,
        authority,
        jnp.asarray([[0]], dtype=jnp.int32),
        topology,
        all_outer=True,
        variant_limit=3,
    )
    red_one = 1 << 0
    bob = views.card_notes.masks[0, 0, 1, 0]
    cathy = views.card_notes.masks[0, 0, 2, 2]

    assert int(bob[int(CardNoteKind.GROUNDED)]) & red_one
    assert int(cathy[int(CardNoteKind.GROUNDED)]) & red_one
    assert int(bob[int(CardNoteKind.TRASH)]) & red_one
    assert not int(cathy[int(CardNoteKind.TRASH)]) & red_one


@pytest.mark.jax
def test_outside_observer_stores_recipient_self_good_touch_support() -> None:
    """Cathy stores what Bob can infer, not Bob's visible physical identity."""

    authority = _authority_boundary(
        3,
        {
            0: (1, 6, 11, 16, 21),
            1: (20, 2, 7, 12, 17),
            2: (0, 5, 10, 15, 20),
        },
        fireworks=(0, 0, 0, 0, 0),
    )
    topology = Topology.standard(3)
    machine = HSM(topology)
    after = _after_clue(authority, next_player=2, target=1, rank=0)
    update = machine.step_selected(
        machine.initialize(authority),
        authority,
        after,
        jnp.asarray([20], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    views, _ = _project_safe_actions(
        update.next_state,
        after,
        jnp.asarray([[0]], dtype=jnp.int32),
        topology,
        all_outer=True,
        variant_limit=3,
    )
    rank_ones = sum(1 << identity for identity in range(0, 25, 5))
    notes = views.card_notes.masks[0, 2, 1, 0]
    focus = int(update.next_state.hand_card_ids[0, 1, 0])
    fact = (update.next_state.good_touch_card_id[0] == focus) & (
        update.next_state.good_touch_variant_bits[0] & jnp.uint32(1 << 2) != 0
    )

    assert update.follows.tolist() == [True]
    assert int(notes[int(CardNoteKind.GROUNDED)]) == rank_ones
    assert int(notes[int(CardNoteKind.GOOD_TOUCH)]) == rank_ones
    assert int(notes[int(CardNoteKind.PLAY)]) == rank_ones
    assert (
        int(jnp.bitwise_or.reduce(update.next_state.good_touch_identity_mask[0, fact]))
        == rank_ones
    )


@pytest.mark.jax
def test_outside_observer_stores_recipient_self_two_save_support() -> None:
    """A visible 2 Save stores the recipient's full accepted identity class."""

    authority = _authority_boundary(
        2,
        {0: (0, 5, 10, 15, 20), 1: (6, 2, 8, 14, 24)},
        fireworks=(0, 0, 0, 0, 0),
    )
    topology = Topology.standard(2)
    machine = HSM(topology)
    after = _after_clue(authority, target=1, rank=1)
    update = machine.step_selected(
        machine.initialize(authority),
        authority,
        after,
        jnp.asarray([16], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    views, _ = _project_safe_actions(
        update.next_state,
        after,
        jnp.asarray([[0]], dtype=jnp.int32),
        topology,
        all_outer=True,
        variant_limit=2,
    )
    rank_twos = sum(1 << identity for identity in range(1, 25, 5))

    assert update.follows.tolist() == [True]
    assert (
        int(views.card_notes.masks[0, 0, 1, 0, int(CardNoteKind.TWO_SAVE)]) == rank_twos
    )


@pytest.mark.jax
def test_selected_clue_splits_distinct_outer_play_and_save_meanings() -> None:
    """Bob retains separate guards when his focus may mean Play or 2 Save."""

    authority = _boundary((1, 24, 23, 22, 20), fireworks=(1, 0, 0, 0, 0))
    topology = Topology.standard(2)
    machine = HSM(topology)
    after = _after_clue(authority, target=1, rank=1)
    clue = machine.step_selected(
        machine.initialize(authority),
        authority,
        after,
        jnp.asarray([16], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    state = clue.next_state
    bob_variants = jnp.nonzero(state.variant_outer[0] == 1, size=2)[0]
    rank_twos = sum(1 << identity for identity in range(1, 25, 5))

    assert clue.follows.tolist() == [True]
    assert int(jnp.sum(state.variant_outer[0] == 1)) == 2
    assert (
        int(jnp.bitwise_or.reduce(state.variant_guard_masks[0, bob_variants, 0]))
        == rank_twos
    )
    views, _ = _project_safe_actions(
        state,
        after,
        jnp.asarray([[topology.hand_size]], dtype=jnp.int32),
        topology,
    )
    note_masks = views.card_notes.masks[0, bob_variants, 1, 0]
    assert sorted(views.card_notes.ready_masks[0, bob_variants, 1, 0, 0].tolist()) == [
        0,
        1 << 1,
    ]
    assert int(
        jnp.bitwise_or.reduce(note_masks[:, int(CardNoteKind.TWO_SAVE)])
    ) == rank_twos ^ (1 << 1)


@pytest.mark.jax
def test_literal_clue_constraints_precede_semantic_focus_partitioning() -> None:
    """Literal side-card restrictions reject a jointly impossible focus child."""

    authority = _boundary((1, 11, 16, 22, 23), fireworks=(1, 0, 0, 0, 0))
    topology = Topology.standard(2)
    machine = HSM(topology)
    state = machine.initialize(authority)
    red_two = jnp.uint32(1 << 1)
    yellow_two = jnp.uint32(1 << 6)
    guards = state.variant_guard_masks[0, 1]
    guards = guards.at[0].set(red_two | yellow_two)
    guards = guards.at[1].set(red_two | jnp.uint32(1 << 2))
    guards = guards.at[2].set(red_two | jnp.uint32(1 << 3))
    state = state.replace(
        variant_guard_masks=state.variant_guard_masks.at[0, 1].set(guards)
    )

    update = machine.step_selected(
        state,
        authority,
        _after_clue(authority, target=1, rank=1),
        jnp.asarray([16], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    bob = jnp.nonzero(update.next_state.variant_outer[0] == 1, size=2)[0]

    assert int(jnp.sum(update.next_state.variant_outer[0] == 1)) == 1
    assert int(update.next_state.variant_guard_masks[0, bob[0], 0]) == int(yellow_two)
    assert update.next_state.variant_guard_masks[0, bob[0], 1:3].tolist() == [
        int(red_two),
        int(red_two),
    ]


@pytest.mark.jax
def test_accepted_violating_clue_retracts_jointly_impossible_variant() -> None:
    """Literal clue grounding applies even when no convention meaning follows."""

    authority = _boundary((1, 6, 11, 24, 23), fireworks=(2, 2, 2, 2, 2))
    topology = Topology.standard(2)
    machine = HSM(topology)
    state = machine.initialize(authority)
    red_two = jnp.uint32(1 << 1)
    guards = state.variant_guard_masks[0, 1]
    guards = guards.at[0].set(red_two | jnp.uint32(1 << 2))
    guards = guards.at[1].set(red_two | jnp.uint32(1 << 3))
    guards = guards.at[2].set(red_two | jnp.uint32(1 << 4))
    bob_bit = jnp.uint32(1 << 1)
    state = state.replace(
        variant_guard_masks=state.variant_guard_masks.at[0, 1].set(guards),
        good_touch_card_id=state.good_touch_card_id.at[0, 0].set(
            state.hand_card_ids[0, 1, 0]
        ),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 0].set(red_two),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(bob_bit),
        route_variant_bits=state.route_variant_bits.at[0, 0].set(bob_bit),
        route_focus_card_id=state.route_focus_card_id.at[0, 0].set(
            state.hand_card_ids[0, 1, 4]
        ),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(1 << 23),
        route_final_kind=state.route_final_kind.at[0, 0].set(int(RouteKind.PLAY)),
    )

    update = machine.step_selected(
        state,
        authority,
        _after_clue(authority, target=1, rank=1),
        jnp.asarray([16], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )

    assert update.violations.tolist() == [True]
    assert int(update.next_state.variant_outer[0, 1]) == -1
    assert not bool(update.next_state.good_touch_variant_bits[0, 0] & bob_bit)
    assert not bool(update.next_state.route_variant_bits[0, 0] & bob_bit)
    assert not bool(update.next_state.capacity_overflow[0])


@pytest.mark.jax
def test_recipient_model_contradiction_does_not_delete_outside_observer() -> None:
    """An impossible O/S meaning is not an O/O observer contradiction."""

    authority = _boundary((1, 6, 11, 24, 23), fireworks=(2, 2, 2, 2, 2))
    alternatives = ((1, 2), (1, 3), (1, 4))
    knowledge = authority.card_knowledge
    for slot, identities in enumerate(alternatives):
        domain = sum(
            (jax.nn.one_hot(identity, 25) for identity in identities),
            jnp.zeros((25,)),
        )
        knowledge = knowledge.at[0, 1, slot].set(domain)
    authority = authority.replace(card_knowledge=knowledge)
    topology = Topology.standard(2)
    machine = HSM(topology)

    update = machine.step_selected(
        machine.initialize(authority),
        authority,
        _after_clue(authority, target=1, rank=1),
        jnp.asarray([16], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )

    assert int(update.next_state.variant_outer[0, 0]) == 0
    assert int(update.next_state.variant_outer[0, 1]) == -1
    assert not bool(update.next_state.capacity_overflow[0])


@pytest.mark.jax
def test_selected_reveal_retracts_variant_excluded_by_exact_grounding() -> None:
    """Selected advancement checks public reveals before guard compaction."""

    red_two = 1
    red_five = 4
    authority = _authority_boundary(
        2,
        {0: (red_two, red_two, red_two, 8, 9), 1: (10, 11, 12, 13, 14)},
        fireworks=(0, 0, 0, 0, 0),
    )
    topology = Topology.standard(2)
    machine = HSM(topology)
    state = machine.initialize(authority)
    guards = state.variant_guard_masks[0, 0]
    guards = guards.at[0].set((1 << red_two) | (1 << red_five))
    guards = guards.at[1:3].set(jnp.uint32(1 << red_two))
    guards = guards.at[3:].set(jnp.uint32(0))
    hand_ids = state.hand_card_ids.at[0, 0, 3:].set(jnp.int8(-1))
    state = state.replace(
        hand_card_ids=hand_ids,
        variant_guard_masks=state.variant_guard_masks.at[0, 0].set(guards),
    )

    update = machine.step_selected(
        state,
        authority,
        _after_discard(authority),
        jnp.asarray([0], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )

    assert int(update.next_state.variant_outer[0, 0]) == -1
    assert not bool(update.next_state.capacity_overflow[0])


@pytest.mark.jax
def test_grounded_clue_contradiction_retains_literal_observer_frame() -> None:
    """A trusted clue adds no meaning to an incompatible grounded frame."""

    authority = _boundary((0, 24, 23, 22, 21), fireworks=(0, 0, 0, 0, 0))
    topology = Topology.standard(2)
    machine = HSM(topology)
    state = machine.initialize(authority)
    red_nonplayable = sum(1 << identity for identity in (1, 2, 3))
    state = state.replace(
        variant_guard_masks=state.variant_guard_masks.at[0, 1, 0].set(red_nonplayable)
    )

    update = machine.step_selected(
        state,
        authority,
        _after_clue(authority, target=1, color=0),
        jnp.asarray([10], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    recipient_bit = jnp.uint32(1 << 1)

    assert update.follows.tolist() == [True]
    assert int(update.next_state.variant_outer[0, 1]) == 1
    assert int(update.next_state.variant_guard_masks[0, 1, 0]) == red_nonplayable
    assert not bool(jnp.any(update.next_state.route_variant_bits & recipient_bit))
    assert not bool(jnp.any(update.next_state.good_touch_variant_bits & recipient_bit))


@pytest.mark.jax
def test_early_game_chop_discard_is_vetoed_while_a_play_clue_remains() -> None:
    """Early Game requires giving the visible direct-play clue before discard."""

    authority = _boundary((0, 24, 23, 22, 21), fireworks=(0, 0, 0, 0, 0))
    machine = HSM(Topology.standard(2))

    result = machine.evaluate_actions(
        machine.initialize(authority),
        authority,
        jnp.asarray([[0]], dtype=jnp.int32),
        jnp.asarray([[True]]),
    )

    assert result.follows.tolist() == [[False]]
    assert result.violations.tolist() == [[True]]


@pytest.mark.jax
def test_real_chop_discard_ends_early_game_for_each_observer_variant() -> None:
    """Observer-relative Early Game advances on the accepted public discard."""

    authority = _boundary((24, 23, 22, 21, 19), fireworks=(0, 0, 0, 0, 0))
    machine = HSM(Topology.standard(2))

    update = machine.step_selected(
        machine.initialize(authority),
        authority,
        _after_discard(authority),
        jnp.asarray([0], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )

    assert update.next_state.variant_early_game[0, :2].tolist() == [False, False]


@pytest.mark.parametrize(
    ("discard_kind", "follows", "violates"),
    (("known_trash", True, False), ("clued", False, True)),
)
@pytest.mark.jax
def test_non_chop_discards_preserve_early_game(
    discard_kind: str, follows: bool, violates: bool
) -> None:
    """Known-Trash and clued-card discards do not end Early Game."""

    fireworks = (1, 0, 0, 0, 0) if discard_kind == "known_trash" else (0,) * 5
    authority = _boundary((24, 23, 22, 21, 19), fireworks=fireworks)
    if discard_kind == "known_trash":
        red_one = jax.nn.one_hot(0, 25, dtype=jnp.float32)
        authority = authority.replace(
            card_knowledge=authority.card_knowledge.at[0, 0, 0].set(red_one)
        )
    else:
        authority = authority.replace(
            ranks_revealed=authority.ranks_revealed.at[0, 0, 0, 0].set(1)
        )
    machine = HSM(Topology.standard(2))
    state = machine.initialize(authority)
    if discard_kind == "known_trash":
        state = state.replace(
            route_variant_bits=state.route_variant_bits.at[0, 0].set(1),
            route_focus_card_id=state.route_focus_card_id.at[0, 0].set(1),
            route_identity_mask=state.route_identity_mask.at[0, 0].set(1 << 5),
            route_final_kind=state.route_final_kind.at[0, 0].set(int(RouteKind.PROMPT)),
        )

    update = machine.step_selected(
        state,
        authority,
        _after_discard(authority),
        jnp.asarray([0], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )

    assert update.follows.tolist() == [follows]
    assert update.violations.tolist() == [violates]
    active = update.next_state.variant_outer[0] >= 0
    assert bool(jnp.all(update.next_state.variant_early_game[0, active]))


@pytest.mark.jax
def test_prompt_can_be_proven_across_multiple_hidden_candidates() -> None:
    """Copy capacity can prove a Prompt without identifying its exact slot."""

    authority = _boundary((2, 6, 11, 22, 21), fireworks=(1, 0, 0, 0, 0))
    required_two = _card(1) + _card(6) + _card(11)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, :3].set(
            jnp.broadcast_to(required_two.reshape(25), (3, 25))
        )
    )
    machine = HSM(Topology.standard(2))
    state = machine.initialize(authority)
    authority = authority.replace(
        ranks_revealed=authority.ranks_revealed.at[0, 0, :3, 1].set(1)
    )
    state = machine.initialize(authority)

    result = machine.evaluate_actions(
        state,
        authority,
        jnp.asarray([[10]], dtype=jnp.int32),
        jnp.asarray([[True]]),
    )

    assert result.follows.tolist() == [[True]]
    assert result.violations.tolist() == [[False]]


@pytest.mark.jax
def test_waiting_play_meaning_is_not_a_current_response() -> None:
    """PLAY_WAITING remains invalid until its public prerequisites complete."""

    authority = _boundary((0, 23, 22, 21, 19), fireworks=(0, 0, 0, 0, 0))
    topology = Topology.standard(2)
    machine = HSM(topology)
    state = machine.initialize(authority)
    state = state.replace(
        route_variant_bits=state.route_variant_bits.at[0, 0].set(1),
        route_focus_card_id=state.route_focus_card_id.at[0, 0].set(0),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(1 << 1),
        route_final_kind=state.route_final_kind.at[0, 0].set(int(RouteKind.PLAY)),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, 0, 0, 0].set(5),
        route_candidate_counts=state.route_candidate_counts.at[0, 0, 0].set(1),
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks.at[
            0, 0, 0
        ].set(1),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 0, 0].set(
            int(RouteKind.PLAY)
        ),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, 0, 0].set(1),
        route_prerequisite_count=state.route_prerequisite_count.at[0, 0].set(1),
    )
    views, _ = _project_safe_actions(
        state,
        authority,
        jnp.asarray([[topology.hand_size]], dtype=jnp.int32),
        topology,
    )

    result = machine.evaluate_actions(
        state,
        authority,
        jnp.asarray([[topology.hand_size]], dtype=jnp.int32),
        jnp.asarray([[True]]),
    )

    assert int(views.card_notes.masks[0, 0, 0, 0, int(CardNoteKind.PLAY)]) == 1 << 1
    assert int(views.card_notes.ready_masks[0, 0, 0, 0, 0]) == 0
    assert result.follows.tolist() == [[False]]
    assert result.violations.tolist() == [[True]]


@pytest.mark.jax
def test_owner_known_dead_card_is_trash_and_may_be_discarded() -> None:
    """Literal owner knowledge recognizes a previously played identity as Trash."""

    authority = _boundary((24, 23, 22, 21, 19), fireworks=(1, 0, 0, 0, 0))
    known_red_one = jnp.zeros((25,), dtype=jnp.float32).at[0].set(1)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, 0].set(known_red_one)
    )
    machine = HSM(Topology.standard(2))

    result = machine.evaluate_actions(
        machine.initialize(authority),
        authority,
        jnp.asarray([[0]], dtype=jnp.int32),
        jnp.asarray([[True]]),
    )

    assert result.follows.tolist() == [[True]]
    assert result.violations.tolist() == [[False]]


@pytest.mark.jax
def test_unclued_card_projects_current_known_useless_identities() -> None:
    """Trash appears without requiring a prior clue or stored convention fact."""

    authority = _boundary((24, 23, 22, 21, 19), fireworks=(1, 0, 0, 0, 0))
    topology = Topology.standard(2)
    machine = HSM(topology)
    views, _ = _project_safe_actions(
        machine.initialize(authority),
        authority,
        jnp.asarray([[0]], dtype=jnp.int32),
        topology,
        variant_limit=2,
    )
    notes = views.card_notes.masks[0, 0, 0, 0]

    assert int(notes[int(CardNoteKind.GROUNDED)]) & 1
    assert int(notes[int(CardNoteKind.TRASH)]) & 1


@pytest.mark.jax
def test_play_meaning_moves_stable_card_and_reclaims_compact_storage() -> None:
    """A licensed play resolves its Routes and removed-card Good Touch facts."""

    authority = _boundary((0, 24, 23, 22, 21), fireworks=(0, 0, 0, 0, 0))
    topology = Topology.standard(2)
    machine = HSM(topology)
    after_clue = _after_clue(authority, target=1, rank=0)
    clue = machine.step_selected(
        machine.initialize(authority),
        authority,
        after_clue,
        jnp.asarray([15], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    views, _ = _project_safe_actions(
        clue.next_state,
        after_clue,
        jnp.asarray([[topology.hand_size]], dtype=jnp.int32),
        topology,
        all_outer=True,
    )
    observer_notes = views.card_notes.ready_masks[0, :2, 1, 0, 0]

    play = machine.step_selected(
        clue.next_state,
        after_clue,
        _after_play(after_clue, color=0, rank=0),
        jnp.asarray([topology.hand_size], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )

    assert observer_notes.tolist() == [1_082_401, 1_082_401]
    assert int(jnp.sum(clue.next_state.route_variant_bits != 0)) == 2
    assert play.follows.tolist() == [True]
    assert play.next_state.hand_card_ids[0, 1].tolist() == [6, 7, 8, 9, -1]
    assert not bool(jnp.any(play.next_state.route_variant_bits))
    removed_fact = play.next_state.good_touch_card_id == topology.hand_size
    assert not bool(jnp.any(play.next_state.good_touch_variant_bits[removed_fact]))

# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check discard targets, priorities, and public Early Game updates.

Build controlled hands and replay real histories through the shared classifier.
Compare Known Trash, Chop, public phase, and alternative availability across
profiler results and selected-state updates.
"""

import functools

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import semantic_model
from rl.hsm_profiler import compilation
from tests.src.rl.conventions.h_group import (
    semantic_test_fixtures as semantic_cases,
)


@functools.lru_cache
def _discard_catalogue(num_players):
    """Prepare a cached profiler evaluator for the player count.

    Bind the standard game layout to the shared profiler evaluator and wrap it
    in JIT. Cache that callable by player count so discard tests reuse the same
    compilation path.

    Args:
        num_players: Player count selecting the cached standard HSM layout.

    Returns:
        A cached JIT-wrapped evaluator taking HSM state, engine state, action
        IDs, and legality and returning ProfiledClassification.
    """
    # Keep arbitrary action queries on the general profiled evaluator.
    return jax.jit(
        functools.partial(
            semantic_model.evaluate_actions_profiled,
            topology=game_topology.Topology.standard(num_players),
        )
    )


def _trash_boundary():
    """Build an unclued R1 that is known to be already played.

    Create a two-player hand with R1 on the fireworks and exact R1 knowledge in
    the actor's first slot. Remove all clue tokens so the tests can isolate
    discards from clue alternatives.

    Returns:
        A size-one batched engine state with exact R1 knowledge and no clue
        tokens.
    """
    # Make R1 publicly completed while retaining exact owner knowledge.
    authority = semantic_cases.authority_boundary(
        2,
        {0: (0, 6, 12, 18, 24), 1: (1, 7, 13, 19, 20)},
        fireworks=(1, 0, 0, 0, 0),
    )
    return authority.replace(
        info_tokens=jnp.zeros_like(authority.info_tokens),
        card_knowledge=authority.card_knowledge.at[0, 0, 0].set(
            jax.nn.one_hot(0, 25)
        ),
    )


def _inspect_discards(authority, state=None):
    """Evaluate every hand slot as a discard in the supplied game.

    Choose the standard layout from the hands and initialize HSM memory if none
    is supplied. Query the cached profiler evaluator with all discard IDs
    enabled and return its classification and evidence.

    Args:
        authority: Batched engine state for the controlled hand and current
            actor.
        state: Matching HSM memory, or None to initialize it from authority.

    Returns:
        ProfiledClassification for every discard slot, with result and evidence
        action dimensions [1, hand_size].
    """
    # Use the supplied memory or start a fresh convention boundary.
    topology = game_topology.Topology.standard(authority.player_hands.shape[1])
    if state is None:
        state = h_group.HSM(topology).initialize(authority)
    actions = jnp.arange(topology.hand_size)[None]
    return _discard_catalogue(topology.num_players)(
        state, authority, actions, jnp.ones_like(actions, dtype=jnp.bool_)
    )


@pytest.mark.jax
def test_known_trash_on_unclued_slot_zero_remains_chop():
    """Check that known Trash can still occupy Chop.

    Inspect the hand whose first card is an unclued, already-played R1. Check
    that the same slot is Known Trash and Chop and is the only following
    discard.
    """
    # Inspect the literal Trash card without changing its Chop position.
    result = _inspect_discards(_trash_boundary())

    assert result.evidence.known_trash.tolist() == [
        [True, False, False, False, False]
    ]
    assert result.evidence.chop.tolist() == [
        [True, False, False, False, False]
    ]
    assert result.result.follows.tolist() == [
        [True, False, False, False, False]
    ]


@pytest.mark.jax
@pytest.mark.parametrize("action_id", [0, 1, 5, 18])
@pytest.mark.parametrize("early_game", [True, False])
@pytest.mark.parametrize("clue_available", [True, False])
def test_profiled_availability_is_independent_of_phase_and_query(
    action_id, early_game, clue_available
):
    """Report the available R2 clue even when the query excludes it.

    R1 is known Trash; playing it or discarding another slot cannot Follow.
    The queried rank-four clue cannot Follow either. A token makes the useful
    R2 clue available, while Known Trash remains a following discard.

    Args:
        action_id: Known Trash, another discard, a play, or an unhelpful clue.
        early_game: Public phase, independent of alternative availability.
        clue_available: Whether a token makes useful clues legal.
    """
    # Vary availability while keeping the query and phase independent.
    authority = _trash_boundary()
    authority = authority.replace(
        info_tokens=authority.info_tokens.at[0, 0].set(clue_available)
    )
    topology = game_topology.Topology.standard(2)
    state = h_group.HSM(topology).initialize(authority)
    state = state.replace(early_game_active=jnp.asarray([early_game]))
    result = _discard_catalogue(2)(
        state,
        authority,
        jnp.asarray([[action_id]]),
        jnp.asarray([[action_id < 10 or clue_available]]),
    )

    assert result.evidence.early_game_active.tolist() == [early_game]
    assert result.evidence.actions_available.tolist() == [clue_available]
    assert result.result.follows.tolist() == [[action_id == 0]]
    assert not bool(jnp.any(result.result.capacity_overflow))
    if action_id == 0:
        assert result.evidence.known_trash.tolist() == [[True]]


@pytest.mark.jax
@pytest.mark.parametrize("clue_available", [True, False])
def test_full_width_duplicate_query_still_inspects_missing_alternatives(clue_available):
    """Find useful clues even when a full-width query repeats only one discard.

    Args:
        clue_available: Whether authority provides a token for the useful R2 clue.
    """
    # Equal width supplies no completeness guarantee when every ID is repeated.
    authority = _trash_boundary()
    authority = authority.replace(
        info_tokens=authority.info_tokens.at[0, 0].set(clue_available)
    )
    topology = game_topology.Topology.standard(2)
    state = h_group.HSM(topology).initialize(authority)
    actions = jnp.zeros((1, topology.action_count), dtype=jnp.int32)
    result = _discard_catalogue(2)(
        state, authority, actions, jnp.ones_like(actions, dtype=jnp.bool_)
    )

    # The query contains only known Trash; availability must inspect elsewhere.
    assert result.evidence.actions_available.tolist() == [clue_available]
    assert result.result.follows.tolist() == [[True] * topology.action_count]
    assert not bool(jnp.any(result.result.violations))
    assert not bool(jnp.any(result.result.capacity_overflow))


@pytest.mark.jax
def test_possible_trash_in_different_slots_does_not_block_chop():
    """Check that uncertain Trash locations do not replace Chop.

    Give two actor interpretations different slots known to be R1 and end Early
    Game. Check that no single card is certainly Trash across both views and
    that the original Chop discard still follows.
    """
    # Keep both interpretations without inventing a definite Trash slot.
    authority = _trash_boundary()
    authority = authority.replace(
        card_knowledge=jnp.ones_like(authority.card_knowledge)
    )
    state = h_group.HSM(game_topology.Topology.standard(2)).initialize(
        authority
    )
    guards = state.variant_guard_masks
    guards = guards.at[0, 0, 1].set(1)
    guards = guards.at[0, 2].set(state.variant_guard_masks[0, 0])
    guards = guards.at[0, 2, 2].set(1)
    state = state.replace(
        variant_outer=state.variant_outer.at[0, 2].set(0),
        variant_guard_masks=guards,
        early_game_active=jnp.zeros_like(state.early_game_active),
    )

    result = _inspect_discards(authority, state)

    assert result.evidence.known_trash.tolist() == [[False] * 5]
    assert result.evidence.chop.tolist() == [
        [True, False, False, False, False]
    ]
    assert result.result.follows.tolist() == [
        [True, False, False, False, False]
    ]


def _known_trash_boundary(known_slots):
    """Prepare a hand with the chosen slots certainly Trash after Early Game.

    Args:
        known_slots: Slots among zero through three given exact played identities.

    Returns:
        Authority and HSM states with no clue tokens and Early Game ended.
    """
    # Compare Chop and Trash facts across the actor's configured views.
    authority = semantic_cases.authority_boundary(
        2,
        {0: (0, 5, 10, 15, 20), 1: (1, 6, 11, 16, 21)},
        fireworks=(1, 1, 1, 1, 0),
    )
    knowledge = authority.card_knowledge
    for slot in known_slots:
        knowledge = knowledge.at[0, 0, slot].set(jax.nn.one_hot(slot * 5, 25))
    authority = authority.replace(
        card_knowledge=knowledge,
        info_tokens=jnp.zeros_like(authority.info_tokens),
    )
    state = h_group.HSM(game_topology.Topology.standard(2)).initialize(
        authority
    )
    state = state.replace(early_game_active=jnp.asarray([False]))
    return authority, state


@pytest.mark.jax
@pytest.mark.parametrize(
    "known_slots, expected_discard_slot",
    [
        ((), 0),
        ((0,), 0),
        ((1,), 1),
        ((0, 1), 0),
        ((0, 1, 2, 3), 0),
        ((2, 3), 2),
        ((1, 2, 3), 1),
    ],
)
def test_discard_targets_and_trash_priority_share_definite_knowledge(
    known_slots, expected_discard_slot
):
    """Allow only the lowest known Trash slot, falling back to Chop.

    Args:
        known_slots: Actor slots given exact knowledge of already-played cards.
        expected_discard_slot: The sole following discard from the worked case.
    """
    # Keep factual Trash separate from the one discard that respects its order.
    authority, state = _known_trash_boundary(known_slots)

    result = _inspect_discards(authority, state)
    expected_follows = [slot == expected_discard_slot for slot in range(5)]

    assert result.evidence.chop.tolist() == [
        [True, False, False, False, False]
    ]
    assert result.evidence.known_trash.tolist() == [
        [slot in known_slots for slot in range(5)]
    ]
    assert result.evidence.trash_before_chop.tolist() == [expected_follows]
    assert result.result.follows.tolist() == [expected_follows]
    assert result.result.violations.tolist() == [
        [not follows for follows in expected_follows]
    ]
    assert not bool(jnp.any(result.result.capacity_overflow))


@pytest.mark.jax
@pytest.mark.parametrize(
    "clued_slots, expected_chop",
    [
        ((0, 1, 2, 4), [False, False, False, True, False]),
        ((0, 1, 3, 4), [False, False, True, False, False]),
        ((0, 2), [False, True, False, False, False]),
        ((2,), [True, False, False, False, False]),
        ((0, 1, 2, 3, 4), [False, False, False, False, False]),
    ],
    ids=[
        "sole-slot-3",
        "sole-slot-2",
        "lowest-slot",
        "negative-clues",
        "no-chop",
    ],
)
def test_only_positive_literal_clues_determine_chop(
    clued_slots, expected_chop
):
    """Check Chop after different positive literal clues.

    Give rank clues that positively mark the selected hand slots, then inspect
    discards. Compare the Chop mask with the expected first occupied slot left
    without a positive clue.

    Args:
        clued_slots: Actor hand slots given positive literal clues before
            checking Chop.
        expected_chop: Expected Boolean Chop mask across all five hand slots.
    """
    # Separate remembered convention roles from positive clue marks.
    authority = _trash_boundary()
    for slot in clued_slots:
        authority = semantic_cases.after_clue(
            authority, target=0, next_player=0, rank=slot
        )

    result = _inspect_discards(authority)

    assert result.evidence.chop.tolist() == [expected_chop]


@pytest.mark.jax
def test_absent_unclued_slot_does_not_create_chop():
    """Check that an empty hand slot cannot become Chop.

    Clue the first four cards and remove the final card from both physical hands
    and stored IDs. Check that no Chop remains and that discarding the absent
    slot does not follow.
    """
    # Leave an empty hand position outside the discardable cards.
    authority = _trash_boundary()
    for rank in range(4):
        authority = semantic_cases.after_clue(
            authority, target=0, next_player=0, rank=rank
        )
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 0, 4].set(0)
    )
    state = h_group.HSM(game_topology.Topology.standard(2)).initialize(
        authority
    )
    state = state.replace(
        hand_card_ids=state.hand_card_ids.at[0, 0, 4].set(-1)
    )

    result = _inspect_discards(authority, state)

    assert result.evidence.chop.tolist() == [[False] * 5]
    assert not bool(result.result.follows[0, 4])


@pytest.mark.jax
def test_stable_card_identifiers_do_not_order_chop():
    """Check that Chop follows hand slots rather than stable card IDs.

    Reverse the actor's stable card IDs while keeping the same occupied, unclued
    slots. Inspect discards and check that slot zero remains Chop.
    """
    # Change stable identifiers while preserving physical hand positions.
    authority = _trash_boundary()
    state = h_group.HSM(game_topology.Topology.standard(2)).initialize(
        authority
    )
    state = state.replace(
        hand_card_ids=state.hand_card_ids.at[0, 0].set(
            jnp.asarray([4, 3, 2, 1, 0], dtype=jnp.int8)
        )
    )

    result = _inspect_discards(authority, state)

    assert result.evidence.chop.tolist() == [
        [True, False, False, False, False]
    ]


@functools.lru_cache
def _selected_step(num_players):
    """Prepare a cached selected-action update for the player count.

    Build an HSM for the standard player count and wrap its selected step in
    JIT. Cache the callable so real-transition tests reuse it for matching game
    shapes.

    Args:
        num_players: Player count selecting the cached standard HSM layout.

    Returns:
        A cached JIT-wrapped callable with the HSM.step_selected interface.
    """
    # Reuse one compiled public updater for each player count.
    return jax.jit(
        h_group.HSM(game_topology.Topology.standard(num_players)).step_selected
    )


def _real_transition(
    authority, action_id, state=None, accepted=True, reset=False
):
    """Execute an engine action and update the matching HSM state.

    Build each actor's action dictionary and step the game batch. Substitute the
    old state for rejected actions or fresh states for resets, initialize
    missing HSM memory, and call the cached selected update.

    Args:
        authority: Batched engine state for the controlled hand and current
            actor.
        action_id: Selected action ID, or one selected ID per game in the batch.
        state: Matching HSM memory, or None to initialize it from authority.
        accepted: Whether the selected action is enabled as an accepted public
            transition.
        reset: Whether to replace the after-state with a fresh reset for the HSM
            update.

    Returns:
        HSMUpdate containing the selected classifications and next HSM state for
        each game.
    """
    # Let the engine determine the selected action's real consequences.
    num_players = authority.player_hands.shape[1]
    topology = game_topology.Topology.standard(num_players)
    environment = jaxmarl.make(
        "hanabi", num_agents=num_players, shuffle_player_order=False
    )
    batch_size = authority.player_hands.shape[0]
    keys = jax.random.split(jax.random.PRNGKey(7), batch_size)
    selected = jnp.broadcast_to(jnp.asarray(action_id), (batch_size,))
    actors = jnp.argmax(authority.cur_player_idx, axis=1)
    actions = {
        f"agent_{player}": jnp.where(
            actors == player, selected, topology.noop_action_id
        )
        for player in range(num_players)
    }
    _, after, _, _, _ = jax.vmap(environment.step_env)(
        keys, authority, actions
    )
    if not accepted:
        after = authority
    if reset:
        _, after = jax.vmap(environment.reset)(keys)
    if state is None:
        state = h_group.HSM(topology).initialize(authority)
    return _selected_step(num_players)(
        state,
        authority,
        after,
        selected,
        jnp.full((batch_size,), accepted),
        jnp.full((batch_size,), reset),
    )


@pytest.mark.jax
def test_unclued_known_trash_discard_ends_public_early_game():
    """Check that discarding unclued Known Trash ends Early Game.

    Execute the controlled R1 discard and pass its public transition through the
    HSM. Check that the discard follows and the next state's Early Game flag is
    false.
    """
    # Perform the actual discard before checking the public phase.
    update = _real_transition(_trash_boundary(), 0)

    assert update.follows.tolist() == [True]
    assert update.next_state.early_game_active.tolist() == [False]


@pytest.mark.jax
@pytest.mark.parametrize(
    "action_id, clued, accepted, overflow, expected_active",
    [
        (1, False, True, False, False),
        (0, True, True, False, True),
        (1, True, True, False, True),
        (0, False, False, False, True),
        (5, False, True, False, True),
        (10, False, True, False, True),
        (0, False, True, True, False),
    ],
    ids=[
        "off-chop",
        "clued-trash",
        "clued-useful",
        "rejected",
        "misplay",
        "clue",
        "overflow",
    ],
)
def test_public_early_game_uses_only_accepted_unclued_discards(
    action_id, clued, accepted, overflow, expected_active
):
    """Check which real actions end the public Early Game phase.

    Vary the selected action, prior literal clue, acceptance, and stored
    overflow. Run the transition and compare the next Early Game flag with the
    expected public-event result.

    Args:
        action_id: Selected action ID, or one selected ID per game in the batch.
        clued: Whether to give the selected discard card a positive literal rank
            clue first.
        accepted: Whether the selected action is enabled as an accepted public
            transition.
        overflow: Whether HSM memory already records storage overflow.
        expected_active: Expected public Early Game flag after the selected
            action.
    """
    # Vary the accepted event while keeping its phase effect observable.
    authority = _trash_boundary()
    authority = authority.replace(
        info_tokens=authority.info_tokens.at[0, 0].set(1)
    )
    if clued:
        authority = semantic_cases.after_clue(
            authority, target=0, next_player=0, rank=action_id
        )
    state = h_group.HSM(game_topology.Topology.standard(2)).initialize(
        authority
    )
    state = state.replace(capacity_overflow=jnp.asarray([overflow]))

    update = _real_transition(authority, action_id, state, accepted=accepted)

    assert update.next_state.early_game_active.tolist() == [expected_active]


@pytest.mark.jax
def test_reset_restores_public_early_game():
    """Check that reset restores an ended Early Game phase.

    Start with the public phase already false, then run a selected transition
    with reset enabled. Check that initialization from the fresh game makes
    Early Game active again.
    """
    # Run the accepted reset through the public state-update path.
    authority = _trash_boundary()
    state = h_group.HSM(game_topology.Topology.standard(2)).initialize(
        authority
    )
    state = state.replace(early_game_active=jnp.asarray([False]))

    update = _real_transition(authority, 0, state, reset=True)

    assert update.next_state.early_game_active.tolist() == [True]


@pytest.mark.jax
def test_public_early_game_advances_independently_in_a_batch():
    """Check separate Early Game updates for clued and unclued cards.

    Stack otherwise matching games with and without a positive R1 clue. Discard
    the same known Trash card in both and check that only the unclued game's
    Early Game phase ends.
    """
    # Update the contrasting game boundaries together in one batch.
    unclued = _trash_boundary()
    clued = semantic_cases.after_clue(unclued, target=0, next_player=0, rank=0)
    authority = jax.tree.map(
        lambda left, right: jnp.concatenate((left, right)), unclued, clued
    )

    update = _real_transition(authority, 0)

    assert update.follows.tolist() == [True, True]
    assert update.next_state.early_game_active.tolist() == [False, True]


def _response_boundary(response=hsm_types.RouteKind.FINESSE):
    """Build a ready B1 response connecting another player's B2.

    Create a two-player game without clue tokens and add a one-step B1 Route
    ending at B2. Mark B1 literally clued for a Prompt, leave it unclued for a
    Finesse, and start after Early Game.

    Args:
        response: Prompt or Finesse role used for the required B1 play.

    Returns:
        A tuple (authority, state) containing the size-one batched engine state
        and stored one-step response Route.
    """
    # Start with a blue connector whose required play is established.
    authority = semantic_cases.authority_boundary(
        2,
        {0: (0, 5, 10, 15, 20), 1: (1, 6, 11, 16, 21)},
        fireworks=(0, 0, 0, 0, 0),
    )
    authority = authority.replace(
        info_tokens=jnp.zeros_like(authority.info_tokens)
    )
    if response == hsm_types.RouteKind.PROMPT:
        authority = semantic_cases.after_clue(
            authority, target=0, next_player=0, color=4
        )
    state = h_group.HSM(game_topology.Topology.standard(2)).initialize(
        authority
    )
    prerequisite_masks = state.route_prerequisite_identity_masks
    state = candidate_storage.update(state,
        early_game_active=jnp.zeros_like(state.early_game_active),
        route_variant_bits=state.route_variant_bits.at[0, 0].set(1),
        route_focus_card_id=state.route_focus_card_id.at[0, 0].set(9),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(1 << 21),
        route_final_kind=state.route_final_kind.at[0, 0].set(
            int(hsm_types.RouteKind.PLAY)
        ),
        route_candidate_card_ids=state.route_candidate_card_ids.at[
            0, 0, 0, 0
        ].set(4),
        route_candidate_counts=state.route_candidate_counts.at[0, 0, 0].set(1),
        route_prerequisite_identity_masks=prerequisite_masks.at[0, 0, 0].set(
            1 << 20
        ),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[
            0, 0, 0
        ].set(int(response)),
        route_prerequisite_owners=state.route_prerequisite_owners.at[
            0, 0, 0
        ].set(0),
        route_prerequisite_count=state.route_prerequisite_count.at[0, 0].set(
            1
        ),
    )
    return authority, state


@pytest.mark.jax
def test_required_finesse_blocks_postopening_discard():
    """Check that a required Finesse prevents a Chop discard.

    Inspect the controlled B1 Finesse hand after Early Game. Check that the
    first slot remains Chop while every discard violates the required
    response and the profiler reports that another action is available.
    """
    # Keep Chop evidence visible while requiring the blue response.
    authority, state = _response_boundary()

    result = _inspect_discards(authority, state)

    assert result.evidence.chop.tolist() == [
        [True, False, False, False, False]
    ]
    assert result.result.follows.tolist() == [
        [False, False, False, False, False]
    ]
    assert result.evidence.early_game_active.tolist() == [False]
    assert result.evidence.actions_available.tolist() == [True]


@pytest.mark.jax
def test_unclued_finesse_remains_required_when_it_is_chop():
    """Check that an unclued Finesse remains protected when it is Chop.

    Give positive color clues to every card before the Finesse position. Inspect
    discards and check that the remaining unclued B1 is Chop but must still
    be played as the required response.
    """
    # Clue earlier slots so B1 becomes Chop without losing its duty.
    authority, state = _response_boundary()
    for color in range(4):
        authority = semantic_cases.after_clue(
            authority, target=0, next_player=0, color=color
        )

    result = _inspect_discards(authority, state)

    assert result.evidence.chop.tolist() == [
        [False, False, False, False, True]
    ]
    assert result.result.follows.tolist() == [
        [False, False, False, False, False]
    ]
    assert result.evidence.early_game_active.tolist() == [False]
    assert result.evidence.actions_available.tolist() == [True]


@pytest.mark.jax
@pytest.mark.parametrize(
    "kind", [hsm_types.RouteKind.PROMPT, hsm_types.RouteKind.FINESSE]
)
@pytest.mark.parametrize("early_game", [True, False])
@pytest.mark.parametrize("with_good_touch", [True, False])
def test_response_discard_priority_respects_phase_and_finesse(
    kind, early_game, with_good_touch
):
    """Count following response plays independently of overlapping meanings.

    Args:
        kind: Prompt or Finesse response prescribed on the playable B1.
        early_game: Whether the public opening phase remains active.
        with_good_touch: Whether the response also carries Good Touch support.
    """
    authority, state = _response_boundary(kind)
    state = state.replace(early_game_active=jnp.asarray([early_game]))
    if with_good_touch:
        state = state.replace(
            good_touch_card_id=state.good_touch_card_id.at[0, 0].set(4),
            good_touch_identity_mask=state.good_touch_identity_mask.at[
                0, 0
            ].set(1 << 20),
            good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(
                1
            ),
        )

    result = _inspect_discards(authority, state)

    # Only a Prompt leaves the established postopening discard policy intact.
    chop_allowed = not early_game and kind == hsm_types.RouteKind.PROMPT
    assert result.result.follows.tolist() == [
        [chop_allowed, False, False, False, False]
    ]
    assert result.result.violations.tolist() == [
        [not chop_allowed, True, True, True, True]
    ]


@pytest.mark.jax
@pytest.mark.parametrize("clue_available", [True, False])
def test_valuable_save_principle_play_clue_blocks_early_chop(
    clue_available,
):
    """Require a valuable protective Play clue before an Early Game discard.

    Toggle the token needed for a Save clue that also carries a valuable Play
    meaning. Check those clue facts and require the clue before discarding
    Chop when a token makes it available.

    Args:
        clue_available: Whether a clue token makes the playable Save clue
            available.
    """
    # Compare the protective clue with and without an available token.
    authority = semantic_cases.authority_boundary(
        2,
        {0: (3, 8, 13, 18, 23), 1: (0, 9, 14, 19, 24)},
        fireworks=(0, 0, 0, 0, 0),
    )
    authority = authority.replace(
        info_tokens=jnp.zeros_like(authority.info_tokens)
        .at[0, 0]
        .set(clue_available)
    )
    state = h_group.HSM(game_topology.Topology.standard(2)).initialize(
        authority
    )

    result = _discard_catalogue(2)(
        state,
        authority,
        jnp.asarray([[0, 10]]),
        jnp.asarray([[True, clue_available]]),
    )

    if clue_available:
        assert bool(result.result.follows[0, 1])
        assert bool(result.evidence.save_principle[0, 1])
        assert bool(result.evidence.play_meaning[0, 1])
        assert bool(result.evidence.minimum_value[0, 1])
    assert bool(result.result.follows[0, 0]) is (not clue_available)
    assert bool(result.result.violations[0, 0]) is clue_available
    assert result.evidence.early_game_active.tolist() == [True]
    assert result.evidence.actions_available.tolist() == [clue_available]


@pytest.mark.jax
def test_selected_chop_checks_alternatives_independently_in_a_batch():
    """Find one game's useful clue while exhausting the other game's alternatives."""
    # Both chops are useful and unclued; only the first game can clue the ready R1.
    original = semantic_cases.authority_boundary(
        2, {0: (3, 8, 13, 18, 23), 1: (0, 9, 14, 19, 24)},
        fireworks=(0, 0, 0, 0, 0),
    )
    authority = jax.tree.map(lambda value: jnp.concatenate((value, value)), original)
    authority = authority.replace(
        info_tokens=jnp.zeros_like(authority.info_tokens).at[0, 0].set(1)
    )
    machine = h_group.HSM(game_topology.Topology.standard(2))
    state = machine.initialize(authority)
    actions = jnp.zeros((2, 1), dtype=jnp.int32)
    legal = jnp.ones_like(actions, dtype=jnp.bool_)
    profiled = _discard_catalogue(2)(state, authority, actions, legal)
    candidate = jax.jit(machine.evaluate_actions)(state, authority, actions, legal)

    # The public candidate path provides the classification oracle before either move.
    assert profiled.evidence.known_trash.tolist() == [[False], [False]]
    assert profiled.evidence.chop.tolist() == [[True], [True]]
    assert profiled.evidence.actions_available.tolist() == [True, False]
    assert candidate.follows.tolist() == [[False], [True]]
    assert candidate.violations.tolist() == [[True], [False]]
    for observed, expected in zip(
        jax.tree.leaves(candidate), jax.tree.leaves(profiled.result)
    ):
        assert jnp.array_equal(observed, expected)

    # Accepted real discards advance both games even when one violates Early Game.
    after, selected = semantic_cases.selected_turn(state, authority, 0, num_players=2)
    for field in ("follows", "violations", "capacity_overflow"):
        assert jnp.array_equal(
            getattr(selected, field), getattr(candidate, field)[:, 0]
        )
    assert selected.capacity_overflow.tolist() == [False, False]
    assert selected.next_state.early_game_active.tolist() == [False, False]
    assert state.early_game_active.tolist() == [True, True]
    gained = after.info_tokens.sum(axis=-1) - authority.info_tokens.sum(axis=-1)
    assert gained.tolist() == [1, 1]
    removed = state.hand_card_ids[:, 0, 0]
    assert not bool(jnp.any(
        selected.next_state.hand_card_ids == removed[:, None, None]
    ))


@pytest.mark.jax
def test_available_clue_requires_storage_before_blocking_early_chop():
    """Confirm each game's useful clue fits before counting it as available."""
    # The same R1 clue is useful in both games. Repeated valid R4 facts leave
    # no free promise row in the first game and exactly one in the second.
    original = semantic_cases.authority_boundary(
        2, {0: (3, 8, 13, 18, 23), 1: (0, 9, 14, 19, 24)},
        fireworks=(0, 0, 0, 0, 0),
    )
    authority = jax.tree.map(lambda value: jnp.concatenate((value, value)), original)
    authority = authority.replace(
        info_tokens=jnp.zeros_like(authority.info_tokens).at[:, 0].set(1),
    )
    machine = h_group.HSM(game_topology.Topology.standard(2))
    state = machine.initialize(authority)
    occupied = jnp.arange(hsm_types.MAX_GOOD_TOUCH_FACTS)[None] < (
        hsm_types.MAX_GOOD_TOUCH_FACTS - jnp.arange(2)[:, None]
    )
    state = state.replace(
        good_touch_card_id=jnp.where(
            occupied, state.hand_card_ids[:, 0, 0, None], state.good_touch_card_id
        ),
        good_touch_identity_mask=jnp.where(occupied, jnp.uint32(1 << 3), 0),
        good_touch_variant_bits=jnp.where(occupied, jnp.uint32(3), 0),
    )

    # The ordinary unclued R4 remains chop despite its retained useful promise.
    # A preliminary R1 witness must not bypass the first game's failed admission.
    actions = jnp.zeros((2, 1), dtype=jnp.int32)
    legal = jnp.ones_like(actions, dtype=jnp.bool_)
    profiled = _discard_catalogue(2)(state, authority, actions, legal)
    candidate = jax.jit(machine.evaluate_actions)(state, authority, actions, legal)
    assert profiled.evidence.chop.tolist() == [[True], [True]]
    assert profiled.evidence.actions_available.tolist() == [False, True]
    assert candidate.follows.tolist() == [[True], [False]]
    assert candidate.violations.tolist() == [[False], [True]]
    assert candidate.capacity_overflow.tolist() == [[False], [False]]
    for observed, expected in zip(
        jax.tree.leaves(candidate), jax.tree.leaves(profiled.result)
    ):
        assert jnp.array_equal(observed, expected)

    # Real advancement uses the same confirmed availability for each game.
    _, selected = semantic_cases.selected_turn(state, authority, 0, num_players=2)
    for field in ("follows", "violations", "capacity_overflow"):
        assert jnp.array_equal(
            getattr(selected, field), getattr(candidate, field)[:, 0]
        )


@pytest.mark.jax
@pytest.mark.parametrize(
    "action_ids, expected_follows",
    [
        ((1, 2), (True, False)),
        ((2,), (False,)),
        ((3, 2, 1, 1), (False, False, True, True)),
    ],
)
def test_known_trash_priority_agrees_across_public_paths(
    action_ids, expected_follows
):
    """Keep the preferred Trash discard fixed across queries and execution.

    Args:
        action_ids: Ordinary, narrow, or reversed and repeated discard queries.
        expected_follows: Reviewed Follow verdicts in the requested order.
    """
    # The hand's first Trash is slot one, even when the query starts elsewhere.
    authority, state = _known_trash_boundary((1, 2, 3))
    machine = h_group.HSM(game_topology.Topology.standard(2))
    actions = jnp.asarray([action_ids])
    legal = jnp.ones_like(actions, dtype=jnp.bool_)
    candidate = jax.jit(machine.evaluate_actions)(
        state, authority, actions, legal
    )
    profiled = _discard_catalogue(2)(state, authority, actions, legal)

    for result in (candidate, profiled.result):
        assert result.follows.tolist() == [list(expected_follows)]
        assert result.violations.tolist() == [
            [not flag for flag in expected_follows]
        ]
        assert not bool(jnp.any(result.capacity_overflow))
    assert profiled.evidence.known_trash.tolist() == [[True] * len(action_ids)]

    # Execute each real discard from the same boundary and compare its verdict.
    for action_id, follows in zip(action_ids, expected_follows):
        selected = _real_transition(authority, action_id, state)
        assert selected.follows.tolist() == [follows]
        assert selected.violations.tolist() == [not follows]
        assert selected.capacity_overflow.tolist() == [False]


@pytest.mark.jax
def test_illegal_known_trash_discard_is_unclassified():
    """Keep an authority-illegal preferred discard outside classification."""
    # Even the preferred Trash slot needs permission from game authority.
    authority, state = _known_trash_boundary((1, 2, 3))
    result = _discard_catalogue(2)(
        state, authority, jnp.asarray([[1]]), jnp.asarray([[False]])
    )
    assert result.result.follows.tolist() == [[False]]
    assert result.result.violations.tolist() == [[False]]
    assert result.evidence.trash_before_chop.tolist() == [[False]]
    assert result.result.capacity_overflow.tolist() == [[False]]


@pytest.mark.jax
@pytest.mark.parametrize("early_game", [True, False])
def test_public_candidate_and_selected_discard_classifications_agree(
    early_game,
):
    """Check the same discard through all public classification paths.

    Evaluate candidate discards with and without profiler evidence, then execute
    Chop discard. Compare masks with a ready Finesse in either phase.

    Args:
        early_game: Public phase, which cannot override the required Finesse.
    """
    # Observe the same discard through every public classification path.
    authority, state = _response_boundary()
    state = state.replace(early_game_active=jnp.asarray([early_game]))
    machine = h_group.HSM(game_topology.Topology.standard(2))
    actions = jnp.asarray([[0, 4]])
    legal = jnp.asarray([[True, True]])

    candidate = jax.jit(machine.evaluate_actions)(
        state, authority, actions, legal
    )
    profiled = _discard_catalogue(2)(state, authority, actions, legal)
    selected = _real_transition(authority, 0, state)

    assert candidate.follows.tolist() == [[False, False]]
    assert candidate.violations.tolist() == [[True, True]]
    assert candidate.capacity_overflow.tolist() == [[False, False]]
    assert all(
        jnp.array_equal(left, right)
        for left, right in zip(
            jax.tree.leaves(candidate), jax.tree.leaves(profiled.result)
        )
    )
    assert selected.follows.tolist() == [False]
    assert selected.violations.tolist() == [True]
    assert selected.capacity_overflow.tolist() == [False]

    assert selected.next_state.early_game_active.tolist() == [False]


@pytest.mark.jax
def test_catalogue_order_and_width_preserve_each_clue_recipient():
    """Check that action-list order and width preserve clue results.

    Build a three-player game with different clue recipients and evaluate full,
    narrow, and reversed action lists. Compare their classification masks and
    Minimum Value facts, including the same blocked Early Game discard.
    """
    # Keep recipients fixed while changing the catalogue arrangement.
    authority = semantic_cases.authority_boundary(
        3,
        {0: (9, 0, 12, 18, 23), 1: (3, 5, 13, 17, 22), 2: (1, 7, 11, 16, 21)},
        fireworks=(0, 0, 0, 0, 0),
    )
    authority = semantic_cases.after_clue(
        authority, target=0, next_player=2, color=0
    )
    topology = game_topology.Topology.standard(3)
    machine = h_group.HSM(topology)
    state = machine.initialize(authority)
    environment = jaxmarl.make(
        "hanabi", num_agents=3, shuffle_player_order=False
    )
    raw = jax.tree.map(lambda value: value[0], authority)
    legal = environment.get_legal_moves(raw)["agent_2"][None].astype(jnp.bool_)
    actions = jnp.arange(topology.action_count)[None]
    catalogue = _discard_catalogue(3)(state, authority, actions, legal)
    selected = jnp.asarray([[0, 10, 16, 20, 25]])
    narrow = _discard_catalogue(3)(
        state, authority, selected, legal[:, selected[0]]
    )
    reverse = _discard_catalogue(3)(
        state, authority, actions[:, ::-1], legal[:, ::-1]
    )

    assert narrow.result.follows.tolist() == [[False, True, True, True, True]]
    assert narrow.evidence.minimum_value[0, 3:].tolist() == [False, True]
    assert narrow.evidence.early_game_active.tolist() == [True]
    assert all(
        result.evidence.actions_available.tolist() == [True]
        for result in (catalogue, narrow, reverse)
    )
    assert not bool(jnp.any(catalogue.result.capacity_overflow))
    for expected, actual, reordered in zip(
        jax.tree.leaves(catalogue.result),
        jax.tree.leaves(narrow.result),
        jax.tree.leaves(reverse.result),
    ):
        assert jnp.array_equal(expected[:, selected[0]], actual)
        assert jnp.array_equal(expected, reordered[:, ::-1])
    assert jnp.array_equal(
        catalogue.evidence.minimum_value[:, selected[0]],
        narrow.evidence.minimum_value,
    )


@pytest.mark.jax
@pytest.mark.parametrize(
    "response", [hsm_types.RouteKind.PROMPT, hsm_types.RouteKind.FINESSE]
)
@pytest.mark.parametrize("overflow", [False, True])
def test_complete_catalogue_preserves_response_priority_and_overflow(
    response, overflow,
):
    """Keep complete-catalogue evidence exact for obligations and failed proofs.

    Args:
        response: Stored Prompt or required Finesse response.
        overflow: Whether persistent convention capacity has already overflowed.
    """
    # Both interfaces receive the same retained obligation and real legality.
    authority, state = _response_boundary(response)
    state = state.replace(capacity_overflow=jnp.asarray([overflow]))
    topology = game_topology.Topology.standard(2)
    environment = jaxmarl.make("hanabi", num_agents=2, shuffle_player_order=False)
    raw = jax.tree.map(lambda value: value[0], authority)
    legal = environment.get_legal_moves(raw)["agent_0"][None].astype(jnp.bool_)
    actions = jnp.arange(topology.action_count, dtype=jnp.int32)[None]
    expected = _discard_catalogue(2)(state, authority, actions, legal)
    executable = compilation.compile_catalogue(topology, state, authority, legal)
    actual = executable(state, authority, legal)

    # Full rich evidence must agree, including priorities and overflow suppression.
    for left, right in zip(jax.tree.leaves(expected), jax.tree.leaves(actual)):
        assert jnp.array_equal(left, right)
    assert bool(jnp.any(actual.result.capacity_overflow)) is overflow
    if overflow:
        assert not bool(jnp.any(actual.result.follows))
        assert not bool(jnp.any(actual.result.violations))
    elif response == hsm_types.RouteKind.FINESSE:
        assert bool(actual.result.violations[0, 0])
        assert bool(actual.result.follows[0, 9])

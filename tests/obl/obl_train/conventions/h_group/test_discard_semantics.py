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

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group import game_topology
from obl.obl_train.conventions.h_group import hsm_types
from obl.obl_train.conventions.h_group import semantic_model
from obl.obl_train.conventions.h_group.profiler import configuration
from obl.obl_train.conventions.h_group.profiler import report as report_lib
from obl.obl_train.conventions.h_group.profiler import report_text
from obl.obl_train.conventions.h_group.profiler import runtime as runtime_lib
from tests.obl.obl_train.conventions.h_group import (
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
    # Cache the production catalogue path used by the profiler.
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


@pytest.mark.jax
@pytest.mark.parametrize(
    "known_slots, expected_trash, expected_checks, expected_follows",
    [
        ((), [False, False], [True, False], [True, False]),
        ((0,), [True, False], [True, False], [True, False]),
        ((1,), [False, True], [False, True], [False, True]),
        ((0, 1), [True, True], [True, True], [True, True]),
    ],
)
def test_discard_targets_and_trash_priority_share_definite_knowledge(
    known_slots, expected_trash, expected_checks, expected_follows
):
    """Check discard decisions for different sets of known Trash cards.

    Reveal exact identities in the chosen first two slots and evaluate every
    discard after Early Game. Compare Known Trash, Chop priority, and final
    Follow flags with the expected case values.

    Args:
        known_slots: Actor slots among zero and one given exact knowledge of
            already-played identities.
        expected_trash: Expected Known Trash flags for the first two discard
            targets.
        expected_checks: Expected Trash Before Chop flags for the first two
            targets.
        expected_follows: Expected final Follow flags for the first two targets.
    """
    # Compare Chop and Trash facts across the actor's configured views.
    authority = semantic_cases.authority_boundary(
        2,
        {0: (0, 5, 10, 15, 20), 1: (1, 6, 11, 16, 21)},
        fireworks=(1, 1, 0, 0, 0),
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

    result = _inspect_discards(authority, state)

    assert result.evidence.chop.tolist() == [
        [True, False, False, False, False]
    ]
    assert result.evidence.known_trash.tolist() == [
        expected_trash + [False] * 3
    ]
    assert result.evidence.trash_before_chop.tolist() == [
        expected_checks + [False] * 3
    ]
    assert result.result.follows.tolist() == [expected_follows + [False] * 3]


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
    state = state.replace(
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


@pytest.fixture(scope="module")
def reported_boundaries():
    """Replay the reported history and collect selected inspections.

    Create and warm the seed-zero five-player runtime, then advance its real
    action prefix. Save reports at the turns used by the parameterized
    discard checks.

    Returns:
        A dictionary of BoundaryReport values keyed by turns 4, 7, 8, 11, 13,
        14, and 16.
    """
    # Replay the fixed prefix through the production profiler runner.
    prefix = (28, 7, 9, 4, 14, 46, 4, 12, 5, 26, 16, 5, 0, 7, 4, 23)
    runtime = runtime_lib.BoundaryRuntime(
        configuration.parse_args(
            ["--inspect-boundary", "--num-players", "5", "--seed", "0"]
        )
    )
    runtime.warmup()
    reports = {}
    for turn, action in enumerate(prefix, start=1):
        runtime.advance(action)
        if turn in (4, 7, 8, 11, 13, 14, 16):
            reports[turn] = runtime.inspect()
    return reports


@pytest.mark.jax
def test_reported_opening_requires_a_valuable_action(reported_boundaries):
    """Reject the opening Chop discard while valuable Play clues remain.

    Args:
        reported_boundaries: Reports from the supplied five-player history.
    """
    # Read the action facts at the known opening boundary.
    report = reported_boundaries[4]
    actions = {row["action_id"]: row for row in report.actions}
    for action_id in (14, 34, 27, 44):
        assert actions[action_id]["follows"] is True
        assert actions[action_id]["minimum_value"] is True
    assert actions[33]["follows"] is True
    assert actions[33]["minimum_value"] is False
    assert actions[0]["chop"] is True
    assert actions[0]["known_trash"] is False
    assert actions[0]["trash_before_chop"] is True
    for action_id in range(4):
        assert actions[action_id]["follows"] is False
        assert actions[action_id]["violations"] is True
    assert report.hsm_call_count == 1
    assert not report.existing_capacity_overflow
    document = report_lib.structured_boundary(report)
    assert document["schema"] == "hsm-profiler-boundary-v10"
    snapshot = document["result"]["snapshot"]
    assert snapshot["early_game_active"] is True
    assert snapshot["actions_available"] is True
    for action in report.actions[:4]:
        canonical = snapshot["actions"][action["action_id"]]
        assert all(action[key] == value for key, value in canonical.items())
        assert action["early_game_active"] is True
        assert action["actions_available"] is True
        assert "early_game_blocked" not in action
        assert tuple(row["heading"] for row in action["explanations"]) == (
            "Target",
            "Checks",
        )
    output = report_text.render_boundary(report)
    assert "Early game ✓, Actions available ✓" in output
    assert "Blocked:" not in output


@pytest.mark.jax
@pytest.mark.parametrize(
    "turn, chop, early_game, actions_available",
    [
        (7, 0, True, True),
        (8, 3, True, True),
        (11, 0, True, True),
        (13, 2, False, True),
        (14, 2, False, True),
        (16, 0, False, False),
    ],
)
def test_reported_discard_boundaries_are_consistent(
    reported_boundaries, turn, chop, early_game, actions_available
):
    """Check real discard reports against their expected Chop and phase.

    Read the chosen replay report and compare every discard's targets, checks,
    and final decision. Check factual phase and availability, explanation labels,
    lack of overflow, and the single catalogue-call count.

    Args:
        reported_boundaries: Shared mapping from selected real-history turns to
            profiler reports.
        turn: Completed-action count selecting the report to check.
        chop: Expected Chop slot in the selected report.
        early_game: Expected public phase after the prefix.
        actions_available: Whether a qualifying play or clue remains.
    """
    # Compare each discard with its phase and availability facts.
    report = reported_boundaries[turn]
    snapshot = report_lib.structured_boundary(report)["result"]["snapshot"]
    assert snapshot["early_game_active"] is early_game
    assert snapshot["actions_available"] is actions_available
    actions = report.actions
    discards = [action for action in actions if action["action_id"] < 4]
    assert len(discards) == 4
    early_blocked = early_game and actions_available
    checks = ["Trash before chop", "Early game", "Actions available"]
    for action in discards:
        canonical = snapshot["actions"][action["action_id"]]
        assert all(action[key] == value for key, value in canonical.items())
        selected_chop = action["action_id"] == chop
        explanations = action["explanations"]
        assert [row["heading"] for row in explanations] == ["Target", "Checks"]
        facts = {
            fact["label"]: fact["established"]
            for row in explanations
            for fact in row["facts"]
        }
        assert facts["Known trash"] is False
        assert facts["Chop"] is selected_chop
        assert facts["Trash before chop"] is selected_chop
        assert facts["Early game"] is early_game
        assert facts["Actions available"] is actions_available
        assert action["early_game_active"] is early_game
        assert action["actions_available"] is actions_available
        assert [fact["label"] for fact in explanations[1]["facts"]] == checks
        assert action["follows"] is (selected_chop and not early_blocked)
        assert action["violations"] is (not selected_chop or early_blocked)
    text = report_text.render_boundary(report)
    assert "Blocked:" not in text
    assert "Priority:" not in text
    assert "Play/clue before first chop" not in text
    assert not report.existing_capacity_overflow
    assert report.hsm_call_count == 1
    if turn == 16:
        tempo_clue = next(row for row in actions if row["action_id"] == 11)
        assert tempo_clue["follows"] is True
        assert tempo_clue["minimum_value"] is False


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

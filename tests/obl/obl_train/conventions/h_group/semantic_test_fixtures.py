# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Build small authority states and stored meanings for semantic tests.

Use the boundary helpers to place known cards and fireworks into seed-zero
games. Use the Prompt cases to install specific stored connections, and
observer_card_notes to combine one observer's results. The after-action helpers
make partial test boundaries rather than running complete environment steps.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxmarl

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group import authority as authority_lib
from obl.obl_train.conventions.h_group import game_topology
from obl.obl_train.conventions.h_group import hsm_types

project_views = jax.jit(
    authority_lib.project_safe_actions,
    static_argnames=("topology", "all_outer", "variant_limit"),
)


def card(identity: int) -> jax.Array:
    """Encode one identity as a physical card array.

    Create a 25-entry one-hot vector and reshape it into color and rank axes.
    Use the same float32 representation as the authority hand arrays.

    Args:
        identity: Zero-based color-major identity index from 0 through 24.

    Returns:
        A float32 [5, 5] card array.
    """
    return jax.nn.one_hot(identity, 25, dtype=jnp.float32).reshape(5, 5)


def authority_boundary(
    num_players: int,
    hands_by_player: dict[int, tuple[int, ...]],
    *,
    fireworks: tuple[int, ...],
) -> object:
    """Create a batched reset state with chosen hands and fireworks.

    Reset a fixed-seat seed-zero game, replace the specified players' physical
    hands, and set each color's completed ranks and the total score. Add a
    leading game axis to every state field.

    Args:
        num_players: Number of seats in the reset game.
        hands_by_player: Mapping from seat to identities in that seat's
            hand-slot order.
        fireworks: Five completed-rank counts, one per color.

    Returns:
        An authority state with one leading game row. Literal card knowledge
        remains at its reset value.
    """
    environment = jaxmarl.make(
        "hanabi", num_agents=num_players, shuffle_player_order=False
    )
    _, authority = environment.reset(jax.random.PRNGKey(0))
    hands = authority.player_hands
    for player, identities in hands_by_player.items():
        physical = jnp.stack([card(identity) for identity in identities])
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


def boundary(
    recipient_identities: tuple[int, ...], *, fireworks: tuple[int, ...]
) -> object:
    """Create a two-player boundary with a chosen recipient hand.

    Pass player one's identities and the requested firework heights to
    authority_boundary. Leave player zero's physical hand as dealt by the
    seed-zero reset.

    Args:
        recipient_identities: Player one's five card identities in hand order.
        fireworks: Five completed-rank counts, one per color.

    Returns:
        A batched authority state for one two-player game.
    """
    return authority_boundary(2, {1: recipient_identities}, fireworks=fireworks)


def after_clue(
    authority: object,
    *,
    next_player: int = 1,
    target: int | None = None,
    color: int | None = None,
    rank: int | None = None,
) -> object:
    """Build a partial next boundary for a clue test.

    Advance the turn, choose the next player, and clear the final clue-token
    bit. If a target is supplied, narrow its literal knowledge from touched and
    untouched cards and set the matching positive color or rank markers.

    Args:
        authority: One-game authority state before the test clue.
        next_player: Seat to mark as acting after the clue.
        target: Recipient seat, or None to skip literal clue changes.
        color: Zero-based color to reveal; takes precedence over rank.
        rank: Zero-based rank to reveal when color is None and target is
            supplied.

    Returns:
        A replaced authority state with the listed fields changed; no
        environment step or general legality check is run.
    """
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
        identity_axis // 5 == color
        if color is not None
        else identity_axis % 5 == rank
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


def after_play(authority: object, *, color: int, rank: int) -> object:
    """Build a partial boundary after player one plays its first card.

    Shift player one's remaining physical cards left and leave the last slot
    empty. Mark the supplied firework card as played, add one to score and turn,
    and set player zero as the next actor.

    Args:
        authority: One-game two-player authority state before the test play.
        color: Zero-based firework color to mark.
        rank: Zero-based rank to mark as played.

    Returns:
        A replaced authority state without a draw or a full update of literal
        knowledge and deck fields.
    """
    shifted = authority.player_hands.at[:, 1, :-1].set(
        authority.player_hands[:, 1, 1:]
    )
    shifted = shifted.at[:, 1, -1].set(0)
    return authority.replace(
        player_hands=shifted,
        fireworks=authority.fireworks.at[:, color, rank].set(1),
        cur_player_idx=jnp.asarray([[1.0, 0.0]], dtype=jnp.float32),
        score=authority.score + 1,
        turn=authority.turn + 1,
    )


def after_discard(authority: object) -> object:
    """Build a partial boundary after player zero discards its first card.

    Shift player zero's physical hand left, clear the final slot, and advance
    the turn to player one. Leave discard-pile, token, deck, and
    literal-knowledge fields unchanged for the caller's fixture.

    Args:
        authority: One-game two-player authority state before the test discard.

    Returns:
        The replaced authority state with the shortened physical hand.
    """
    shifted = authority.player_hands.at[:, 0, :-1].set(
        authority.player_hands[:, 0, 1:]
    )
    shifted = shifted.at[:, 0, -1].set(0)
    return authority.replace(
        player_hands=shifted,
        cur_player_idx=jnp.asarray([[0.0, 1.0]], dtype=jnp.float32),
        turn=authority.turn + 1,
    )


def _install_two_candidate_prompt(
    state: hsm_types.HSMState,
) -> hsm_types.HSMState:
    """Store a red-one Prompt with two candidate cards.

    Use Route zero and observer variant zero to connect player one's red two to
    player zero's first two cards. Require a red one from those candidates
    before the focus can become a ready Play.

    Args:
        state: One-game two-player HSM state with available Route-zero storage.

    Returns:
        A new state containing the two-candidate Prompt.
    """
    state = state.replace(
        route_variant_bits=state.route_variant_bits.at[0, 0].set(1),
        route_focus_card_id=state.route_focus_card_id.at[0, 0].set(5),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(1 << 1),
        route_final_kind=state.route_final_kind.at[0, 0].set(
            int(hsm_types.RouteKind.PLAY)
        ),
        route_candidate_card_ids=state.route_candidate_card_ids.at[
            0, 0, 0, :2
        ].set(jnp.asarray([0, 1], dtype=jnp.int8)),
        route_candidate_counts=state.route_candidate_counts.at[0, 0, 0].set(2),
        route_prerequisite_identity_masks=(
            state.route_prerequisite_identity_masks.at[0, 0, 0].set(1)
        ),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 0, 0].set(
            int(hsm_types.RouteKind.PROMPT)
        ),
        route_prerequisite_owners=state.route_prerequisite_owners.at[
            0, 0, 0
        ].set(0),
        route_prerequisite_count=state.route_prerequisite_count.at[0, 0].set(1),
    )
    return state


def prompt_projection_case(
    force_first: bool,
) -> tuple[object, object, game_topology.Topology]:
    """Build a red-one Prompt case with two ambiguous hidden candidates.

    Give player zero's first cards red-one/blue-one and red-one/green-one
    possibilities, then install their Prompt to a visible red two. When
    requested, add a separate blue-one Play meaning to the first candidate so it
    cannot supply the red one.

    Args:
        force_first: Whether to constrain the first candidate to blue one with a
            separate Play Route.

    Returns:
        A tuple (state, authority, topology) for the one-game two-player case.
    """
    environment = jaxmarl.make(
        "hanabi", num_agents=2, shuffle_player_order=False
    )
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
    topology = game_topology.Topology.standard(2)
    state = h_group.HSM(topology).initialize(authority)
    state = _install_two_candidate_prompt(state)
    if force_first:
        state = state.replace(
            route_variant_bits=state.route_variant_bits.at[0, 1].set(1),
            route_focus_card_id=state.route_focus_card_id.at[0, 1].set(0),
            route_identity_mask=state.route_identity_mask.at[0, 1].set(1 << 20),
            route_final_kind=state.route_final_kind.at[0, 1].set(
                int(hsm_types.RouteKind.PLAY)
            ),
        )
    return state, authority, topology


def _install_waiting_prompt_chain(
    state: hsm_types.HSMState,
) -> hsm_types.HSMState:
    """Store Bob's red-one and red-two steps before Cathy's red three.

    Use Route zero in Cathy's observer variant and keep the two Bob cards as
    consecutive one-candidate Prompt stages. Leave the cursor at the first stage
    so red two remains a future prerequisite.

    Args:
        state: One-game three-player HSM state with the fixed red cards
            installed.

    Returns:
        A new state containing the two-stage Prompt chain.
    """
    bob_r1, bob_r2 = state.hand_card_ids[0, 1, :2]
    cathy_r3 = state.hand_card_ids[0, 2, 0]
    state = state.replace(
        route_variant_bits=state.route_variant_bits.at[0, 0].set(1 << 2),
        route_focus_card_id=state.route_focus_card_id.at[0, 0].set(cathy_r3),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(1 << 2),
        route_final_kind=state.route_final_kind.at[0, 0].set(
            int(hsm_types.RouteKind.PLAY)
        ),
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
        ].set(int(hsm_types.RouteKind.PROMPT)),
        route_prerequisite_owners=state.route_prerequisite_owners.at[
            0, 0, :2
        ].set(1),
        route_prerequisite_count=state.route_prerequisite_count.at[0, 0].set(2),
    )
    return state


def future_prompt_reuse_case() -> tuple[object, object, game_topology.Topology]:
    """Build a three-player game with a waiting two-stage Prompt chain.

    Reset seed 64, replace all hands with fixed identities, and give Bob's red
    one and red two and Cathy's red three literal rank clues. Initialize the HSM
    and install the chain in Cathy's observer variant.

    Returns:
        A tuple (state, authority, topology) for the one-game three-player case.
    """
    environment = jaxmarl.make(
        "hanabi", num_agents=3, shuffle_player_order=False
    )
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
        card_knowledge=authority.card_knowledge.at[players, slots].set(
            rank_masks
        ),
        ranks_revealed=authority.ranks_revealed.at[players, slots, ranks].set(
            1
        ),
    )
    authority = jax.tree.map(lambda value: value[None], authority)
    topology = game_topology.Topology.standard(3)
    state = h_group.HSM(topology).initialize(authority)
    state = _install_waiting_prompt_chain(state)
    return state, authority, topology


def observer_card_notes(
    views: hsm_types.SafeProjection, observer: int
) -> tuple[jax.Array, jax.Array]:
    """Combine the active notes of one observer in the first game.

    Find active variants owned by the requested observer and assert that at
    least one exists. OR their note masks and ready masks separately across
    variants, keeping player and hand-slot order.

    Args:
        views: Safe views with leading game and observer-variant axes.
        observer: Physical observer seat whose variants should be combined.

    Returns:
        A tuple (notes, ready), shaped [players, hand_size, note_kinds] and
        [players, hand_size, 3].

    Raises:
        AssertionError: The first game has no active variant for that observer.
    """
    active = views.variant_active[0] & (views.outer_observer[0] == observer)
    assert bool(jnp.any(active))
    notes = views.card_notes.masks[0]
    ready = views.card_notes.ready_masks[0]
    return tuple(
        jnp.bitwise_or.reduce(
            jnp.where(active[:, None, None, None], values, 0), axis=0
        )
        for values in (notes, ready)
    )

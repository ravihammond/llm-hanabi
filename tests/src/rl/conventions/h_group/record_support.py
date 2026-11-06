"""Declare small current tracker inputs for component contract tests.

These records are premises supplied to a local production rule. They do not
claim that a public clue history creates the supplied convention evidence.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import (
    hsm_types, provenance, records, role_projection, support_lanes)
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import scenario_support


class ResponseGroupEvidence(NamedTuple):
    """Describe a compatible original reply separately from its display proof.

    Attributes:
        displayed_finesse: Current separately certified display word.
        play_possible: Compatibility of the original Play alternative.
        play_domains: Supported R1 source and R2 focus words in that alternative.
        play_reply: R1 Finesse reply prescribed by the compatible original lane.
    """

    displayed_finesse: int
    play_possible: bool
    play_domains: jax.Array
    play_reply: int


def _ready_facts(topology: Topology, batch_size: int) -> hsm_types.ReadyFacts:
    """Start with nonempty ordinary knowledge and no convention permissions.

    Args:
        topology: Standard observer, owner and hand dimensions.
        batch_size: Number of independent component input frames.

    Returns:
        Actual ReadyFacts containing broad possibilities and empty roles.
    """
    # Unknown cards have broad support. Empty support would instead report a
    # failed calculation, so it cannot stand in for ordinary uncertainty.
    shape = (batch_size, topology.num_players, topology.num_players,
             topology.hand_size)
    broad = jnp.full(shape, hsm_types.FULL_IDENTITY_MASK, jnp.uint32)
    empty = jnp.zeros(shape, jnp.uint32)
    return hsm_types.ReadyFacts(
        grounded_masks=broad, support_masks=broad, good_touch_masks=empty,
        duplicated_masks=empty, role_masks=jnp.zeros(shape + (6,), jnp.uint32),
        ready_masks=jnp.zeros(shape + (3,), jnp.uint32),
        condition_flags=jnp.zeros(shape, jnp.bool_),
        useful_copy_guaranteed=jnp.zeros(shape, jnp.bool_),
        required_masks=jnp.zeros(shape[:-1], jnp.uint32),
        simplified=jnp.zeros(shape[:-1], jnp.bool_),
        prompt_plays=hsm_types.PromptPlayFacts(empty, empty, empty))


def prepared_state(players: int, batch_size: int = 1) -> hsm_types.HSMState:
    """Create declared component premises using the current immutable records.

    Args:
        players: Standard number of physical seats, from two through five.
        batch_size: Number of independent frames sharing the same topology.

    Returns:
        An occupied original-card map with broad knowledge and no clue evidence.
    """
    # Original IDs follow the real initial deal order. Tests can then supply the
    # exact local facts they want to check without creating an old solver bank.
    topology = Topology.standard(players)
    cards = jnp.arange(players * topology.hand_size, dtype=jnp.int32)
    cards = cards.reshape((players, topology.hand_size))
    return hsm_types.HSMState(
        hand_card_ids=jnp.broadcast_to(cards, (batch_size,) + cards.shape),
        literal_masks=jnp.full((batch_size, hsm_types.MAX_CARDS),
                               hsm_types.FULL_IDENTITY_MASK, jnp.uint32),
        literal_positive=jnp.zeros((batch_size, hsm_types.MAX_CARDS), jnp.bool_),
        revealed_identities=jnp.full((batch_size, hsm_types.MAX_CARDS), -1, jnp.int32),
        clues=records.empty(batch_size, topology),
        ready=_ready_facts(topology, batch_size),
        early_game=jnp.ones((batch_size, players), jnp.bool_),
        capacity_overflow=jnp.zeros((batch_size,), jnp.bool_),
        unresolved=jnp.zeros((batch_size,), jnp.bool_))


def required_response_boundary(white_kind=None):
    """Declare the original Blue duty beside an optional White response.

    Args:
        white_kind: Current Prompt1 or Finesse2 category, or no White duty.

    Returns:
        Current typed component facts and a physically consistent dealt board.
    """
    # These are explicitly supplied local consumer premises. The matching
    # physical deal does not claim public clue admission or response lifecycle.
    raw = scenario_support.arranged_authority(
        2, {0: (0, 5, 10, 15, 20), 1: (1, 6, 11, 16, 21)})
    boundary = jax.tree.map(lambda value: value[None], raw)
    boundary = boundary.replace(info_tokens=jnp.zeros_like(boundary.info_tokens))
    state = prepared_state(2)
    ready = state.ready
    support = ready.support_masks.at[0, 0, 0, 4].set(1 << 20)
    roles = ready.role_masks.at[0, 0, 0, 4, 2].set(1 << 20)
    replies = ready.ready_masks.at[0, 0, 0, 4, 2].set(1 << 20)
    if white_kind is not None:
        support = support.at[0, 0, 0, 3].set(1 << 15)
        roles = roles.at[0, 0, 0, 3, white_kind].set(1 << 15)
        replies = replies.at[0, 0, 0, 3, white_kind].set(1 << 15)
    return state.replace(
        early_game=jnp.zeros((1, 2), jnp.bool_),
        ready=ready.replace(support_masks=support, role_masks=roles,
                            ready_masks=replies)), boundary


def touch_only_plan(state, touch_masks, touch_strength):
    """Declare original positive touches without adding a focus prescription.

    Args:
        state: Current typed tracker supplying original recipient-zero card IDs.
        touch_masks: Explicit observer/hand identity words for component premises.
        touch_strength: Explicit observer/hand weak1 or useful-copy2 strengths.

    Returns:
        Actual CluePlan carrying those premises through the current record seam.
    """
    # Only named original cards receive positive evidence. The absent focus
    # keeps this component about the supplied touch strength, never play duties.
    batch, observers, hand = state.hand_card_ids.shape
    shape = (batch, observers, hand)
    masks = jnp.broadcast_to(jnp.asarray(touch_masks, jnp.uint32), shape)
    strength = jnp.broadcast_to(jnp.asarray(touch_strength, jnp.uint8), shape)
    touched = jnp.where(jnp.any(masks != 0, axis=1), state.hand_card_ids[:, 0], -1)
    dependencies = jnp.broadcast_to(provenance.card_bits(touched)[:, None], shape + (2,))
    yes, no = jnp.ones((batch,), jnp.bool_), jnp.zeros((batch,), jnp.bool_)
    return hsm_types.CluePlan(
        giver=jnp.ones((batch,), jnp.int32), target=jnp.zeros((batch,), jnp.int32),
        kind=jnp.zeros((batch,), jnp.int8), value=jnp.zeros((batch,), jnp.int8),
        touched_card_ids=touched, focus_card_ids=jnp.full((batch, observers), -1, jnp.int32),
        accepted=jnp.any(masks != 0, axis=-1),
        play_routes=records.empty_play_routes((batch, observers)),
        save_routes=records.empty_save_routes((batch, observers)),
        touch_masks=masks, touch_strength=strength, touch_dependencies=dependencies,
        touch_belief_masks=jnp.zeros(shape, jnp.uint32),
        side_reserved_masks=jnp.zeros(shape, jnp.uint32),
        side_reserved_dependencies=jnp.zeros(shape + (2,), jnp.uint32),
        classification=hsm_types.HSMClassification(yes, no, no, no),
        trusted_touch=no)


def _response_records(keep_save: bool, conditional: bool):
    """Declare a known original R1 responder before one same-owner R2 focus.

    Args:
        keep_save: Retain a Two Save sibling that can avoid the response.
        conditional: Keep the original one-candidate deferred-window flag.

    Returns:
        Actual current PlayRoutes and SaveRoutes for one component clue group.
    """
    # This original Play asks card0 for R1 before card4 supplies R2. The Save
    # sibling protects that same R2 focus without asking any card to answer.
    routes = records.empty_play_routes(())
    routes = records.make_play_routes(
        routes.identities.at[0].set(1), routes.alive.at[0].set(True),
        routes.stage_identity_masks.at[0, 0].set(1),
        routes.stage_roles.at[0, 0].set(3),
        routes.candidate_ids.at[0, 0, 0].set(0),
        routes.conditional.at[0, 0].set(conditional))
    saves = records.empty_save_routes(())
    saves = records.make_save_routes(
        saves.identities.at[0].set(1), saves.kinds.at[0].set(4),
        saves.alive.at[0].set(keep_save))
    return routes, saves


def _response_group_laws(routes, saves):
    """Reduce the declared group's actual local rows with current producers.

    Args:
        routes: Original R1 Finesse and its R2 Play focus.
        saves: Optional original R2 Two Save with no supplier prescription.

    Returns:
        Semantic role words, shared replies and compact original lane evidence.
    """
    # Exact ordinary component premises keep both meanings physically possible.
    # The production reducer, rather than a supplied readiness Boolean, decides
    # whether the original response is shared by every compatible meaning.
    cards = jnp.asarray((0, 4), jnp.int32)
    support = jnp.asarray((1, 2), jnp.uint32)
    playable = jnp.uint32(sum(1 << identity for identity in (0, 5, 10, 15, 20)))
    views = support_lanes.group_views(
        routes, saves, 4, cards, jnp.full((50,), -1, jnp.int32), support,
        jnp.zeros((2, 2), jnp.uint32), jnp.zeros((2,), jnp.bool_),
        jnp.ones((2,), jnp.bool_),
        jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32), jnp.uint32(0), playable)
    shared = provenance.union(jnp.where(views.possible[:, None], views.domains, 0), 0)
    windows = jnp.broadcast_to(support, views.domains.shape)
    roles, ready = role_projection.group_laws(
        routes, saves, 4, cards, shared, views.domains, views.possible, windows, playable)
    displayed, _ = role_projection.group_diagnostics(
        routes, saves, 4, cards, shared, views.domains, views.possible,
        views.certified, windows, playable)
    _, lane_replies, _, _ = role_projection._stage_words(
        routes, 4, cards, views.domains[:5], windows[:5], playable)
    evidence = ResponseGroupEvidence(
        int(displayed[0, 2]), bool(views.possible[0]), views.domains[0],
        int(lane_replies[0, 0, 2]))
    return roles, ready, evidence


def _store_response_group(state, routes, saves):
    """Keep the supplied original group beside its reduced component facts.

    Args:
        state: Standard current component tracker with original IDs0 through9.
        routes: Original supplier geometry supplied to this component.
        saves: Same-focus optional Save interpretation.

    Returns:
        State retaining the typed original records in Alice's first clue slot.
    """
    # This is declared evidence, not an actual selected admission. Other
    # observers retain their empty premises instead of inheriting Alice's law.
    bank = state.clues
    stored_routes = jax.tree.map(
        lambda table, value: table.at[0, 0, 0].set(value), bank.play_routes, routes)
    stored_saves = jax.tree.map(
        lambda table, value: table.at[0, 0, 0].set(value), bank.save_routes, saves)
    bank = bank.replace(
        count=bank.count.at[0].set(1), giver=bank.giver.at[0, 0].set(1),
        target=bank.target.at[0, 0].set(0),
        focus_card_ids=bank.focus_card_ids.at[0, 0, 0].set(4),
        accepted=bank.accepted.at[0, 0, 0].set(True),
        play_routes=stored_routes, save_routes=stored_saves)
    return state.replace(clues=bank)


def response_group_state(keep_save: bool, conditional: bool):
    """Produce current response premises from an explicitly declared clue group.

    Args:
        keep_save: Whether a compatible original Two Save avoids the Finesse.
        conditional: Whether the sole original responder retains a deferred flag.

    Returns:
        Actual HSMState and compatible original lane/reply/display evidence.
    """
    # First reduce original relationships through production's local group laws.
    # Public classification then consumes their resulting semantic permissions.
    routes, saves = _response_records(keep_save, conditional)
    roles, replies, evidence = _response_group_laws(routes, saves)
    state = _store_response_group(prepared_state(2), routes, saves)
    ready = state.ready
    support = ready.support_masks.at[0, 0, 0, 0].set(1)
    support = support.at[0, 0, 0, 1].set(1 << 5).at[0, 0, 0, 4].set(2)
    role_words = ready.role_masks.at[0, 0, 0, 0].set(roles[0])
    role_words = role_words.at[0, 0, 0, 4].set(roles[1])
    response_words = ready.ready_masks.at[0, 0, 0, 0].set(replies[0])
    response_words = response_words.at[0, 0, 0, 4].set(replies[1])
    state = state.replace(ready=ready.replace(
        support_masks=support, grounded_masks=support,
        role_masks=role_words, ready_masks=response_words))
    return state, evidence

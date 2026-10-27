# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Project requested boundary diagnostics from the shared original knowledge.

Training retains compact semantic card facts. Inspection additionally asks for
certified possible meanings, original conditional pairs and visible Finesses.
These display witnesses never become new permissions or retained evidence.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import card_rules, hsm_types, knowledge, role_projection, scope_recovery, workers
from . import receiver_decisions


class BoundaryCompleteness(NamedTuple):
    """Describe completion of each category consumed by the snapshot formatter.

    Attributes:
        card_notes: Category completion [B, P, H, 10].
        ready: Diagnostic response completion [B, P, H, 3].
        known_trash: Expendability completion [B, P, H].
        conditions: Original paired-condition completion [B, P, H].
        observations: SELF observed-Finesse completion [B, P, H].
        note_identities: Compact-note completion [B, P, H].
        responses: Semantic actor obligation and priority completion [B].
    """

    card_notes: jax.Array
    ready: jax.Array
    known_trash: jax.Array
    conditions: jax.Array
    observations: jax.Array
    note_identities: jax.Array
    responses: jax.Array


class BoundaryDiagnostics(NamedTuple):
    """Carry complete card diagnostics without copying numerical scope banks.

    Attributes:
        card_note_masks: Ten canonical identity categories [B, P, H, 10].
        ready_masks: Diagnostic Play, Prompt and Finesse words [B, P, H, 3].
        known_trash_by_card: Established expendability [B, P, H].
        conditional_finesses: Original target/blocker identity records.
        observed_finesse_masks: Original SELF observed identities [B, P, H].
        note_identities: Preferred compact-note identities [B, P, H].
        required_finesse_card_ids: Semantic actor obligations [B, H], padded -1.
        prioritized_finesse_card_id: Last required actor slot's stable ID [B].
        early_game_active: Inspected observer's retained opening phase [B].
        complete: Completion for exactly the categories above.
    """

    card_note_masks: jax.Array
    ready_masks: jax.Array
    known_trash_by_card: jax.Array
    conditional_finesses: hsm_types.ConditionalFinesseProjection
    observed_finesse_masks: jax.Array
    note_identities: jax.Array
    required_finesse_card_ids: jax.Array
    prioritized_finesse_card_id: jax.Array
    early_game_active: jax.Array
    complete: BoundaryCompleteness


def _owner_rows(roles, ready, conditions, topology):
    """Select each modeled owner's hand from the requested observer scopes.

    Args:
        roles: Diagnostic words [B, 1, P, C, 6].
        ready: Diagnostic response words [B, 1, P, C, 3].
        conditions: Original target/blocker words [B, 1, P, C, C].
        topology: Standard player and hand dimensions, with C equal to P times H.

    Returns:
        Owner-hand role, response and paired identity arrays.
    """
    # Each row comes from its own concealed-owner frame. Only the target axis
    # is selected; its blocker may remain anywhere in the current public hands.
    owners = jnp.arange(topology.num_players)[:, None]
    positions = owners * topology.hand_size + jnp.arange(topology.hand_size)
    meanings = roles[:, 0, owners, positions]
    responses = ready[:, 0, owners, positions]
    pairs = conditions[:, 0, owners, positions]
    shape = (roles.shape[0], topology.num_players, topology.hand_size)
    return meanings, responses, pairs.reshape(shape + shape[1:])


def _paired_conditions(words, cards):
    """Attach both original stable references to every nonempty paired word.

    Args:
        words: Target/blocker identity masks [B, P, H, P, H].
        cards: Current stable card IDs [B, P, H].

    Returns:
        ConditionalFinesseProjection in the same fixed target/blocker geometry.
    """
    # Retain the exact pair until host formatting unions equal references. A
    # replacement card has its own ID and cannot inherit an original blocker.
    targets = cards[..., None, None]
    blockers = cards[:, None, None]
    valid = (words != 0) & (targets >= 0) & (blockers >= 0)
    return hsm_types.ConditionalFinesseProjection(
        jnp.where(valid, targets, -1), jnp.where(valid, words, jnp.uint32(0)),
        jnp.where(valid, blockers, -1))


def _responses(state, actors):
    """Read actual required responses from the original semantic cache.

    Args:
        state: Unmodified current tracker state and prepared card facts.
        actors: Acting physical seats [B].

    Returns:
        Required original IDs [B, H] and the prioritized original ID [B].
    """
    # Diagnostic witnesses can explain a possible Finesse without requiring
    # it. Response priority therefore reads only original semantic readiness.
    games = jnp.arange(actors.shape[0])
    cards = state.hand_card_ids[games, actors]
    ready = state.ready.ready_masks[games, actors, actors, :, 2]
    required = (cards >= 0) & (ready != 0)
    slots = jnp.arange(cards.shape[-1])
    priority = jnp.max(jnp.where(required, slots, -1), axis=-1)
    selected = cards[games, jnp.maximum(priority, 0)]
    return jnp.where(required, cards, -1), jnp.where(priority >= 0, selected, -1)


def _compact_notes(support, good, finesse, observed, trash, duplicated, clued):
    """Choose the canonical compact identity category without reinterpretation.

    Args:
        support: Complete supported identity words [B, P, H].
        good: Independently useful Good Touch identity words.
        finesse: Certified diagnostic Finesse identity words.
        observed: Original SELF observed-Finesse words.
        trash: Public dead identities within ordinary Grounded knowledge.
        duplicated: Independently supplied duplicate identities.
        clued: Positive literal clue flags for the original current cards.

    Returns:
        Preferred compact-note identity words [B, P, H].
    """
    # A visible observation can explain a note beyond ordinary owner support.
    # Category preference remains useful, blind response, expendable, then Trash.
    lower = support | observed
    useful = good & lower & ~(trash | duplicated)
    expendable = (lower != 0) & ((lower & ~(trash | duplicated)) == 0)

    # Every remaining identity is expendable, but the card is still uncertain.
    # Keep its Trash possibilities beside its independently duplicated ones.
    duplicate_note = jnp.where(
        clued & expendable & ((lower & duplicated) != 0), lower, 0)
    useless = (lower != 0) & ((lower & ~trash) == 0)
    trash_note = jnp.where(useless, lower & trash, 0)
    finesse_note = (finesse & lower) | observed
    fallback = jnp.where(duplicate_note != 0, duplicate_note, trash_note)
    return jnp.where(useful != 0, useful,
                      jnp.where(finesse_note != 0, finesse_note, fallback))


def _receiver_completeness(complete, decisions, actors):
    """Mark only receiver questions affected by an unrepresented reading.

    Args:
        complete: Existing physical and factual completion packet.
        decisions: Current decision projection for the requested observer.
        actors: Actual acting seats whose response priority is being reported.

    Returns:
        Completion with uncertain receiver meanings distinguished from absence.
    """
    # Grounded, Trash and observed factual evidence remain independently known.
    unknown = decisions.incomplete
    priority = decisions.priority_incomplete[..., None]
    notes = complete.card_notes.at[..., 1:8].set(
        complete.card_notes[..., 1:8] & ~unknown[..., None])
    notes = notes.at[..., 3:5].set(notes[..., 3:5] & ~priority[..., None])
    notes = notes.at[..., 9].set(notes[..., 9] & ~unknown)
    ready = complete.ready & ~unknown[..., None]
    ready = ready.at[..., 1:3].set(ready[..., 1:3] & ~priority[..., None])
    games = jnp.arange(actors.shape[0])
    return complete._replace(
        card_notes=notes, ready=ready, known_trash=complete.known_trash & ~unknown,
        conditions=complete.conditions & ~(unknown | priority),
        note_identities=complete.note_identities & ~unknown,
        responses=complete.responses & ~decisions.priority_incomplete[games, actors])


def _completeness(state, context, decisions=None):
    """Keep operational failures visible on the fields they can invalidate.

    Args:
        state: Original tracker with explicit unresolved and capacity flags.
        context: Requested original observer contexts and numerical feasibility.
        decisions: Optional projected receiver questions for this observer.

    Returns:
        BoundaryCompleteness with one status per consumed diagnostic field.
    """
    # A failed calculation must never turn empty output into a complete negative
    # answer. Ordinary Grounded completion remains independently measurable.
    shape = state.hand_card_ids.shape
    physical = jnp.all(context.physical.feasible.reshape((shape[0], -1)), -1)
    semantic = context.feasible | ~context.base.retained[..., None]
    complete = physical & jnp.all(semantic.reshape((shape[0], -1)), -1)
    complete &= ~state.unresolved & ~state.capacity_overflow
    cards = jnp.broadcast_to(complete[:, None, None], shape)
    notes = jnp.broadcast_to(cards[..., None], shape + (10,))
    notes = notes.at[..., 0].set(jnp.broadcast_to(physical[:, None, None], shape))
    ready = jnp.broadcast_to(cards[..., None], shape + (3,))
    result = BoundaryCompleteness(notes, ready, cards, cards, cards, cards, complete)
    if decisions is not None:
        result = _receiver_completeness(result, decisions, context.observer_ids[:, 0])
    return result


def _collect_tile(state, authority, topology):
    """Project a bounded tile of complete original decision boundaries.

    Args:
        state: Current immutable tracker with all-observer cached card facts.
        authority: Matching batched public game authority.
        topology: Standard player and hand geometry.

    Returns:
        BoundaryDiagnostics ready for the unchanged canonical snapshot formatter.
    """
    # Clue queries use a separate passed-response context. Inspection starts
    # here at the untouched boundary and prepares its one requested observer.
    actors = jnp.argmax(authority.cur_player_idx, axis=-1).astype(jnp.int32)
    games = jnp.arange(actors.shape[0])
    context = knowledge.prepare_context(state, authority, topology, actors[:, None])
    context = scope_recovery.repair(context, state.ready.simplified[games, actors][:, None])
    projection = knowledge.project_diagnostics(context, state.clues)
    roles, ready, pairs = _owner_rows(*projection, topology)
    facts = jax.tree.map(lambda value: value[games, actors], state.ready)
    dead = card_rules.dead_mask(authority)[:, None, None]
    playable = card_rules.playable_mask(authority)[:, None, None]
    roles, ready = role_projection.finish(roles, ready, facts.support_masks,
                                          facts.good_touch_masks, playable, dead)
    decisions = receiver_decisions.current(
        facts.replace(role_masks=roles, ready_masks=ready), dead[:, 0, 0], playable[:, 0, 0],
        card_rules.remaining_copies(authority))
    roles, ready = decisions.role_masks, decisions.ready_masks

    # Shared matching and supplier calculations already produced the cached
    # facts. No cohort or duplicate solver runs again for these display fields.
    observed = knowledge.observed_self(context, state.clues).masks
    observed = observed[:, 0].reshape(state.hand_card_ids.shape)
    trash = facts.grounded_masks & dead
    known = (decisions.support_masks != 0)
    known &= (decisions.support_masks & ~(trash | decisions.duplicated_masks)) == 0
    cards = state.hand_card_ids
    clued = state.literal_positive[games[:, None, None], jnp.maximum(cards, 0)]
    clued &= cards >= 0
    note = _compact_notes(decisions.support_masks, decisions.good_touch_masks, roles[..., 2],
                           observed, trash, decisions.duplicated_masks, clued)
    notes = jnp.concatenate((facts.grounded_masks[..., None],
                              decisions.good_touch_masks[..., None], roles,
                              trash[..., None], decisions.duplicated_masks[..., None]), -1)
    required, prioritized = _responses(state, actors)
    return BoundaryDiagnostics(
        notes, ready, known, _paired_conditions(pairs, cards), observed, note,
        required, prioritized, state.early_game[games, actors],
        _completeness(state, context, decisions))


def collect_boundary(state, authority, topology):
    """Project requested diagnostics while bounding temporary owner scopes.

    Args:
        state: Current immutable tracker with all-observer cached card facts.
        authority: Matching batched public game authority.
        topology: Standard player and hand geometry.

    Returns:
        BoundaryDiagnostics in the unchanged original game order.
    """
    # Inspection prepares one observer and P owner scopes per game. Tile the
    # original records before preparation and retain only formatted evidence.
    def collect_tile(current, physical):
        """Read the original actor's diagnostics for this bounded game tile."""
        # Candidate clue contexts never replace the inspected original bank.
        return _collect_tile(current, physical, topology)

    return workers.map_batches(collect_tile, state, authority,
                               width=128 // topology.num_players)

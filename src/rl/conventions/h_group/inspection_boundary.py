# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Project requested boundary diagnostics from the shared original knowledge.

Training retains compact semantic card facts. Inspection additionally asks for
certified possible meanings, original conditional pairs and visible Finesses.
These display witnesses never become new permissions or retained evidence.
"""

from enum import IntEnum
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import card_rules, hsm_types, knowledge, role_projection, workers


class PredictedNoteKind(IntEnum):
    """Describe a predicted owner's note without assigning a factual role."""

    NONE = 0
    USEFUL = 1
    DUPLICATED = 2
    TRASH = 3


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
        predicted_note_masks: Selected nonbinding owner predictions [B, P, H].
        predicted_note_kinds: PredictedNoteKind values for those predictions.
        observer_sees_trash: Visible foreign cards that are publicly dead.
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
    predicted_note_masks: jax.Array
    predicted_note_kinds: jax.Array
    observer_sees_trash: jax.Array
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


def _retained_predictions(state, observers):
    """Find each current original card's prediction only when inspecting it.

    Args:
        state: Original accepted clue records and current stable card IDs.
        observers: Actual observer seats for the inspected games.

    Returns:
        Retained prediction masks for current hands, shaped [B, P, H].
    """
    # Only a first positive side touch can store a prediction. Each observer
    # therefore has at most one nonzero entry for an original card.
    games = jnp.arange(observers.shape[0])
    masks = state.clues.predicted_touch_masks[games, observers]
    originals = state.clues.touched_card_ids
    admitted = state.clues.accepted[games, observers, :, None]
    present = admitted & (masks != 0) & (originals >= 0)
    indices = jnp.where(present, originals, hsm_types.MAX_CARDS)
    lookup = jnp.zeros((observers.shape[0], hsm_types.MAX_CARDS), jnp.uint32)
    lookup = lookup.at[games[:, None, None], indices].set(masks, mode="drop")

    # Empty records cannot overwrite a prediction, and replacement cards have
    # their own IDs. None of this display lookup enters factual preparation.
    cards = state.hand_card_ids
    predicted = lookup[games[:, None, None], jnp.maximum(cards, 0)]
    return jnp.where(cards >= 0, predicted, jnp.uint32(0))


def _predicted_notes(state, context, facts, roles, observed, note, trash, clued):
    """Project hypothetical owner notes beside the observer's visible truth.

    Args:
        state: Original records retaining separate nonbinding predictions.
        context: Shared observer scopes prepared by factual reasoning.
        facts: Existing compact owner facts from the truthful calculation.
        roles: Current diagnostic roles, including independent Finesse meanings.
        observed: Independently observed Finesse identities.
        note: Ordinary compact notes whose useful meanings keep precedence.
        trash: Publicly dead identities within each owner's Grounded knowledge.
        clued: Positive literal clue marks for the current original cards.

    Returns:
        Predicted identity words, note kinds and visible foreign-trash flags.
    """
    # Reuse the ordinary note categories without adding a permission or supplier.
    shape = facts.support_masks.shape
    predicted = _retained_predictions(state, context.observer_ids[:, 0])
    predicted &= facts.support_masks
    selected = _compact_notes(predicted, predicted, jnp.uint32(0), jnp.uint32(0),
                              trash, facts.duplicated_masks, clued)
    preferred = note & (facts.good_touch_masks | roles[..., 2] | observed)
    selected = jnp.where(preferred == 0, selected, jnp.uint32(0))
    useful = (selected & ~(trash | facts.duplicated_masks)) != 0
    duplicated = (selected & facts.duplicated_masks) != 0
    kind = jnp.where(useful, PredictedNoteKind.USEFUL,
                     jnp.where(duplicated, PredictedNoteKind.DUPLICATED,
                               PredictedNoteKind.TRASH))
    kind = jnp.where(selected != 0, kind, PredictedNoteKind.NONE).astype(jnp.uint8)

    # The observer can see another hand's dead card while predicting its owner
    # believes something else. Their own concealed cards never use this flag.
    observers = context.observer_ids[:, 0]
    ground = context.inputs.ground[jnp.arange(shape[0]), 0, observers].reshape(shape)
    dead = context.inputs.dead[:, 0, 0][:, None, None]
    visible = jnp.arange(shape[1])[None, :, None] != observers[:, None, None]
    sees_trash = visible & ((ground & dead) != 0)
    return selected, kind, sees_trash


def _completeness(state, context):
    """Keep operational failures visible on the fields they can invalidate.

    Args:
        state: Original tracker with explicit unresolved and capacity flags.
        context: Requested original observer contexts and numerical feasibility.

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
    return BoundaryCompleteness(notes, ready, cards, cards, cards, cards, complete)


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
    projection = knowledge.project_diagnostics(context, state.clues)
    roles, ready, pairs = _owner_rows(*projection, topology)
    facts = jax.tree.map(lambda value: value[games, actors], state.ready)
    dead = card_rules.dead_mask(authority)[:, None, None]
    playable = card_rules.playable_mask(authority)[:, None, None]
    roles, ready = role_projection.finish(roles, ready, facts.support_masks,
                                          facts.good_touch_masks, playable, dead)

    # Shared matching and supplier calculations already produced the cached
    # facts. No cohort or duplicate solver runs again for these display fields.
    observed = knowledge.observed_self(context, state.clues).masks
    observed = observed[:, 0].reshape(state.hand_card_ids.shape)
    trash = facts.grounded_masks & dead
    known = (facts.support_masks != 0)
    known &= (facts.support_masks & ~(trash | facts.duplicated_masks)) == 0
    cards = state.hand_card_ids
    clued = state.literal_positive[games[:, None, None], jnp.maximum(cards, 0)]
    clued &= cards >= 0
    note = _compact_notes(facts.support_masks, facts.good_touch_masks, roles[..., 2],
                           observed, trash, facts.duplicated_masks, clued)
    predicted, kinds, sees_trash = _predicted_notes(
        state, context, facts, roles, observed, note, trash, clued)
    notes = jnp.concatenate((facts.grounded_masks[..., None],
                              facts.good_touch_masks[..., None], roles,
                              trash[..., None], facts.duplicated_masks[..., None]), -1)
    required, prioritized = _responses(state, actors)
    return BoundaryDiagnostics(
        notes, ready, known, _paired_conditions(pairs, cards), observed, note,
        predicted, kinds, sees_trash,
        required, prioritized, state.early_game[games, actors],
        _completeness(state, context))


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

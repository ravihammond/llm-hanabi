# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Condition affected clue scopes while preserving original permission facts."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import authority as public_authority
from . import clue_sources, hsm_types, knowledge, literal, scope_records


class ConditionedSupport(NamedTuple):
    """Expose changed identities and original source facts without a new report."""

    support_masks: jax.Array
    supplier_readers: jax.Array | None
    original_supplier_readers: jax.Array | None
    original_required_masks: jax.Array
    feasible: jax.Array


class ScopeQueue(NamedTuple):
    """Index the changed SELF scope followed by affected foreign scopes."""

    games: jax.Array
    columns: jax.Array
    observers: jax.Array
    owners: jax.Array
    inputs: scope_records.ScopeInputs
    indices: jax.Array
    valid: jax.Array


def _literal_pairs(state, authority, clue, original):
    """Solve exactly the P literal hand pairs whose recipient evidence changed.

    Args:
        state: Original public card and literal registry.
        authority: Original physical authority; capacities are already masked.
        clue: Public positive and negative recipient clue geometry.
        original: Prepared original context with shared physical capacities.

    Returns:
        Updated literal frame results and the privately conditioned ledger.
    """
    # Every changed frame hides the recipient and one other seat. Public counts
    # remain unchanged, so their already prepared capacities are reusable.
    del authority
    batch, players, hand = state.hand_card_ids.shape
    games = jnp.arange(batch)[:, None]
    seats = jnp.arange(players)[None, :]
    first = jnp.broadcast_to(clue.recipient_card_ids[:, None], (batch, players, hand))
    second = jnp.where((seats != clue.target[:, None])[..., None], state.hand_card_ids, -1)
    cards = jnp.concatenate((first, second), axis=-1)
    valid = cards >= 0
    ledger = public_authority.condition_literals(state, clue)
    domains = ledger[games[..., None], jnp.maximum(cards, 0)]
    domains = jnp.where(valid, domains, jnp.uint32(0))
    capacity = original.physical.capacities[games, clue.target[:, None], seats]
    words, feasible = literal._solve_frames(domains, valid, capacity)

    # Store both orientations of the same solved pair without solving it twice.
    ground = original.physical.grounded_masks
    ground = ground.at[games, seats, clue.target[:, None]].set(words[..., :hand])
    other = jnp.where((seats == clue.target[:, None])[..., None],
                      words[..., :hand], words[..., hand:])
    ground = ground.at[games, clue.target[:, None], seats].set(other)
    _, lookup = literal._pair_geometry(players)
    pair_indices = lookup[clue.target[:, None], seats]
    all_feasible = original.physical.feasible.at[games, pair_indices].set(feasible)
    physical = original.physical._replace(
        grounded_masks=ground, observer_masks=ground.swapaxes(1, 2), feasible=all_feasible)
    return physical, ledger


def _actor_literal_pair(state, authority, clue, original):
    """Condition the one actor/recipient literal frame read by a candidate.

    Args:
        state: Current cards and literal evidence.
        authority: Public and masked physical frame inputs.
        clue: A legal candidate targeting someone other than the actor.
        original: One prepared actor observer with all modeled owners.

    Returns:
        Updated temporary physical words and candidate-only literal ledger.
    """
    # SELF and every other owner frame remain unchanged. Both concealed hand
    # halves of this one pair stay available to the recipient scope replay.
    ledger = public_authority.condition_literals(state, clue)
    pairs = jnp.stack((clue.target, original.observer_ids[:, 0]), -1)[:, None]
    domains, valid, _ = literal._frame_inputs(authority, state.hand_card_ids, ledger, pairs)
    games = jnp.arange(clue.target.shape[0])
    index = (games, jnp.zeros_like(games), clue.target)
    capacity = original.physical.capacities[index][:, None]
    words, feasible = literal._solve_frames(domains, valid, capacity)
    hand = state.hand_card_ids.shape[-1]
    physical = original.physical
    return physical._replace(
        grounded_masks=physical.grounded_masks.at[index].set(words[:, 0, :hand]),
        observer_masks=physical.observer_masks.at[index].set(words[:, 0, hand:]),
        feasible=physical.feasible.at[games, clue.target].set(feasible[:, 0])), ledger


def _queue(state, original, inputs, clue):
    """Name each affected scope once with the changed SELF scope first.

    Args:
        state: Original current-card geometry.
        original: Prepared original context for array dimensions.
        inputs: Immutable premises after literal-only conditioning.
        clue: Recipient seat per game.

    Returns:
        A fixed 2P-1 scope queue and its exact hidden-hand matching geometry.
    """
    # The recipient observer changes every owner frame. Every other observer
    # changes only the recipient frame; all remaining scopes stay read-only.
    batch, players, hand = state.hand_card_ids.shape
    order = (clue.target[:, None] + jnp.arange(players)) % players
    observers = jnp.concatenate((jnp.broadcast_to(clue.target[:, None], order.shape), order[:, 1:]), axis=1)
    owners = jnp.concatenate((order, jnp.broadcast_to(clue.target[:, None], (batch, players - 1))), axis=1)
    games = jnp.broadcast_to(jnp.arange(batch)[:, None], owners.shape)
    return _scope_queue(state, inputs, games, observers, observers, owners)


def _scope_queue(state, inputs, games, columns, observers, owners):
    """Align numerical columns with actual reader seats for changed jobs."""
    # Local observer columns may contain just the actor; owner IDs remain seats.
    hand = state.hand_card_ids.shape[-1]
    selected = knowledge.select_inputs(inputs, (games, columns, owners))
    first = owners[..., None] * hand + jnp.arange(hand)
    second = observers[..., None] * hand + jnp.arange(hand)
    indices = jnp.concatenate((first, second), axis=-1)
    valid = jnp.take_along_axis(selected.hidden, indices, axis=-1)
    valid = valid.at[..., hand:].set(valid[..., hand:] & (owners != observers)[..., None])
    return ScopeQueue(games, columns, observers, owners, selected, indices, valid)


def _actor_queue(state, original, inputs, clue):
    """Name only the recipient scope of one prepared actor per game."""
    # A legal clue never targets its giver, so this queue has no changed SELF.
    games = jnp.arange(clue.target.shape[0])[:, None]
    columns = jnp.zeros_like(games)
    return _scope_queue(state, inputs, games, columns, original.observer_ids,
                         clue.target[:, None])


def _slice_queue(queue, selection):
    """Select matching scope positions across all immutable queue premises.

    Args:
        queue: Affected scope queue with game and job axes.
        selection: Static slice selecting changed SELF or foreign scope jobs.

    Returns:
        Queue containing precisely those jobs in their original order.
    """
    # Every field keeps its trailing card, identity or dependency dimensions.
    return jax.tree.map(lambda value: value[:, selection], queue)


def _import_self(words, evidence, queue, own, own_evidence):
    """Meet the exact SELF stage into only the outer hidden hand.

    Args:
        words: Current foreign support [B, jobs, cards].
        evidence: Its original dependency words.
        queue: Foreign scope geometry.
        own: This stage's corresponding SELF support per foreign job.
        own_evidence: Dependencies from that same SELF stage.

    Returns:
        Narrowed support and the precisely imported evidence dependencies.
    """
    # The modeled owner's hand remains governed by its own numerical frame.
    outer = queue.inputs.hidden & ~queue.inputs.owned
    allowed = jnp.where(outer, own, jnp.uint32(hsm_types.FULL_IDENTITY_MASK))
    narrowed = words & allowed
    imported = jnp.where((narrowed != words)[..., None], own_evidence, 0)
    return narrowed, evidence | imported


def _advance(words, evidence, queue, bank):
    """Run the one shared local semantic producer over queued changed scopes.

    Args:
        words: Current queued support.
        evidence: Current queued dependency words.
        queue: Corresponding immutable scope inputs and record-reader indices.
        bank: Original accepted records, unchanged by the candidate clue.

    Returns:
        Updated support, evidence and pre-application source certificates.
    """
    # Group order and local rules are shared with ordinary boundary preparation.
    return knowledge.map_scopes(scope_records.advance, words, evidence,
                                 queue.inputs, bank, queue.games, queue.observers)


def _choose_self(changed, own, frozen):
    """Read changed SELF fields only for observers whose own clue frame changed.

    Args:
        changed: Boolean foreign-job mask [B, jobs].
        own: Changed SELF arrays with a singleton job dimension.
        frozen: Corresponding original SELF arrays for all foreign jobs.

    Returns:
        Aligned SELF record whose immutable field relationships are preserved.
    """
    # Support, dependency and source records share the same observer selection.
    def select(updated, previous):
        """Broadcast the observer choice across one field's trailing axes."""
        # Only the first two axes identify jobs; all others belong to the field.
        mask = changed.reshape(changed.shape + (1,) * (previous.ndim - 2))
        return jnp.where(mask, updated, previous)

    return jax.tree.map(select, own, frozen)


def _replay_stages(original, queue, bank):
    """Replay four stages using changed SELF or its frozen original counterpart.

    Args:
        original: Shared original scope bank and immutable SELF stage history.
        queue: Candidate's affected scopes, changed SELF first.
        bank: Unchanged original convention records.

    Returns:
        Queued support, proof and certificate pools after four exact stages.
    """
    # Start from the same unary premises as a full preparation, never its final
    # answer: adding four rounds to the final answer would change semantics.
    words = queue.inputs.raw & queue.inputs.ground
    evidence = queue.inputs.original_dependencies
    self_queue, foreign = _slice_queue(queue, slice(0, 1)), _slice_queue(queue, slice(1, None))
    changed = foreign.observers == self_queue.observers
    owned = original.inputs.owned[foreign.games, foreign.columns, foreign.observers]
    frozen_counts = knowledge.select_inputs(original.self_count_sources,
        (foreign.games, foreign.columns))
    changed_counts = knowledge.self_count_sources(self_queue.inputs)
    # Unchanged observers borrow their prepared ordinary evidence. Only the
    # changed SELF frame needs new counts; owned positions are fixed geometry.
    ordinary_sources = _choose_self(changed, changed_counts, frozen_counts)

    def stage(current, number):
        """Advance changed SELF before every affected foreign reader uses it."""
        previous, proof, sources = current
        own, own_proof, candidate = _advance(previous[:, :1], proof[:, :1], self_queue, bank)
        own_sources = clue_sources.choose(knowledge.select_inputs(sources, (slice(None), slice(0, 1))),
                                           candidate, require_same=False)
        frozen = original.self_support[number, foreign.games, foreign.columns]
        frozen_proof = original.self_dependencies[number, foreign.games, foreign.columns]
        inputs = jnp.where(changed[..., None], own, frozen)
        input_proof = jnp.where(changed[..., None, None], own_proof, frozen_proof)
        frozen_sources = knowledge.select_inputs(original.self_sources, (number, foreign.games, foreign.columns))
        inputs_sources = _choose_self(changed, own_sources, frozen_sources)
        previous_sources = knowledge.select_inputs(sources, (slice(None), slice(1, None)))
        words, evidence, foreign_sources = _advance_foreign(
            (previous[:, 1:], proof[:, 1:], previous_sources), foreign, bank,
            inputs, input_proof, inputs_sources, owned, ordinary_sources)
        sources = jax.tree.map(lambda left, right: jnp.concatenate((left, right), 1), own_sources, foreign_sources)
        return (jnp.concatenate((own, words), 1), jnp.concatenate((own_proof, evidence), 1), sources), None

    return jax.lax.scan(stage, (words, evidence, knowledge.empty_sources(words.shape)), jnp.arange(4))[0]


def _advance_foreign(current, queue, bank, own, own_proof, own_sources, owned,
                     ordinary_sources):
    """Replay one foreign phase using its exact original or changed SELF stage."""
    # Both actor-only and full-observer overlays call this same rule producer.
    words, evidence, sources = current
    sources = knowledge.import_self_sources(sources, own_sources, owned, ordinary_sources)
    words, evidence = _import_self(words, evidence, queue, own, own_proof)
    words, evidence, candidate = _advance(words, evidence, queue, bank)
    return words, evidence, clue_sources.choose(sources, candidate, require_same=False)


def _replay_actor(original, queue, bank):
    """Replay a candidate recipient using four immutable actor SELF stages."""
    # No new SELF inference is introduced by a clue to another player's hand.
    words = queue.inputs.raw & queue.inputs.ground
    proof = queue.inputs.original_dependencies
    owned = original.inputs.owned[queue.games, queue.columns, queue.observers]
    # The actor's SELF frame is unchanged by a clue to someone else's hand.
    # Every candidate reuses its original count evidence alongside stage facts.
    ordinary_sources = knowledge.select_inputs(original.self_count_sources,
        (queue.games, queue.columns))

    def stage(current, number):
        """Import this original stage before advancing the changed recipient."""
        # Certificate pools retain their original least-dependent proof lifetime.
        own = original.self_support[number, queue.games, queue.columns]
        evidence = original.self_dependencies[number, queue.games, queue.columns]
        sources = knowledge.select_inputs(original.self_sources,
            (number, queue.games, queue.columns))
        updated = _advance_foreign(current, queue, bank, own, evidence, sources,
                                    owned, ordinary_sources)
        return updated, None

    initial = words, proof, knowledge.empty_sources(words.shape)
    return jax.lax.scan(stage, initial, jnp.arange(4))[0]


def _match_final(original, queue, words, evidence):
    """Match changed SELF before affected foreign frames read final SELF masks.

    Args:
        original: Shared original final scopes.
        queue: Candidate affected-scope geometry.
        words: Candidate support after the fourth local stage.
        evidence: Candidate dependencies after that same stage.

    Returns:
        Exact final queued support, evidence and per-frame feasibility.
    """
    # The same final SELF barrier serves both unchanged and changed observers.
    own_queue, foreign = _slice_queue(queue, slice(0, 1)), _slice_queue(queue, slice(1, None))
    own, own_proof, own_feasible = knowledge._match_jobs(
        words[:, :1], evidence[:, :1], own_queue.indices, own_queue.valid, own_queue.inputs.capacity)
    frozen = original.support[foreign.games, foreign.columns, foreign.observers]
    frozen_proof = original.dependencies[foreign.games, foreign.columns, foreign.observers]
    changed = foreign.observers == own_queue.observers
    inputs = jnp.where(changed[..., None], own, frozen)
    input_proof = jnp.where(changed[..., None, None], own_proof, frozen_proof)
    words, evidence = _import_self(words[:, 1:], evidence[:, 1:], foreign, inputs, input_proof)
    words, evidence, feasible = knowledge._match_jobs(
        words, evidence, foreign.indices, foreign.valid, foreign.inputs.capacity)
    return (jnp.concatenate((own, words), 1), jnp.concatenate((own_proof, evidence), 1),
            jnp.concatenate((own_feasible, feasible), 1))


def _match_actor(original, queue, words, proof):
    """Match the changed recipient after reading the original final SELF."""
    # This is one graph: the actor SELF graph was already solved in preparation.
    index = (queue.games, queue.columns, queue.observers)
    words, proof = _import_self(words, proof, queue, original.support[index],
                                 original.dependencies[index])
    return knowledge._match_jobs(words, proof, queue.indices, queue.valid, queue.inputs.capacity)


def _condition_context(state, authority, clue, original, physical, ledger):
    """Overlay changed support and supplier certificates onto read-only originals.

    Args:
        state: Original tracker records.
        authority: Original physical authority.
        clue: Public recipient restrictions.
        original: Shared prepared original context.
        physical: Updated P affected ordinary literal frames.
        ledger: Privately narrowed literal registry.

    Returns:
        Temporary context with exactly the affected numerical scopes replaced.
    """
    # Existing unary evidence is intersected with literal information only.
    cards = state.hand_card_ids.reshape((state.hand_card_ids.shape[0], -1))
    allowed = ledger[jnp.arange(cards.shape[0])[:, None], jnp.maximum(cards, 0)]
    base = original.base._replace(raw=original.base.raw & allowed[:, None])
    ground = knowledge._scoped_ground(state, authority, physical, original.observer_ids)
    inputs = original.inputs._replace(raw=jnp.broadcast_to(base.raw[:, :, None], ground.shape), ground=ground)
    if original.observer_ids.shape[1] == 1:
        queue = _actor_queue(state, original, inputs, clue)
        words, evidence, sources = _replay_actor(original, queue, state.clues)
        words, evidence, feasible = _match_actor(original, queue, words, evidence)
    else:
        queue = _queue(state, original, inputs, clue)
        words, evidence, sources = _replay_stages(original, queue, state.clues)
        words, evidence, feasible = _match_final(original, queue, words, evidence)
    retained = base.retained[queue.games, queue.columns]
    words = jnp.where(retained[..., None], words, queue.inputs.raw & queue.inputs.ground)
    evidence = jnp.where(retained[..., None, None], evidence, queue.inputs.original_dependencies)
    feasible = jnp.where(retained, feasible, True)
    index = (queue.games, queue.columns, queue.owners)
    support = original.support.at[index].set(words)
    proof = original.dependencies.at[index].set(evidence)
    combined_sources = jax.tree.map(lambda old, new: old.at[index].set(new), original.sources, sources)
    all_feasible = jnp.where(base.retained[:, :, None], original.feasible, True).at[index].set(feasible)
    ordinary_feasible = jnp.all(physical.feasible, axis=-1)
    all_feasible &= ordinary_feasible[:, None, None]
    context = original._replace(physical=physical, base=base, inputs=inputs, support=support,
                                  dependencies=proof, sources=combined_sources, feasible=all_feasible)
    return knowledge.validate_context(context)


def condition_prepared(state, authority, clue, topology, original):
    """Condition a selected clue without rebuilding roles, readiness or duplicates.

    Args:
        state: Original ready state for compact selected-clue worker jobs.
        authority: Corresponding original physical authorities.
        clue: Public clue geometry for those jobs.
        topology: Fixed standard game dimensions.
        original: Shared canonical all-observer context or actor-only context;
            arbitrary observer subsets and reordered columns are unsupported.

    Returns:
        Conditioned support and original certificates. The actor-only profile
        omits reader masks because the giver always consumes owner support.
    """
    # One original context serves every observer of this selected public clue.
    if original.observer_ids.shape[1] == 1:
        physical, ledger = _actor_literal_pair(state, authority, clue, original)
    else:
        physical, ledger = _literal_pairs(state, authority, clue, original)
    conditioned = _condition_context(state, authority, clue, original, physical, ledger)
    # The sole observer is the giver in the actor profile. Its source reader
    # always uses owner support, so do not build two unused reader projections.
    readers = original_readers = None
    if original.observer_ids.shape[1] != 1:
        readers = knowledge.supplier_readers(conditioned)
        original_readers = knowledge.supplier_readers(original)
    return ConditionedSupport(
        knowledge._owner_hands(conditioned.support, topology.hand_size),
        readers, original_readers,
        state.ready.required_masks, conditioned.feasible)

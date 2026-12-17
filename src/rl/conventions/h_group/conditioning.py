# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Condition affected clue scopes while preserving original permission facts."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import authority as public_authority
from . import clue_sources, hsm_types, knowledge, literal, scope_records, scope_recovery
from . import receiver_projection


class ConditionedSupport(NamedTuple):
    """Expose changed identities and original source facts without a new report."""

    support_masks: jax.Array
    supplier_readers: jax.Array | None
    original_supplier_readers: jax.Array | None
    original_required_masks: jax.Array
    feasible: jax.Array
    simplified: jax.Array
    grounded_masks: jax.Array | None = None
    receiver: hsm_types.ReceiverOverlay | None = None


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
    first = jnp.broadcast_to(
        clue.recipient_card_ids[:, None], (batch, players, hand)
    )
    second = jnp.where(
        (seats != clue.target[:, None])[..., None], state.hand_card_ids, -1
    )
    cards = jnp.concatenate((first, second), axis=-1)
    valid = cards >= 0
    ledger = public_authority.condition_literals(state, clue)
    domains = ledger[games[..., None], jnp.maximum(cards, 0)]
    domains = jnp.where(valid, domains, jnp.uint32(0))
    capacity = original.physical.capacities[games, clue.target[:, None], seats]
    words, feasible = literal._solve_frames(domains, valid, capacity)

    # Store both orientations of the same solved pair without solving it twice.
    ground = original.physical.grounded_masks
    ground = ground.at[games, seats, clue.target[:, None]].set(
        words[..., :hand]
    )
    other = jnp.where(
        (seats == clue.target[:, None])[..., None],
        words[..., :hand],
        words[..., hand:],
    )
    ground = ground.at[games, clue.target[:, None], seats].set(other)
    _, lookup = literal._pair_geometry(players)
    pair_indices = lookup[clue.target[:, None], seats]
    all_feasible = original.physical.feasible.at[games, pair_indices].set(
        feasible
    )
    physical = original.physical._replace(
        grounded_masks=ground,
        observer_masks=ground.swapaxes(1, 2),
        feasible=all_feasible,
    )
    return physical, ledger


def _actor_pair_words(state, authority, clue, original):
    """Solve one recipient/actor pair without copying every original frame.

    Args:
        state: Tracker state containing current card IDs and original clue
            records.
        authority: Matching physical authority for the same games and boundary.
        clue: Public positive and negative restrictions for the candidate clue.
        original: Prepared original context and its four saved SELF stages.

    Returns:
        Both hidden-hand supports, their feasibility, and the literal ledger.
    """
    # SELF and every other owner frame remain unchanged. Both concealed hand
    # halves of this one pair stay available to the recipient scope replay.
    ledger = public_authority.condition_literals(state, clue)
    pairs = jnp.stack((clue.target, original.observer_ids[:, 0]), -1)[:, None]
    domains, valid, _ = literal._frame_inputs(
        authority, state.hand_card_ids, ledger, pairs
    )
    games = jnp.arange(clue.target.shape[0])
    index = (games, jnp.zeros_like(games), clue.target)
    capacity = original.physical.capacities[index][:, None]
    words, feasible = literal._solve_frames(domains, valid, capacity)
    return words, feasible, ledger


def _actor_literal_pair(state, authority, clue, original):
    """Overlay one conditioned pair for callers requiring a full context.

    Args:
        state: Tracker state containing current card IDs and original clue
            records.
        authority: Matching physical authority for the same games and boundary.
        clue: Public positive and negative restrictions for the candidate clue.
        original: Prepared original context and its four saved SELF stages.

    Returns:
        The original physical packet with one pair replaced, and its ledger.
    """
    # Some callers still need the full physical record. Replace only the
    # changed pair and leave every unrelated original frame intact.
    words, feasible, ledger = _actor_pair_words(
        state, authority, clue, original
    )
    games = jnp.arange(clue.target.shape[0])
    index = (games, jnp.zeros_like(games), clue.target)
    hand = state.hand_card_ids.shape[-1]
    physical = original.physical
    return (
        physical._replace(
            grounded_masks=physical.grounded_masks.at[index].set(
                words[:, 0, :hand]
            ),
            observer_masks=physical.observer_masks.at[index].set(
                words[:, 0, hand:]
            ),
            feasible=physical.feasible.at[games, clue.target].set(
                feasible[:, 0]
            ),
        ),
        ledger,
    )


def _compact_actor_queue(state, clue, original, pair, ledger):
    """Replace raw and grounded premises only inside the changed recipient.

    Args:
        state: Tracker state containing current card IDs and original clue
            records.
        clue: Public positive and negative restrictions for the candidate clue.
        original: Prepared original context and its four saved SELF stages.
        pair: Conditioned supports for the recipient and actor hidden hands.
        ledger: Original literal registry intersected with the candidate clue.

    Returns:
        One recipient scope with conditioned raw and grounded premises.
    """
    # The candidate changes one recipient view. Intersect its raw literals
    # and replace both hidden halves without copying every other scope.
    queue = _actor_queue(state, original, original.inputs, clue)
    inputs = queue.inputs
    allowed = ledger[queue.games[..., None], jnp.maximum(inputs.cards, 0)]
    games = queue.games[..., None]
    columns = jnp.zeros_like(games)
    ground = inputs.ground.at[games, columns, queue.indices].set(pair)
    return queue._replace(
        inputs=inputs._replace(raw=inputs.raw & allowed, ground=ground)
    )


def _actor_owner_output(
    state, original, queue, words, feasible, literal_feasible
):
    """Project one changed hand with the shared scope simplification policy.

    Args:
        state: Tracker state containing current card IDs and original clue
            records.
        original: Prepared original context and its four saved SELF stages.
        queue: Affected scopes with their original indices and matching
            premises.
        words: Current identity words in the declared scope or queue layout.
        feasible: Matching feasibility for the changed recipient scope.
        literal_feasible: Physical feasibility of its conditioned
            recipient/actor pair.

    Returns:
        Owner support, physical feasibility and temporary simplification flags.
    """
    # Begin with the changed recipient, then reapply the original whole-view
    # checks before returning only the owner hands callers consume.
    retained = original.base.retained
    words = jnp.where(
        retained[..., None], words, queue.inputs.raw & queue.inputs.ground
    )
    feasible = jnp.where(retained, feasible, True)
    index = (queue.games, queue.columns, queue.owners)

    # Replacing the recipient's answer cannot hide a failed physical frame
    # elsewhere in the original view.
    all_feasible = (
        jnp.where(retained[..., None], original.feasible, True)
        .at[index]
        .set(feasible)
    )
    ordinary = original.physical.feasible.at[queue.games, queue.owners].set(
        literal_feasible
    )
    all_feasible &= jnp.all(ordinary, -1)[:, None, None]

    # Every occupied card must keep a possible identity, including visible
    # cards outside the compact recipient workspace.
    occupied = original.inputs.cards >= 0
    consistent = jnp.all(~occupied | (original.support != 0), -1)
    changed_consistent = jnp.all((queue.inputs.cards < 0) | (words != 0), -1)
    consistent = consistent.at[index].set(changed_consistent)
    all_feasible &= ~retained[..., None] | consistent

    # Use the same SELF dependency closure as full-observer preparation. Its
    # physical baseline is already available, so no extra graph is needed.
    simplified = scope_recovery.decisions(
        original.simplified, ~all_feasible, jnp.all(ordinary, -1),
        original.observer_ids)

    # Publish only the hands callers consume after all scope gates agree.
    hand = state.hand_card_ids.shape[-1]
    output = knowledge._owner_hands(original.support, hand)
    changed = jnp.take_along_axis(words, queue.indices[..., :hand], -1)
    output = output.at[index].set(changed)
    ground = jnp.take_along_axis(queue.inputs.ground, queue.indices[..., :hand], -1)
    grounded = original.physical.grounded_masks.at[index].set(ground)
    output = jnp.where(simplified[..., None], grounded, output)
    feasible = all_feasible | simplified
    return jnp.where(feasible[..., None], output, 0), feasible, simplified


def _receiver_output(state, original, grounded):
    """Filter the existing overlay in the requested original observer profile.

    Args:
        state: Original ready facts, with a full or acting-observer overlay.
        original: Prepared context identifying the actual observer columns.
        grounded: Already-computed conditioned Grounded words for this profile.

    Returns:
        Filtered receiver words, or None for native callers without an overlay.
    """
    # Direct component callers may pass full ready facts to an actor-only
    # context. Select their actual observer before applying the same mask rule.
    receiver = state.ready.receiver
    if receiver is None:
        return None
    if receiver.focus_domains.shape[1] != grounded.shape[1]:
        games = jnp.arange(grounded.shape[0])[:, None]
        receiver = jax.tree.map(
            lambda value: value[games, original.observer_ids], receiver)
    return receiver_projection.condition(receiver, grounded)


def _condition_actor(state, authority, clue, original):
    """Replay one changed scope and return only the owner words callers read.

    Args:
        state: Tracker state containing current card IDs and original clue
            records.
        authority: Matching physical authority for the same games and boundary.
        clue: Public positive and negative restrictions for the candidate clue.
        original: Prepared original context and its four saved SELF stages.

    Returns:
        Consumed owner support and feasibility without unused reader arrays.
    """
    # Solve the changed physical pair, replay its four original stages, and
    # keep the final matching and failure gates before projecting the hand.
    pair, literal_feasible, ledger = _actor_pair_words(
        state, authority, clue, original
    )
    queue = _compact_actor_queue(state, clue, original, pair, ledger)
    imports = _foreign_imports(queue, original.inputs)
    words, proof, _, simplified = _replay_actor(original, queue, state.clues, imports)
    words, _, feasible = _match_actor(original, queue, words, proof, imports)
    support, feasible, simplified = _actor_owner_output(
        state, original, queue, words, feasible & ~simplified, literal_feasible
    )
    # The physical pair is already solved. Reuse its recipient half without
    # importing any later factual matching restrictions into receiver beliefs.
    hand = state.hand_card_ids.shape[-1]
    index = queue.games, queue.columns, queue.owners
    grounded = original.physical.grounded_masks.at[index].set(pair[..., :hand])
    return ConditionedSupport(
        support, None, None,
        scope_recovery.clear(state.ready.required_masks, simplified), feasible,
        simplified, grounded, _receiver_output(state, original, grounded)
    )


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
    observers = jnp.concatenate(
        (jnp.broadcast_to(clue.target[:, None], order.shape), order[:, 1:]),
        axis=1,
    )
    owners = jnp.concatenate(
        (order, jnp.broadcast_to(clue.target[:, None], (batch, players - 1))),
        axis=1,
    )
    games = jnp.broadcast_to(jnp.arange(batch)[:, None], owners.shape)
    return _scope_queue(state, inputs, games, observers, observers, owners)


def _scope_queue(state, inputs, games, columns, observers, owners):
    """Align numerical columns with actual reader seats for changed jobs.

    Args:
        state: Tracker state containing current card IDs and original clue
            records.
        inputs: Immutable card, literal, ownership, and capacity premises.
        games: Game indices aligned with the queued scopes.
        columns: Local observer-column indices, which may differ from actual
            seats.
        observers: Actual observer seats aligned with the queued scopes.
        owners: Actual modeled-owner seats for each queued scope.

    Returns:
        Aligned scope jobs with exact two-hand positions and validity flags.
    """
    # Local observer columns may contain just the actor; owner IDs remain seats.
    hand = state.hand_card_ids.shape[-1]
    selected = knowledge.select_inputs(inputs, (games, columns, owners))
    first = owners[..., None] * hand + jnp.arange(hand)
    second = observers[..., None] * hand + jnp.arange(hand)
    indices = jnp.concatenate((first, second), axis=-1)
    valid = jnp.take_along_axis(selected.hidden, indices, axis=-1)
    valid = valid.at[..., hand:].set(
        valid[..., hand:] & (owners != observers)[..., None]
    )
    return ScopeQueue(
        games, columns, observers, owners, selected, indices, valid
    )


def _actor_queue(state, original, inputs, clue):
    """Name only the recipient scope of one prepared actor per game.

    Args:
        state: Tracker state containing current card IDs and original clue
            records.
        original: Prepared original context and its four saved SELF stages.
        inputs: Immutable card, literal, ownership, and capacity premises.
        clue: Public positive and negative restrictions for the candidate clue.

    Returns:
        One changed recipient job for each original actor context.
    """
    # A legal clue never targets its giver, so this queue has no changed SELF.
    games = jnp.arange(clue.target.shape[0])[:, None]
    columns = jnp.zeros_like(games)
    return _scope_queue(
        state,
        inputs,
        games,
        columns,
        original.observer_ids,
        clue.target[:, None],
    )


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


def _foreign_imports(queue, inputs):
    """Align immutable SELF evidence with the changed foreign jobs.

    Args:
        queue: Conditioned recipient or affected foreign scopes.
        inputs: Current premises containing the observers' SELF frames.

    Returns:
        Donor exclusions for both staged deduction and final matching.
    """
    # Each job reads the observer's own view before hiding the recipient.
    ground = inputs.ground[queue.games, queue.columns, queue.observers]
    return knowledge.prepare_self_import(queue.inputs, ground)


def _advance(words, evidence, queue, bank, geometry=None):
    """Run the one shared local semantic producer over queued changed scopes.

    Args:
        words: Current queued support.
        evidence: Current queued dependency words.
        queue: Corresponding immutable scope inputs and record-reader indices.
        bank: Original accepted records, unchanged by the candidate clue.

        geometry: Optional prepared original-card positions and route metadata.

    Returns:
        Updated support, evidence and pre-application source certificates.
    """
    # Group order and local rules are shared with ordinary boundary preparation.
    return knowledge.map_scopes(
        scope_records.advance,
        words,
        evidence,
        queue.inputs,
        bank,
        queue.games,
        queue.observers,
        geometry,
    )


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
        """Broadcast the observer choice across one field's trailing axes.

        Args:
            updated: Changed SELF values with the singleton changed-job axis.
            previous: Original SELF values aligned with every affected foreign
                job.

        Returns:
            Changed or frozen SELF values aligned with the same observer jobs.
        """
        # Only the first two axes identify jobs; all others belong to the field.
        mask = changed.reshape(changed.shape + (1,) * (previous.ndim - 2))
        return jnp.where(mask, updated, previous)

    return jax.tree.map(select, own, frozen)


def _replay_stages(original, queue, bank, imports):
    """Replay four stages using changed SELF or its frozen original counterpart.

    Args:
        original: Shared original scope bank and immutable SELF stage history.
        queue: Candidate's affected scopes, changed SELF first.
        bank: Unchanged original convention records.
        imports: SELF import permissions for the foreign jobs.

    Returns:
        Support, proof, certificates and simplifications after four stages.
    """
    # Start from the same unary premises as a full preparation, never its final
    # answer: adding four rounds to the final answer would change semantics.
    words = queue.inputs.raw & queue.inputs.ground
    evidence = queue.inputs.original_dependencies
    self_queue, foreign = (_slice_queue(queue, slice(0, 1)),
                           _slice_queue(queue, slice(1, None)))
    changed = foreign.observers == self_queue.observers
    frozen_counts = knowledge.select_inputs(original.self_count_sources,
        (foreign.games, foreign.columns))
    changed_counts = knowledge.self_count_sources(self_queue.inputs)
    # Unchanged observers borrow their prepared ordinary evidence. Only the
    # changed SELF frame needs new counts; owned positions are fixed geometry.
    ordinary_sources = _choose_self(changed, changed_counts, frozen_counts)
    physical = jnp.all(original.physical.feasible, -1)

    def stage(current, number):
        """Advance changed SELF before every affected foreign reader uses it.

        Args:
            current: Queued support, dependencies, certificates and
                simplifications from the prior stage.
            number: Zero-based stage selecting the matching saved original SELF
                facts.

        Returns:
            Updated SELF and foreign carries, with no separate scan output.
        """
        # Advance changed SELF first. Each foreign reader then imports either
        # that result or its own original SELF result from this same stage.
        previous, proof, sources, simplified = current
        own, own_proof, candidate = _advance(
            previous[:, :1], proof[:, :1], self_queue, bank, original.geometry)
        own_sources = clue_sources.choose(
            knowledge.select_inputs(sources, (slice(None), slice(0, 1))),
            candidate, require_same=False)
        own, own_proof, own_sources, own_simplified = scope_recovery.stage(
            own, own_proof, own_sources, self_queue.inputs,
            simplified[:, :1], physical)
        inputs, input_proof = _choose_self(changed, (own, own_proof), (
            original.self_support[number, foreign.games, foreign.columns],
            original.self_dependencies[number, foreign.games, foreign.columns]))
        frozen_sources = knowledge.select_inputs(
            original.self_sources, (number, foreign.games, foreign.columns))
        inputs_sources = _choose_self(changed, own_sources, frozen_sources)
        previous_sources = knowledge.select_inputs(
            sources, (slice(None), slice(1, None)))
        foreign_simplified = simplified[:, 1:] | (changed & own_simplified)
        counts = scope_recovery.clear_sources(
            ordinary_sources, changed & own_simplified)
        words, evidence, foreign_sources, foreign_simplified = _advance_foreign(
            (previous[:, 1:], proof[:, 1:], previous_sources, foreign_simplified),
            foreign, bank, inputs, input_proof, inputs_sources, imports, counts, physical,
            original.geometry)
        sources = jax.tree.map(
            lambda left, right: jnp.concatenate((left, right), 1),
            own_sources, foreign_sources)
        return (jnp.concatenate((own, words), 1),
                jnp.concatenate((own_proof, evidence), 1), sources,
                jnp.concatenate((own_simplified, foreign_simplified), 1)), None

    simplified = original.simplified[queue.games, queue.columns, queue.owners]
    return jax.lax.scan(
        stage, (words, evidence, knowledge.empty_sources(words.shape), simplified),
        jnp.arange(4))[0]


def _advance_foreign(
    current,
    queue,
    bank,
    own,
    own_proof,
    own_sources,
    imports,
    ordinary_sources,
    physical,
    geometry=None,
):
    """Replay one foreign phase using its exact original or changed SELF stage.

    Args:
        current: Foreign support, dependencies, certificates and simplifications
            to advance.
        queue: Affected scopes with their original indices and matching
            premises.
        bank: Immutable original clue records for the current games.
        own: SELF support produced for the corresponding observer and stage.
        own_proof: Dependencies from the same SELF stage as its support.
        own_sources: Supplier certificates from the corresponding SELF stage.
        imports: SELF import permissions for this queue.
        ordinary_sources: Count-source certificates from immutable SELF
            premises.
        physical: Whether each game's original physical frames are possible.
        geometry: Optional prepared original-card positions and route metadata.

    Returns:
        Foreign support, dependencies, sources and simplifications for this stage.
    """
    # Both actor-only and full-observer overlays call this same rule producer.
    words, evidence, sources, simplified = current
    sources = knowledge.import_self_sources(
        sources, own_sources, imports.outer, ordinary_sources
    )
    words, evidence = knowledge.import_self(words, evidence, own, own_proof, imports)
    words, evidence, candidate = _advance(
        words, evidence, queue, bank, geometry
    )
    sources = clue_sources.choose(sources, candidate, require_same=False)
    return scope_recovery.stage(
        words, evidence, sources, queue.inputs, simplified, physical)


def _replay_actor(original, queue, bank, imports):
    """Replay a candidate recipient using four immutable actor SELF stages.

    Args:
        original: Prepared original context and its four saved SELF stages.
        queue: Affected scopes with their original indices and matching
            premises.
        bank: Immutable original clue records for the current games.
        imports: SELF import permissions for the recipient.

    Returns:
        Recipient support, dependencies, sources and simplifications after four stages.
    """
    # No new SELF inference is introduced by a clue to another player's hand.
    words = queue.inputs.raw & queue.inputs.ground
    proof = queue.inputs.original_dependencies
    # The actor's SELF frame is unchanged by a clue to someone else's hand.
    # Every candidate reuses its original count evidence alongside stage facts.
    ordinary_sources = knowledge.select_inputs(
        original.self_count_sources, (queue.games, queue.columns)
    )
    physical = jnp.all(original.physical.feasible, -1)

    def stage(current, number):
        """Import this original stage before advancing the changed recipient.

        Args:
            current: Recipient support, dependencies, sources and simplifications
                from the prior stage.
            number: Zero-based stage selecting the original actor SELF facts.

        Returns:
            Updated recipient carry, with no separate scan output.
        """
        # Certificate pools retain their original least-dependent proof
        # lifetime.
        own = original.self_support[number, queue.games, queue.columns]
        evidence = original.self_dependencies[
            number, queue.games, queue.columns
        ]
        sources = knowledge.select_inputs(
            original.self_sources, (number, queue.games, queue.columns)
        )
        updated = _advance_foreign(
            current,
            queue,
            bank,
            own,
            evidence,
            sources,
            imports,
            ordinary_sources,
            physical,
            original.geometry,
        )
        return updated, None

    simplified = original.simplified[queue.games, queue.columns, queue.owners]
    initial = words, proof, knowledge.empty_sources(words.shape), simplified
    return jax.lax.scan(stage, initial, jnp.arange(4))[0]


def _match_final(original, queue, words, evidence, simplified, imports):
    """Match changed SELF before affected foreign frames read final SELF masks.

    Args:
        original: Shared original final scopes.
        queue: Candidate affected-scope geometry.
        words: Candidate support after the fourth local stage.
        evidence: Candidate dependencies after that same stage.
        simplified: Scope decisions already made during candidate deduction.
        imports: Same SELF permissions used in the four deduction stages.

    Returns:
        Final queued support, evidence, feasibility and simplification decisions.
    """
    # The same final SELF barrier serves both unchanged and changed observers.
    own_queue, foreign = _slice_queue(queue, slice(0, 1)), _slice_queue(
        queue, slice(1, None)
    )
    own, own_proof, own_feasible = knowledge._match_jobs(
        words[:, :1],
        evidence[:, :1],
        own_queue.indices,
        own_queue.valid,
        own_queue.inputs.capacity,
    )
    physical = jnp.all(original.physical.feasible, -1)
    own, own_proof, _, own_simplified = scope_recovery.stage(
        own, own_proof, None, own_queue.inputs, simplified[:, :1], physical,
        ~own_feasible)
    frozen = original.support[foreign.games, foreign.columns, foreign.observers]
    frozen_proof = original.dependencies[
        foreign.games, foreign.columns, foreign.observers
    ]
    changed = foreign.observers == own_queue.observers
    foreign_simplified = simplified[:, 1:] | (changed & own_simplified)
    inputs = jnp.where(changed[..., None], own, frozen)
    input_proof = jnp.where(changed[..., None, None], own_proof, frozen_proof)
    words, evidence, _, foreign_simplified = scope_recovery.stage(
        words[:, 1:], evidence[:, 1:], None, foreign.inputs,
        foreign_simplified, physical)
    words, evidence = knowledge.import_self(words, evidence, inputs, input_proof, imports)
    words, evidence, feasible = knowledge._match_jobs(
        words, evidence, foreign.indices, foreign.valid, foreign.inputs.capacity
    )
    words, evidence, _, foreign_simplified = scope_recovery.stage(
        words, evidence, None, foreign.inputs, foreign_simplified, physical, ~feasible)
    return (
        jnp.concatenate((own, words), 1),
        jnp.concatenate((own_proof, evidence), 1),
        jnp.concatenate((own_feasible, feasible), 1),
        jnp.concatenate((own_simplified, foreign_simplified), 1),
    )


def _match_actor(original, queue, words, proof, imports):
    """Match the changed recipient after reading the original final SELF.

    Args:
        original: Prepared original context and its four saved SELF stages.
        queue: Affected scopes with their original indices and matching
            premises.
        words: Current identity words in the declared scope or queue layout.
        proof: Original-card dependencies behind the current support words.
        imports: Same SELF permissions used in the four deduction stages.

    Returns:
        Matched recipient support, dependencies, and feasibility.
    """
    # This is one graph: the actor SELF graph was already solved in preparation.
    index = (queue.games, queue.columns, queue.observers)
    words, proof = knowledge.import_self(
        words, proof, original.support[index], original.dependencies[index], imports)
    return knowledge._match_jobs(
        words, proof, queue.indices, queue.valid, queue.inputs.capacity
    )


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
    ground = knowledge._scoped_ground(
        state, authority, physical, original.observer_ids)
    inputs = original.inputs._replace(
        raw=jnp.broadcast_to(base.raw[:, :, None], ground.shape), ground=ground)
    if original.observer_ids.shape[1] == 1:
        queue = _actor_queue(state, original, inputs, clue)
        imports = _foreign_imports(queue, inputs)
        words, evidence, sources, simplified = _replay_actor(original, queue, state.clues, imports)
        words, evidence, feasible = _match_actor(
            original, queue, words, evidence, imports)
    else:
        queue = _queue(state, original, inputs, clue)
        imports = _foreign_imports(_slice_queue(queue, slice(1, None)), inputs)
        words, evidence, sources, simplified = _replay_stages(original, queue, state.clues, imports)
        words, evidence, feasible, simplified = _match_final(
            original, queue, words, evidence, simplified, imports)
    retained = base.retained[queue.games, queue.columns]
    words = jnp.where(
        retained[..., None], words, queue.inputs.raw & queue.inputs.ground)
    evidence = jnp.where(
        retained[..., None, None], evidence, queue.inputs.original_dependencies)
    feasible = jnp.where(retained, feasible, True)
    index = (queue.games, queue.columns, queue.owners)
    support = original.support.at[index].set(words)
    proof = original.dependencies.at[index].set(evidence)
    combined_sources = jax.tree.map(
        lambda old, new: old.at[index].set(new), original.sources, sources)
    all_feasible = jnp.where(
        base.retained[:, :, None], original.feasible, True
    ).at[index].set(feasible)
    ordinary_feasible = jnp.all(physical.feasible, axis=-1)
    all_feasible &= ordinary_feasible[:, None, None]
    context = original._replace(
        physical=physical, base=base, inputs=inputs, support=support,
        dependencies=proof, sources=combined_sources, feasible=all_feasible,
        simplified=original.simplified.at[index].set(simplified))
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
        return _condition_actor(state, authority, clue, original)
    else:
        physical, ledger = _literal_pairs(state, authority, clue, original)
    conditioned = _condition_context(
        state, authority, clue, original, physical, ledger
    )
    # The sole observer is the giver in the actor profile. Its source reader
    # always uses owner support, so do not build two unused reader projections.
    readers = original_readers = None
    if original.observer_ids.shape[1] != 1:
        readers = knowledge.supplier_readers(conditioned)
        original_readers = knowledge.supplier_readers(original)
    return ConditionedSupport(
        knowledge._owner_hands(conditioned.support, topology.hand_size),
        readers,
        original_readers,
        scope_recovery.clear(state.ready.required_masks, conditioned.simplified),
        conditioned.feasible,
        conditioned.simplified,
        physical.grounded_masks,
        _receiver_output(state, original, physical.grounded_masks),
    )

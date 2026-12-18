# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Condition affected clue scopes while preserving original permission facts."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import authority as public_authority
from . import clue_sources, hsm_types, knowledge, literal, scope_records, scope_recovery
from . import preview_history, receiver_projection, storage, support_rules, workers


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
    recipient_readers: jax.Array | None = None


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
    batch, players, hand = state.hand_card_ids.shape
    ledger = public_authority.condition_literals(state, clue)
    if workers.parallel_tiles() and (players, hand) == (5, 4):
        from . import literal_kernel
        physical = original.physical
        condition = (physical.grounded_masks, physical.feasible,
                     physical.capacities, clue.target)
        return literal_kernel.prepare(
            authority, state.hand_card_ids, ledger, condition=condition), ledger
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
    cards = (state.hand_card_ids[:, None] if original.concealed is not None
             else original.inputs.cards)
    occupied = cards >= 0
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


def _actor_stages(state, authority, clue, original):
    """Condition a recipient in separate stages for ordinary observer layouts.

    Args:
        state: Original tracker and clue history.
        authority: Public physical game before the proposed clue.
        clue: One clue per actor.
        original: Original observer support and donor facts.

    Returns:
        The recipient queue, hand support, feasibility, withdrawals and pair.
    """
    # Only the proposed clue's physical pair changes. Use those cards for
    # all four rounds, then check the narrowed hand before projecting it.
    pair, literal_feasible, ledger = _actor_pair_words(state, authority, clue, original)
    queue = _compact_actor_queue(state, clue, original, pair, ledger)
    imports = _foreign_imports(queue, original.inputs)
    words, proof, _, simplified = _replay_stages(
        original, queue, state.clues, imports, support_only=True, active=clue.active)
    words, _, feasible = _match_actor(original, queue, words, proof, imports)
    support, feasible, simplified = _actor_owner_output(
        state, original, queue, words, feasible & ~simplified, literal_feasible)
    return queue, support, feasible, simplified, pair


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
    if original.concealed is not None and isinstance(state.clues, storage.History):
        from . import witness_kernel
        queue = _actor_queue(state, original, original.inputs, clue)
        support, feasible, simplified, pair = witness_kernel.evaluate_actor(state, original, clue, queue)
    else:
        queue, support, feasible, simplified, pair = _actor_stages(
            state, authority, clue, original)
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
    """Select matching scope positions across aligned premises or results.

    Args:
        queue: Queue or deduction results with game and job axes.
        selection: Static slice selecting changed SELF or foreign scope jobs.

    Returns:
        Aligned fields containing precisely those jobs in their original order.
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


def _count(incoming, inputs):
    """Separate the first two sweeps so identical history reads can be reused.

    Args:
        incoming: Words, proof, certificates and flags after each SELF import.
        inputs: Immutable card, physical and convention premises.

    Returns:
        The same stage after the two initial sweeps on the GPU.
    """
    # Keep the bounded CPU path intact. Every GPU job runs these same rules
    # once before deciding whether it needs the expensive historical walk.
    if not workers.parallel_tiles():
        return incoming
    count = jax.vmap(jax.vmap(support_rules.advance))
    words, proof = count(*incoming[:2], inputs.strong, inputs.hidden,
                         inputs.capacity, inputs.dead, inputs.bits)
    return words, proof, *incoming[2:]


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
    # GPU jobs already performed their ordinary sweeps before comparing stages.
    operation = (scope_records.advance_counted if workers.parallel_tiles()
                 else scope_records.advance)
    return knowledge.map_scopes(
        operation,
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


def _join_stages(own, foreign):
    """Put the changed SELF row before the aligned foreign rows."""
    # Every source field stays beside the support and proof it belongs to.
    return jax.tree.map(lambda a, b: jnp.concatenate((a, b), 1), own, foreign)


def _foreign_stage(original, current, foreign, imports, counts, changed, number):
    """Import this stage's SELF evidence into its exact foreign readers.

    Args:
        original: Unchanged pre-clue frames and four SELF snapshots.
        current: State before this foreign deduction, with changed SELF ahead.
        foreign: All affected foreign scopes in their original order.
        imports: Original per-owner donor exclusions.
        counts: Shared ordinary source proofs, when readers need certificates.
        changed: Readers of changed SELF, or None for the giver-only profile.
        number: Which of the four original snapshots these readers need.

    Returns:
        Input words, dependencies, sources and recovery flags for this round.
    """
    # A clue changes only its recipient's SELF frame. Each other observer
    # borrows the matching snapshot from the original preparation.
    saved = (original.self_support, original.self_dependencies)
    if counts is not None:
        saved += (original.self_sources,)
    donor = knowledge.select_inputs(saved, (number, foreign.games, foreign.columns))
    if donor[0].shape[-1] == 4:
        # Only the four concealed positions can receive this donor.
        slots = jnp.arange(20) % 4
        donor = jax.tree.map(lambda field: field[:, :, slots], donor)
    if changed is not None:
        own = _slice_queue(current, slice(0, 1))
        donor = _choose_self(changed, own[:3], donor)
        current = _slice_queue(current, slice(1, None))
        withdrawn = changed & own[3]
        counts = scope_recovery.clear_sources(counts, withdrawn)

    # Only a full reader publishes a cross-stage source packet. Compact
    # availability still uses every local certificate inside the deduction.
    words, proof, sources, simplified = current
    words, proof = knowledge.import_self(words, proof, donor[0], donor[1], imports)
    if counts is not None:
        sources = knowledge.import_self_sources(sources, donor[2], imports.outer, counts)
    if changed is not None:
        simplified |= withdrawn
    return words, proof, sources, simplified


def _deduce(incoming, queue, bank, original):
    """Run one shared deduction for independent SELF and foreign scopes.

    Args:
        incoming: Immutable inputs after importing the appropriate SELF stage.
        queue: Observer and owner coordinates aligned with the inputs.
        bank: Original records eligible for this calculation.
        original: Prepared original geometry and physical feasibility.

    Returns:
        Updated support, evidence, optional source packets and recovery flags.
    """
    # Each reader keeps its own prior certificate on a tie. Recovery uses the
    # ordinary physical gate even when a newly conditioned scope fails.
    words, proof, sources, simplified = incoming
    words, proof, candidate = _advance(words, proof, queue, bank, original.geometry)
    if sources is not None:
        sources = clue_sources.choose(sources, candidate, require_same=False)
    physical = jnp.all(original.physical.feasible, -1)
    return scope_recovery.stage(
        words, proof, sources, queue.inputs, simplified, physical)


def _repeat_stage(previous, current, incoming, queue, bank, original, first=False):
    """Reuse each local deduction whose imported premises are unchanged.

    Args:
        previous: Words at the start of the preceding history walk.
        current: Its exact outputs, including prior simplification decisions.
        incoming: The new stage's inputs after all SELF imports.
        queue: Original game and observer positions for these rows.
        bank: Original records shared across all these stages.
        original: Original pre-clue context and immutable numerical premises.
        first: Whether foreign readers have yet to receive their first result.

    Returns:
        Results aligned with the original queued scopes.
    """
    # A shared actor queue addresses the original clue ledger by game. Its
    # numerical premises stay in candidate order even on the ordinary path.
    if isinstance(bank, storage.History):
        queue = queue._replace(games=bank.rows[queue.games])
        bank = bank.original

    # The previous walk, new SELF import and new count sweeps only remove
    # identities. Each writes proof solely on a loss. Equal words therefore
    # identify the same historical input even after a productive first count.
    if not workers.parallel_tiles():
        return _deduce(incoming, queue, bank, original)
    changed = jnp.any(previous != incoming[0], -1)
    # A fresh withdrawal still triggers recovery. After that every round
    # restores precisely the same Grounded words and empty evidence.
    active = first | (~current[3] & (changed | incoming[3]))
    if incoming[2] is None:
        # Without retained evidence the compact output always selects raw
        # Grounded words and physical feasibility, regardless of the replay.
        active &= original.base.retained
    else:
        # A local deduction reads words and proofs. Its certificate already
        # competed with this pool on the previous pass, so offering it again
        # cannot beat the current winner. Keep any cheaper new SELF import.
        sources = scope_recovery.clear_sources(incoming[2], current[3])
        current = current[:2] + (sources, current[3])

    def advance():
        """Keep each observer's records if any of its owners needs them."""
        # Several affected owners may read the same observer. Their records
        # stay available until the last reader can reuse its previous result.
        counts = jnp.zeros(bank.accepted.shape[:2], jnp.int32)
        counts = counts.at[queue.games, queue.observers].add(active.astype(jnp.int32))
        records = bank.replace(accepted=bank.accepted & (counts[..., None] != 0))
        updated = _deduce(incoming, queue, records, original)
        return workers.select_lanes(active, updated, current)

    return jax.lax.cond(jnp.any(active), advance, lambda: current)


def _replay_stages(original, queue, bank, imports, *, support_only=False, active=None):
    """Replay all four original rounds with independent scopes side by side.

    Args:
        original: Shared original context and its frozen SELF results.
        queue: Affected scopes, with the recipient's SELF first when present.
        bank: Original clue records, unchanged by this question.
        imports: SELF permissions for the foreign scopes.
        support_only: Whether the actor consumes support without source packets.
        active: Which clue questions need a result from the packed GPU path.

    Returns:
        Support, proof, optional source packets and four-round recovery flags.
    """
    # Always begin with unary premises. Only a full-observer clue changes
    # a SELF scope, and that scope never depends on a foreign result.
    full = original.observer_ids.shape[1] != 1
    if (support_only and not full and isinstance(bank, storage.History)
            and queue.inputs.raw.shape[1:] == (1, 20)
            and knowledge.packed_rounds(bank.original, original.geometry)):
        from . import round_kernel
        return round_kernel.actor(original, queue, bank, imports, active)

    foreign = _slice_queue(queue, slice(1, None)) if full else queue
    words = queue.inputs.raw & queue.inputs.ground
    simplified = original.simplified[queue.games, queue.columns, queue.owners]
    sources = None if support_only else knowledge.empty_sources(words.shape)
    initial = words, queue.inputs.original_dependencies, sources, simplified
    started, changed, counts = initial, None, None
    if not support_only:
        counts = knowledge.select_inputs(
            original.self_count_sources, (foreign.games, foreign.columns))
    if full:
        # Give SELF a one-round lead. Each subsequent SELF step can now run
        # beside the owners reading its previous, already frozen result.
        own = _slice_queue(queue, slice(0, 1))
        changed = foreign.observers == own.observers
        counts = _choose_self(changed, knowledge.self_count_sources(own.inputs), counts)
        counted = _count(_slice_queue(initial, slice(0, 1)), own.inputs)
        first = _deduce(counted, own, bank, original)
        words = _join_stages(counted[0], words[:, 1:])
        started = _join_stages(first, _slice_queue(initial, slice(1, None)))

    def stage(carry, number):
        """Advance one foreign round alongside the next SELF round."""
        # Save the imported inputs so the next round can recognize an exact
        # repeat even when an unrelated observer has received new evidence.
        current, previous = carry
        incoming = _foreign_stage(original, current, foreign, imports, counts, changed, number)
        if full:
            incoming = _join_stages(_slice_queue(current, slice(0, 1)), incoming)
        # Only foreign readers need their first unconditional deduction.
        # SELF has already completed one step ahead of these owners.
        first = number == 0
        if full:
            first &= queue.observers != queue.owners
        counted = _count(incoming, queue.inputs)
        updated = _repeat_stage(previous, current, counted, queue, bank, original, first)
        return (updated, counted[0]), None

    (current, previous), _ = jax.lax.scan(
        stage, (started, words), jnp.arange(3 if full else 4))
    if not full:
        return current

    # SELF has finished its fourth step. Only the foreign readers remain.
    incoming = _foreign_stage(original, current, foreign, imports, counts, changed, 3)
    counted = _count(incoming, foreign.inputs)
    last = _repeat_stage(previous[:, 1:], _slice_queue(current, slice(1, None)),
                         counted, foreign, bank, original)
    return _join_stages(_slice_queue(current, slice(0, 1)), last)


def _self_donor(original, queue):
    """Read a previous SELF hand at the positions allowed by the import mask.

    Args:
        original: Committed pre-clue premises and matched SELF results.
        queue: Readers receiving this hand.

    Returns:
        Matched domains and proofs aligned with the twenty physical slots.
    """
    # The outer mask of import_self constrains writes to one hidden hand.
    index = queue.games, queue.columns, queue.observers
    words, proofs = original.support[index], original.dependencies[index]
    if original.concealed is not None:
        slots = jnp.arange(20) % 4
        return words[..., slots], proofs[..., slots, :]
    return words, proofs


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
    if workers.parallel_tiles() and words.shape[1:] == (9, 20):
        from . import semantic_kernel
        return semantic_kernel.condition(original, queue, words, evidence, simplified, imports)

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
    frozen, frozen_proof = _self_donor(original, foreign)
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
    frozen, frozen_proof = _self_donor(original, queue)
    words, proof = knowledge.import_self(words, proof, frozen, frozen_proof, imports)
    return knowledge._match_jobs(
        words, proof, queue.indices, queue.valid, queue.inputs.capacity
    )


def _giver_words(original, giver):
    """Prepare only the original observer views the giver can actually use.

    Args:
        original: Original support, permissions and evidence.
        giver: Physical seats acting on this clue.

    Returns:
        Original giver-scoped supplier domains for each observer.
    """
    # No recipient Save rule needs another original observer-owner frame.
    games, columns = jnp.indices(original.observer_ids.shape)
    key = games, columns, giver[:, None]
    inputs = knowledge.select_inputs(original.inputs, key)
    sources = knowledge.select_inputs(original.sources, key)
    words = jnp.where(original.base.retained[..., None], original.support[key],
                      inputs.raw & inputs.ground)
    return knowledge.supplier_words(inputs, sources, words)


def _changed_readers(original, clue, queue, words, sources, simplified, invalid):
    """Read target and giver supplier domains straight from the nine jobs.

    Args:
        original: Prepared scopes before this hypothetical clue.
        clue: Giver and target coordinates.
        queue: Changed SELF followed by both directions of four other pairs.
        words: Matched and literal-only support for each job.
        sources: Independent certificates in matching job order.
        simplified: Completed withdrawals in observer and owner order.
        invalid: Scopes with no legal physical interpretation.

    Returns:
        Updated giver, original giver and updated recipient supplier hands.
    """
    # Recovering one scope discards its source restrictions and keeps only
    # Grounded. A reader with no history also keeps its literal restrictions.
    key = queue.games, queue.columns, queue.owners
    retained = original.base.retained[queue.games, queue.columns]
    grounded = jnp.where(retained[..., None], queue.inputs.ground, words)
    permitted = knowledge.supplier_words(queue.inputs, sources, words)
    active = jnp.where(simplified[key][..., None], grounded, permitted)
    active = scope_recovery.clear(active, invalid[key])
    games, observers = jnp.indices(original.observer_ids.shape)
    target, giver = clue.target, clue.giver
    players = observers.shape[1]
    distance = (observers - target[:, None]) % players
    rows = jnp.where(distance == 0, 0, players - 1 + distance)
    recipient = active[games, rows]

    # Only the recipient's perspective changes in the giver's frame.
    positions = (giver - target) % players
    changed = active[jnp.arange(giver.size), positions]
    shape = (*observers.shape, players, -1)
    if original.concealed is not None:
        prior, _ = preview_history.giver_evidence(original, giver)
        slots = target[:, None] * 4 + jnp.arange(4)
        changed = jnp.take_along_axis(changed, slots, -1)
    else:
        prior = _giver_words(original, giver).reshape(shape)
        changed = changed.reshape((giver.size, players, -1))
    same = observers == target[:, None]
    after = jnp.where(same.reshape(same.shape + (1,) * (prior.ndim - 2)), changed[:, None], prior)
    after = scope_recovery.clear(after, invalid[games, observers, giver[:, None]])
    return after, prior, recipient.reshape(shape)


def _changed_support(state, clue, original, queue, physical, words, sources,
                     feasible, simplified):
    """Finish changed owner hands without expanding proof and source tensors.

    Args:
        state: Original tracker before public learning.
        clue: Selected candidate clue.
        original: Original scopes and their completed withdrawals.
        queue: Changed reader jobs in both observer directions.
        physical: Literal physical results including the recipient.
        words: Final matched or literal-only support in queue order.
        sources: Independent certificates in the same order.
        feasible: Matched scope feasibility by observer and owner.
        simplified: Withdrawals during the changed jobs.

    Returns:
        Conditioned support and only the two required supplier perspectives.
    """
    # Unchanged scopes already passed validation. Recheck every occupied
    # card of each changed job and apply the original SELF withdrawal rule.
    key = queue.games, queue.columns, queue.owners
    retained = original.base.retained[..., None]
    valid = jnp.all(physical.feasible, -1)
    previous = original.simplified.at[key].set(simplified)
    consistent = jnp.all((queue.inputs.cards < 0) | (words != 0), axis=-1)
    failures = (~feasible).at[key].set(~feasible[key] | ~consistent)
    simplified = scope_recovery.decisions(
        previous, failures & retained, valid, original.observer_ids)
    invalid = (~valid[:, None, None]) & jnp.broadcast_to(retained, feasible.shape)
    feasible = (feasible | simplified) & valid[:, None, None]

    # The output boundary retains only the owner's four slots in each scope.
    hand = state.hand_card_ids.shape[-1]
    owner = jnp.take_along_axis(words, queue.indices[..., :hand], axis=-1)
    support = knowledge._owner_hands(original.support, hand).at[key].set(owner)
    support = jnp.where(simplified[..., None], physical.grounded_masks, support)
    support = scope_recovery.clear(support, invalid)
    after, prior, recipient = _changed_readers(
        original, clue, queue, words, sources, simplified, invalid)
    return ConditionedSupport(
        support, after, prior, scope_recovery.clear(state.ready.required_masks, simplified),
        feasible, simplified, physical.grounded_masks,
        _receiver_output(state, original, physical.grounded_masks), recipient)


def _condition_stages(original, queue, bank, inputs, active):
    """Align each changing reader with its immutable import permissions.

    Args:
        original: Pre-clue evidence and solved SELF views.
        queue: Affected observer and owner pairs, recipient SELF first.
        bank: Original clue histories.
        inputs: Updated physical and unary evidence.
        active: Games with a pending clue.

    Returns:
        Updated support, proofs, sources, withdrawal and donor permissions.
    """
    # The packed SELF pass prepares both directions of the four questions.
    # Other layouts keep the same grants in their full numerical card order.
    if (queue.inputs.raw.shape[1:] == (9, 20)
            and knowledge.packed_rounds(bank, original.geometry)):
        from . import round_kernel
        return round_kernel.condition(original, queue, bank, active)

    imports = _foreign_imports(_slice_queue(queue, slice(1, None)), inputs)
    results = _replay_stages(original, queue, bank, imports, active=active)
    return (*results, imports)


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
        words, evidence, sources, simplified = _replay_stages(
            original, queue, state.clues, imports)
        words, evidence, feasible = _match_actor(
            original, queue, words, evidence, imports)
    else:
        queue = _queue(state, original, inputs, clue)
        words, evidence, sources, simplified, imports = _condition_stages(
            original, queue, state.clues, inputs, clue.active)
        words, evidence, feasible, simplified = _match_final(
            original, queue, words, evidence, simplified, imports)
        if (original.concealed is not None and state.ready.receiver is not None
                and knowledge.packed_rounds(state.clues, original.geometry)):
            from . import conditioned_kernel
            result = conditioned_kernel.publish(
                state, clue, original, physical, queue, words, sources, feasible, simplified)
            grounded = physical.grounded_masks
            receiver = _receiver_output(state, original, grounded)
            return ConditionedSupport(*result[:6], grounded, receiver, result[6])
    answer = words, evidence, sources, feasible, simplified
    return _complete_answer(state, clue, original, physical, base, inputs, queue, answer)


def _complete_answer(state, clue, original, physical, base, inputs, queue, answer):
    """Restore changed jobs when all owner and supplier columns are materialized.

    Args:
        state: Original tracker and ready permissions.
        clue: Public clue and recipient.
        original: Complete prepared evidence.
        physical: Changed literal hand pairs.
        base: Observer evidence narrowed by the clue.
        inputs: Corresponding physical and numerical premises.
        queue: Changed observer and owner jobs.
        answer: Matched support, evidence, sources and status flags.

    Returns:
        Validated complete context or the requested owner hand projections.
    """
    # Literal-only scopes keep their original evidence and cannot fail a
    # semantic claim, even if the speculative numerical pass failed.
    words, evidence, sources, feasible, simplified = answer
    retained = base.retained[queue.games, queue.columns]
    words = jnp.where(
        retained[..., None], words, queue.inputs.raw & queue.inputs.ground)
    evidence = jnp.where(
        retained[..., None, None], evidence, queue.inputs.original_dependencies)
    feasible = jnp.where(retained, feasible, True)
    index = (queue.games, queue.columns, queue.owners)
    all_feasible = jnp.where(
        base.retained[:, :, None], original.feasible, True
    ).at[index].set(feasible)
    ordinary_feasible = jnp.all(physical.feasible, axis=-1)
    all_feasible &= ordinary_feasible[:, None, None]
    if (storage.packed(state.clues) and state.ready.receiver is not None
            and original.observer_ids.shape[1] == 5):
        return _changed_support(state, clue, original, queue, physical, words,
                                sources, all_feasible, simplified)
    support = original.support.at[index].set(words)
    proof = original.dependencies.at[index].set(evidence)
    combined_sources = jax.tree.map(
        lambda old, new: old.at[index].set(new), original.sources, sources)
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
    if isinstance(conditioned, ConditionedSupport):
        return conditioned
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

"""Run homogeneous convention questions in bounded parallel worker tiles."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import pallas_backend
from . import action_diagnostics, authority, card_rules, clue_rules, discard_rules, hsm_types, prospective
from . import preview_history, storage, work_counts, workers


def _gather_games(tree, indices):
    """Gather only the games needed by one worker tile.

    Args:
        tree: Batched immutable state or authority arrays.
        indices: Valid game indices for this tile, including harmless padding.

    Returns:
        The same record shape with a bounded worker axis in place of games.
    """
    # Gathering happens inside the tile loop, so whole batches are never copied
    # once per requested calculation.
    def gather(array):
        """Read this tile's rows from one batched field."""
        # Every numerical field shares the leading game coordinate.
        return array[indices]

    return jax.tree.map(gather, tree)


def _active_history(state, enabled):
    """Limit chronological clue walks to games still asking a question.

    Args:
        state: Original immutable tracker rows for this question.
        enabled: Games whose answers will be used in this wave.

    Returns:
        A temporary view with empty clue histories for inactive games.
    """
    # A vectorized loop waits for its longest history. An idle game can have
    # many more records than any of the games still asking about a clue.
    counts = jnp.where(enabled, state.clues.count, 0)
    return state.replace(clues=state.clues.replace(count=counts))


def _store_answers(answers, indices, tile_answers):
    """Restore compact worker answers to their original game positions.

    Args:
        answers: Result record with one row per original game.
        indices: Original game indices; padded entries equal the batch length.
        tile_answers: Completed bounded worker result record.

    Returns:
        The result record with real jobs stored and padded writes dropped.
    """
    # A padded destination lies outside the result instead of aliasing game zero.
    def store(array, updates):
        """Scatter one field while dropping every padded destination."""
        # Each real game occurs once in this selected-question queue.
        return array.at[indices].set(updates, mode="drop")

    return jax.tree.map(store, answers, tile_answers)


def _parallel_queue(batch):
    """Choose the full game axis for large GPU question queues."""
    # Small queues already fit inside the original bounded workspace.
    return batch > 128 and workers.parallel_tiles()


def _run_queue(active, width, initial, evaluate, record_work):
    """Schedule one independent question per eligible game.

    Args:
        active: Mask of games needing this calculation.
        width: Number of games sharing one CPU workspace.
        initial: Unchanged answers for games with no question.
        evaluate: Shared calculation accepting game indices and an active mask.
        record_work: Whether to retain the existing profiler counters.

    Returns:
        Answers and optional work counts in original game order.
    """
    # On GPU preserve the game axis directly. A scalar condition avoids the
    # entire calculation when no game needs it, including late-game discards.
    batch = active.size
    work = work_counts.empty(batch) if record_work else None
    if _parallel_queue(batch):
        def run_all():
            """Use the original contiguous bank without gathering or scattering."""
            # Inactive rows can do padded work but cannot change an answer.
            answers, counts = evaluate(slice(None), active)
            return workers.select_lanes(active, answers, initial), counts

        return jax.lax.cond(jnp.any(active), run_all, lambda: (initial, work))

    # CPU and small queues retain the compact schedule and its padding counts.
    indices = jnp.nonzero(active, size=batch, fill_value=batch)[0]
    indices = jnp.pad(indices, (0, (-batch) % width), constant_values=batch)
    waves = (active.sum() + width - 1) // width

    def run_tile(wave, carry):
        """Gather one compact tile and restore its completed game answers."""
        # Use the sentinel only as a dropped output destination.
        answers, counts = carry
        jobs = jax.lax.dynamic_slice_in_dim(indices, wave * width, width)
        result, tile = evaluate(jnp.minimum(jobs, batch - 1), jobs < batch)
        return _store_answers(answers, jobs, result), work_counts.scatter(counts, jobs, tile)

    return jax.lax.fori_loop(0, waves, run_tile, (initial, work))


class SelectedClues(NamedTuple):
    """Keep selected action inputs together with the games that gave clues."""

    actions: jax.Array
    legal: jax.Array
    active: jax.Array
    empty: hsm_types.CluePlan
    history: preview_history.PreviewHistory | None = None


def selected_clues(state, authority_state, selected, topology, *, actors=None,
                   record_work=False, schedule=None):
    """Prepare original clue plans only for games whose selected move is a clue.

    Args:
        state: Ready immutable state for every game in the batch.
        authority_state: Original public authority boundary.
        selected: Actual canonical actions, legality and clue membership.
        topology: Fixed player and action dimensions.
        actors: Optional discard questions sharing the same GPU batch.
        record_work: Static profiler switch; normal training allocates no counters.

    Returns:
        A compact clue plan and work, or the shared actor context and plan.
    """
    # A clue needs the complete set of observer-owner pairs for its game.
    action_ids, legal, active, empty, history = selected
    batch = active.size
    width = min(128 // (topology.num_players ** 2), batch)

    def analyze(indices, enabled):
        """Read each selected clue from its own original game."""
        # Inactive lanes are excluded before the shared clue rule runs.
        current = _active_history(_gather_games(state, indices), enabled)
        result = clue_rules.analyze(
            current, _gather_games(authority_state, indices),
            action_ids[indices], legal[indices] & enabled, topology,
            actor_mask=actors, history=history, schedule=schedule)
        if actors is not None:
            actor, plan = result
            return actor, workers.select_lanes(active, plan, empty)
        work = work_counts.empty(enabled.size) if record_work else None
        return result, work_counts.record(work, enabled, "selected", topology.num_players)

    # The shared queue already owns the batch gate and the work counters.
    if actors is not None:
        return analyze(slice(None), active | actors)
    return _run_queue(active, width, empty, analyze, record_work)


class ActorAnswers(NamedTuple):
    """Return requested clue verdicts beside one shared availability answer."""

    clues: hsm_types.HSMClassification
    available: jax.Array
    incomplete: jax.Array


class ProfiledActorAnswers(NamedTuple):
    """Extend the queue's result only for an explicit inspection compilation."""

    clues: hsm_types.HSMClassification
    available: jax.Array
    incomplete: jax.Array
    diagnostics: action_diagnostics.ActionDiagnostics


class CatalogueAnswers(NamedTuple):
    """Return a complete action catalogue without any boundary-note preparation."""

    classification: hsm_types.HSMClassification
    diagnostics: action_diagnostics.ActionDiagnostics
    actions_available: jax.Array
    incomplete: jax.Array


class QuestionProgress(NamedTuple):
    """Remember distinct completed clues without retaining candidate reports."""

    seen: jax.Array
    answers: ActorAnswers
    work: work_counts.GraphWork | None = None


def _legal_clues(state, authority_state, topology):
    """Read public legality for the finite canonical clue catalogue.

    Args:
        state: Original current stable-card registry.
        authority_state: Physical authority with recipient cards visible to actor.
        topology: Fixed standard game geometry.

    Returns:
        Legal color/rank clue flags [B, 10 * (P - 1)].
    """
    # Every target is a different seat from the giver. Reading these physical
    # hands determines public clue touches without reading the giver's cards.
    width = 5 * (topology.num_players - 1)
    codes = jnp.arange(2 * width)
    giver = jnp.argmax(authority_state.cur_player_idx, axis=-1)
    target = (giver[:, None] + 1 + (codes % width) // 5) % topology.num_players
    identities = jnp.arange(hsm_types.NUM_IDENTITIES)
    member = jnp.where(codes[:, None] < width, identities // 5, identities % 5)
    masks = authority.pack_identities(member == (codes % 5)[:, None])
    games = jnp.arange(giver.shape[0])[:, None]
    physical = authority.pack_identities(authority_state.player_hands)
    present = state.hand_card_ids[games, target] >= 0
    touches = jnp.any(present & ((physical[games, target] & masks[None, :, None]) != 0), -1)
    enabled = ~authority_state.terminal & (authority_state.info_tokens.sum(-1) > 0)
    return touches & enabled[:, None]


def _requested_clues(action_ids, legal, possible, topology):
    """Deduplicate legal clue requests while preserving their caller columns.

    Args:
        action_ids: Original requested canonical actions [B, A].
        legal: Independent authority legality for those columns [B, A].
        possible: Physically legal canonical clues [B, C].
        topology: Fixed hand size and player count.

    Returns:
        Boolean requested membership [B, C] for the distinct clue jobs.
    """
    # This small action-index comparison creates no interpretation products.
    # Repeated IDs share their calculation; each output later keeps its own gate.
    canonical = 2 * topology.hand_size + jnp.arange(possible.shape[-1])
    requested = jnp.any(legal[..., None] & (action_ids[..., None] == canonical), axis=1)
    return requested & possible


def _initial_answers(state, authority_state, action_ids, needed, topology, profile, permitted):
    """Answer original permitted plays before preparing any clue questions.

    Args:
        state: Original cached knowledge and response priorities.
        authority_state: Original public game boundary.
        action_ids: Requested action matrix, used only for output shape.
        needed: Games requiring Early Game alternative existence.
        topology: Fixed standard hand dimensions.
        profile: Static inspection flag; false keeps the training result narrow.
        permitted: Optional verdicts for each play in the acting hand.

    Returns:
        Empty requested clue fields and any existing play witness or failure.
    """
    # A permitted play settles availability, but requested clues still need
    # their own answers. Neither operation changes the original state.
    batch, hand = action_ids.shape[0], topology.hand_size
    if permitted is None:
        plays = jnp.broadcast_to(jnp.arange(hand, 2 * hand), (batch, hand))
        permitted = card_rules.classify_plays(
            state, authority_state, plays, jnp.broadcast_to(needed[:, None], plays.shape), topology)
    available = needed & jnp.any(permitted.follows, -1)
    incomplete = needed & jnp.any(permitted.unresolved | permitted.capacity_overflow, -1)
    empty = jnp.zeros(action_ids.shape, jnp.bool_)
    classification = hsm_types.HSMClassification(empty, empty, empty, empty)
    if profile:
        return ProfiledActorAnswers(classification, available, incomplete,
            action_diagnostics.empty(action_ids.shape, hand))
    return ActorAnswers(classification, available, incomplete)


def _remaining_questions(progress, requested, possible, needed):
    """Prefer requested clues before extending an unanswered availability query.

    Args:
        progress: Visited clue IDs and accumulated compact answers.
        requested: Distinct requested clue membership per game.
        possible: Publicly legal clue membership per game.
        needed: Games whose discard requires alternative-action existence.

    Returns:
        Legal unseen clue jobs, with at most forty candidates per five-player game.
    """
    # Requested clues may themselves settle availability. Evaluate them first;
    # a witness then avoids extra clues without skipping any requested answer.
    explicit = requested & ~progress.seen
    searching = needed & ~progress.answers.available
    alternatives = ~progress.seen & possible & searching[:, None]
    return jnp.where(jnp.any(explicit, -1)[:, None], explicit, alternatives)


def _store_requested(previous, verdict, action_ids, legal, selected, enabled):
    """Publish one distinct clue answer into every matching requested column.

    Args:
        previous: Requested classification arrays [B, A].
        verdict: Current compact worker verdict arrays [B].
        action_ids: Canonical requested action IDs [B, A].
        legal: Separate authority legality flags for each requested column.
        selected: Canonical clue IDs evaluated in this worker wave [B].
        enabled: Real jobs in the wave, excluding finished and padded games.

    Returns:
        Updated requested arrays with duplicate and illegal columns preserved.
    """
    # An illegal duplicate never inherits the legal duplicate's answer.
    destination = legal & enabled[:, None] & (action_ids == selected[:, None])

    def publish(old, new):
        """Write one verdict field into only its original legal request columns."""
        # Unrelated plays, discards and NOOP columns remain neutral here.
        mask = destination.reshape(destination.shape + (1,) * (old.ndim - 2))
        return jnp.where(mask, new[:, None], old)

    return jax.tree.map(publish, previous, verdict)


def _assign_alternatives(pending):
    """Reserve adjacent unanswered questions without replicating each history.

    Args:
        pending: Remaining legal questions for each selected discard.

    Returns:
        Selected questions, original game and clue IDs, and active slots.
    """
    from jax.experimental import pallas as pl

    # Give every game the same allowance. A game with fewer legal clues
    # returns the unused slots, preserving the original question order.
    batch, width = pending.shape

    def allocate(sizes, starts, ends):
        """Find each game's interval in a single parallel prefix pass."""
        # At least one question fits for every active game.
        game = jnp.arange(batch)
        count = sizes[game]
        active = jnp.sum((count > 0).astype(jnp.int32))
        count = jnp.minimum(count, batch // jnp.maximum(active, 1))
        stop = jax.lax.cumsum(count, axis=0)
        starts[game] = stop - count
        ends[game] = stop

    def publish(mask, starts, ends, chosen, source, code):
        """Publish the rank and original card question for each occupied slot."""
        # Only selected positions write, and all destinations are disjoint.
        row = pl.program_id(0)
        column = jnp.arange(pl.next_power_of_2(width))
        valid = column < width
        question = pl.load(mask, (row, column), mask=valid, other=False)
        position = starts[row] + jax.lax.cumsum(question.astype(jnp.int32), axis=0) - 1
        use = question & (position < ends[row])
        pl.store(chosen, (row, column), use, mask=valid)
        # Masked writes in the CPU interpreter can restore a previous
        # value. Give each unused lane its own out-of-range address.
        destination = jnp.where(use, position, batch + column)
        pl.store(source, (destination,), jnp.full_like(column, row), mask=use)
        pl.store(code, (destination,), column, mask=use)

    rows = jax.ShapeDtypeStruct((batch,), jnp.int32)
    choices = jax.ShapeDtypeStruct(pending.shape, pending.dtype)
    prefix = pallas_backend.call(allocate, out_shape=(rows, rows), grid=(1,), name="hsm_offsets")
    write = pallas_backend.call(
        publish, out_shape=(choices, rows, rows), grid=(batch,), name="hsm_alternatives",
        compiler_params={"triton": {"num_warps": 1, "num_stages": 1}})
    starts, ends = prefix(pending.sum(-1, dtype=jnp.int32))
    chosen, games, codes = write(pending, starts, ends)
    enabled = jnp.arange(batch) < ends[-1]
    return chosen, jnp.where(enabled, games, 0), jnp.where(enabled, codes, 0), enabled


def _pack_alternatives(pending):
    """Share idle GPU rows among games still needing a clue witness.

    Args:
        pending: Unanswered legal clues in canonical order for each game.

    Returns:
        Scheduled membership, game indices, clue codes and real worker flags.
    """
    # Give each unfinished game the same allowance. Its first question always
    # fits, and the total number of scheduled questions cannot exceed the batch.
    batch = pending.shape[0]
    # A single prefix program takes a power-of-two vector of game counts.
    if 128 < batch <= 1024 and batch & (batch - 1) == 0 and workers.parallel_tiles():
        return _assign_alternatives(pending)
    active = jnp.any(pending, axis=-1).sum()
    rank = jnp.cumsum(pending, axis=-1)
    chosen = pending & (rank * active <= batch)

    # Keep the ordinary batch width. Padding reads a valid row and publishes
    # nothing even when that game has a real question elsewhere in the wave.
    # Each game has already numbered its candidates. One offset per game
    # now gives them disjoint destinations without a global candidate scan.
    sizes = chosen.sum(-1)
    ends = jnp.cumsum(sizes)
    starts = ends - sizes
    position = jnp.where(chosen, starts[:, None] + rank - 1, batch)
    labels = jnp.arange(chosen.size).reshape(chosen.shape)
    rows = jnp.zeros(batch, jnp.int32).at[position].set(labels, mode="drop")
    games, codes = rows // chosen.shape[1], rows % chosen.shape[1]
    enabled = jnp.arange(batch) < ends[-1]
    return chosen, games, codes, enabled


def _gather_actors(actor, games):
    """Read existing actor contexts in the order of this wave's questions.

    Args:
        actor: Prepared original actors and their frozen SELF stages.
        games: Source game for each question, including repeated games.

    Returns:
        The same prepared facts with one row per scheduled worker.
    """
    # The four SELF stages have time before games. Keep that order when
    # selecting them and gather the other fields by their leading game axis.
    context = actor.prepared
    ordinary = context._replace(self_support=None, self_dependencies=None, self_sources=None)
    bank = actor.state.clues
    shared = storage.packed(bank)
    direct = shared and context.concealed is not None
    if direct:
        # The fused actor reads physical inputs and SELF rounds by the
        # original game address rather than duplicating them per question.
        ordinary = ordinary._replace(inputs=None)
    if shared:
        # Only the question changes. Read the ledger and geometry in place.
        ordinary = ordinary._replace(geometry=None)
        actor = actor._replace(state=actor.state.replace(clues=None))
    queued = _gather_games(actor._replace(prepared=ordinary), games)
    if shared:
        history = storage.History(bank.count[games], games.astype(jnp.int32), bank)
        queued = queued._replace(state=queued.state.replace(clues=history),
                                 prepared=queued.prepared._replace(geometry=context.geometry))

    if direct:
        context = queued.prepared._replace(
            inputs=context.inputs, self_support=context.self_support,
            self_dependencies=context.self_dependencies, self_sources=None)
        return queued._replace(prepared=context)

    def select_stage(values):
        """Keep every original deduction stage for each selected game."""
        # Candidates in the same game borrow exactly the same frozen premises.
        return values[:, games]

    prepared = queued.prepared._replace(
        self_support=select_stage(context.self_support),
        self_dependencies=select_stage(context.self_dependencies),
        self_sources=jax.tree.map(select_stage, context.self_sources))
    return queued._replace(prepared=prepared)


def _store_alternatives(progress, chosen, games, enabled, verdict, value, players):
    """Combine the independent answers to each game's availability question.

    Args:
        progress: Prior clues, answers and optional work counters.
        chosen: Membership of the questions scheduled in this wave.
        games: Source game for each candidate.
        enabled: Real workers in the fixed batch.
        verdict: Candidate classifications in worker order.
        value: Whether each candidate meets the minimum clue value.
        players: Number of players for the shared graph counters.

    Returns:
        Original game order with all scheduled clues marked as visited.
    """
    # A single witness settles availability. If none exists, any failed proof
    # must still reach the caller. Count both flags for repeated game indices.
    witness = verdict.follows & value
    failed = verdict.unresolved | verdict.capacity_overflow
    flags = jnp.stack((witness, failed), axis=-1) & enabled[:, None]
    totals = jnp.zeros(flags.shape, jnp.int32).at[games].add(flags.astype(jnp.int32))
    answers = progress.answers._replace(
        available=progress.answers.available | (totals[:, 0] != 0),
        incomplete=progress.answers.incomplete | (totals[:, 1] != 0))

    # The profiler charges every scheduled question to its own game, even
    # when an earlier question in the same wave also supplied a witness.
    work = progress.work
    if work is not None:
        tile = work_counts.record(work_counts.empty(games.size), enabled, "candidate", players)
        work = work_counts.scatter(work, games, tile)
    return QuestionProgress(progress.seen | chosen, answers, work)


def _question_wave(actor, authority_state, action_ids, legal, progress, pending, topology, profile):
    """Evaluate independent candidates against the shared actor bank.

    Args:
        actor: One prepared prospective actor context for each tiled game.
        authority_state: Corresponding original physical authorities.
        action_ids: Requested canonical actions in original caller order.
        legal: Independent legality of the requested columns.
        progress: Already completed questions and compact answers.
        pending: Legal unseen clue candidates for this wave.
        topology: Static hand and player geometry.
        profile: Static flag selecting an inspection-only compact result.

    Returns:
        Progress after one batch of distinct clue questions.
    """
    # Only selected discards ask for existence alone. Requested verdicts and
    # diagnostics keep their original one-question-per-game schedule.
    fill = not profile and action_ids.shape[1] == 0 and _parallel_queue(pending.shape[0])
    if fill:
        chosen, games, code, enabled = _pack_alternatives(pending)
        actor = _gather_actors(actor, games)
        authority_state = _gather_games(authority_state, games)
    else:
        enabled = jnp.any(pending, -1)
        code = jnp.argmax(pending, axis=-1)
    selected = code + 2 * topology.hand_size
    # A witness can finish one game while other games still need more clues.
    state = _active_history(actor.state, enabled)
    arguments = (state, authority_state, selected, enabled, topology,
                 actor.prepared, actor.original_ready)
    if profile:
        verdict, value, diagnostic = clue_rules.inspect_prepared(*arguments)
    else:
        verdict, value = clue_rules.evaluate_prepared(*arguments)
    if fill:
        return _store_alternatives(
            progress, chosen, games, enabled, verdict, value, topology.num_players)

    # Restore explicit answers to the caller's original columns.
    clues = _store_requested(progress.answers.clues, verdict,
                              action_ids, legal, selected, enabled)
    available = progress.answers.available | (verdict.follows & value)
    incomplete = progress.answers.incomplete | verdict.unresolved | verdict.capacity_overflow
    games = jnp.arange(code.shape[0])
    seen = progress.seen.at[games, code].set(progress.seen[games, code] | enabled)
    answers = progress.answers._replace(clues=clues, available=available, incomplete=incomplete)
    if profile:
        diagnostic = _store_requested(answers.diagnostics, diagnostic,
            action_ids, legal, selected, enabled)
        answers = answers._replace(diagnostics=diagnostic)
    work = work_counts.record(progress.work, enabled, "candidate", topology.num_players)
    return QuestionProgress(seen, answers, work)


def _schedule(possible, active, reserved):
    """Fill unclaimed rows with exact alternative questions in parallel."""
    # Keep the actual clues on their own rows so the public commitment
    # never needs a scatter. Alternatives read the same source repeatedly.
    pending = possible & active[:, None]
    width = active.size
    if 128 < width <= 1024 and width & (width - 1) == 0 and workers.parallel_tiles():
        from . import spare_rows
        return spare_rows.schedule(pending, reserved)
    chosen, games, codes, enabled = _pack_alternatives(pending)
    spaces = jnp.cumsum((~reserved).astype(jnp.int32))
    offset = jnp.maximum(spaces - 1, 0)
    used = ~reserved & enabled[offset]
    rows = jnp.where(used, games[offset], jnp.arange(active.size))
    # Only mark questions actually answered. Everything else stays in the
    # ordinary bounded queue, even if all rows were real selected clues.
    counts = jnp.sum(chosen, axis=1, dtype=jnp.int32)
    start = jnp.cumsum(counts) - counts
    seen = chosen & (start[:, None] + jnp.cumsum(chosen, axis=1) <= spaces[-1])
    return (rows, codes[offset], used), seen


def _opening_progress(initial, seen, state, actor, clues, active, topology, record_work):
    """Retain the first giver result only on the alternative rows."""
    # Every used clue has an exact result and is excluded from later waves.
    work = None
    if record_work:
        # The actor packet retains the whole passed bank. Only shared previews
        # can reuse the previous physical frames and unchanged observers.
        changed = seats = None
        grounded = False
        if clues is not None and state.ready.receiver is not None:
            changed = prospective.changed_observers(state, actor.state, actor.state.unresolved)
            seats = actor.prepared.observer_ids[:, 0]
            grounded = ~jnp.any(state.unresolved)
        work = work_counts.preparation(
            active, clues, topology.num_players, changed=changed, seats=seats,
            grounded=grounded)
    if actor.first is not None:
        witness, failed = actor.first
        initial = initial._replace(available=initial.available | (active & witness),
                                   incomplete=initial.incomplete | (active & failed))
        if record_work:
            # Only the giver and recipient pair feeds a discard answer.
            work = work_counts.record(work, active, "candidate", topology.num_players)
    return QuestionProgress(seen, initial, work)

def _actor_questions(state, authority_state, action_ids, legal, needed,
                     possible, requested, active, initial, topology, profile,
                     record_work, selected=None):
    """Prepare one actor context and answer all its bounded distinct questions.

    Args:
        state: Original states for a bounded tile of independent games.
        authority_state: Corresponding physical game authorities.
        action_ids: Requested canonical actions for each tiled game.
        legal: Independent legality flags for those caller columns.
        needed: Games requiring alternative-action existence.
        possible: Publicly legal canonical clue membership.
        requested: Distinct requested canonical clue membership.
        active: Real queued games, excluding harmless padded rows.
        initial: Original play witnesses and empty clue classification fields.
        topology: Static standard game geometry.
        profile: Static flag preserving training's narrow result arrays.
        record_work: Static switch retaining actual worker queue counts.
        selected: Selected clues sharing this full-width GPU batch, if any.

    Returns:
        Compact answers, any selected clue plan and optional work counts.
    """
    def prepare_actor():
        """Prepare only the giver when no selected clue needs other seats."""
        # Short histories suffice when the queue contains only discards.
        current = _active_history(state, active)
        return prospective.prepare_actor(current, authority_state, active, topology)

    # A selected clue already pays for every observer. Keep its actor row for
    # discard questions elsewhere in the same batch, before conditioning.
    seen = jnp.zeros_like(possible)
    if selected is None:
        actor = prepare_actor()
        clues = None
    else:
        clues = selected.active
        schedule = None
        if storage.packed(state.clues) and not record_work:
            schedule, seen = _schedule(possible, active, clues)

        def selected_plan():
            """Use one original reading for selected and hypothetical clues."""
            # A packed ledger stays at full width through both questions.
            return selected_clues(state, authority_state, selected, topology, actors=active,
                                  schedule=schedule)

        actor, plan = selected_plan() if storage.packed(state.clues) else jax.lax.cond(
            jnp.any(clues), selected_plan, lambda: (prepare_actor(), selected.empty))

    requested, possible = requested & active[:, None], possible & active[:, None]
    needed &= active
    initial = initial._replace(incomplete=initial.incomplete | (actor.state.unresolved & needed))
    progress = _opening_progress(initial, seen, state, actor, clues, active, topology, record_work)

    def pending(carry):
        """Stop after every needed clue or the explicit finite action bound."""
        # Each active game consumes at least one unseen clue at every wave.
        number, current = carry
        remaining = _remaining_questions(current, requested, possible, needed)
        return (number < possible.shape[-1]) & jnp.any(remaining)

    def discharge(current):
        """Project a single acting reader once for all overflow questions."""
        # On the shared layout every first answer already came from the full
        # observer bank. Only an actual overflow needs its singleton view.
        reader = actor
        if actor.first is not None:
            reader = prospective.select_actor(actor, authority_state)

        def evaluate(carry):
            """Reuse one chronological actor view for each remaining wave."""
            # Each wave settles at least one remaining question per game.
            number, previous = carry
            remaining = _remaining_questions(previous, requested, possible, needed)
            answered = _question_wave(reader, authority_state, action_ids, legal,
                                      previous, remaining, topology, profile)
            return number + 1, answered

        return jax.lax.while_loop(pending, evaluate, (jnp.int32(0), current))[1]

    more = pending((jnp.int32(0), progress))
    progress = jax.lax.cond(more, discharge, lambda normal: normal, progress)
    if selected is not None:
        history = selected.history
        if history is not None and history.indexed is not None:
            from . import index_kernel
            plan = plan, index_kernel.preview(actor, history.valid)
        return (progress.answers, plan), progress.work
    return progress.answers, progress.work


def _dispatch_questions(state, authority_state, action_ids, legal, needed, topology,
                        profile, record_work=False, selected=None, permitted=None):
    """Share actor clue work between requested verdicts and Early Game discards.

    Args:
        state: Original ready states for the full batch.
        authority_state: Original public game authorities.
        action_ids: Requested canonical actions [B, A], including duplicates.
        legal: Authority legality for each independent request [B, A].
        needed: Games whose discard needs alternative-action existence [B].
        topology: Fixed standard game geometry.
        profile: Static inspection switch with no rich training output arrays.
        record_work: Static switch retaining actual worker queue counts.
        selected: Selected clue jobs on the same original GPU batch, if any.
        permitted: Optional verdicts for each play in the acting hand.

    Returns:
        ActorAnswers with clue classifications [B, A], availability [B], and
        incomplete availability [B]. A shared batch also returns its plan and work.
    """
    # Queue each active game once. Its bounded context is reused for every
    # distinct candidate, rather than replicated across requested action slots.
    possible = _legal_clues(state, authority_state, topology)
    requested = _requested_clues(action_ids, legal, possible, topology)
    initial = _initial_answers(
        state, authority_state, action_ids, needed, topology, profile, permitted)
    pending = requested | (possible & (needed & ~initial.available)[:, None])
    active = jnp.any(pending, -1)
    # Actor-only preparation expands each queued game into P owner scopes.
    batch = action_ids.shape[0]
    width = min(128 // topology.num_players, batch)

    def answer(indices, enabled):
        """Share the actor context across this game's distinct questions."""
        # Keep the same requested and legal masks in both device schedules.
        if selected is not None:
            enabled = active
        return _actor_questions(
            _gather_games(state, indices), _gather_games(authority_state, indices),
            action_ids[indices], legal[indices], needed[indices], possible[indices],
            requested[indices], enabled, _gather_games(initial, indices),
            topology, profile, record_work, selected)

    # The union has a single game axis. Only the original discard subset asks
    # alternative questions after the shared preparation has finished.
    if selected is None:
        result, work = _run_queue(active, width, initial, answer, record_work)
    elif storage.packed(state.clues):
        # The actor and the selected clue now share the physical game axis.
        (result, plan), work = answer(slice(None), active)
    else:
        (result, plan), work = _run_queue(
            active | selected.active, width, (initial, selected.empty), answer, record_work)
    result = result._replace(available=result.available & needed,
        incomplete=result.incomplete & needed & ~result.available)
    if selected is not None:
        return result, plan, work
    return (result, work) if record_work else result


def actor_questions(state, authority_state, action_ids, legal, needed, topology, *, permitted=None):
    """Return requested clue verdicts and one shared alternative-action answer.

    Args:
        state: Original ready states for every game.
        authority_state: Corresponding public authorities.
        action_ids: Canonical requested IDs [B, A].
        legal: Separate legality for every caller column.
        needed: Games requiring Early Game alternative existence [B].
        topology: Static standard player and hand geometry.
        permitted: Optional verdicts for each play in the acting hand.

    Returns:
        Narrow ActorAnswers without allocating any diagnostic result arrays.
    """
    # The profile choice is Python-static, never an expensive per-game branch.
    return _dispatch_questions(state, authority_state, action_ids, legal,
                                needed, topology, False, permitted=permitted)


def evaluate_catalogue(state, authority_state, legal_mask, topology):
    """Inspect every canonical action through the shared actor clue scheduler.

    Args:
        state: Original cached boundary, unchanged by inspection.
        authority_state: Corresponding original public authority.
        legal_mask: Caller-provided canonical authority legality [B, A].
        topology: Static standard game and action dimensions.

    Returns:
        CatalogueAnswers with same-call classifications, diagnostic fields and
        unconditional qualifying-action existence, independent of Early Game.
    """
    # All legal clues are requested exactly once. Availability is then reduced
    # from those same rows, so neither a second queue nor another context is used.
    actions = jnp.broadcast_to(jnp.arange(legal_mask.shape[-1]), legal_mask.shape)
    unused = jnp.zeros((actions.shape[0],), jnp.bool_)
    hand = card_rules.acting_hand(state, authority_state)
    play_facts = card_rules.prepare_plays(
        state, authority_state, actions, legal_mask, topology, hand=hand)
    plays = card_rules.classify_prepared_plays(state, play_facts)
    clues = _dispatch_questions(state, authority_state, actions, legal_mask,
                                 unused, topology, True, permitted=plays)
    minimum = clues.diagnostics.facts[..., action_diagnostics.ACTION_FACT_NAMES.index("minimum_value")]
    available = jnp.any(plays.follows | (clues.clues.follows & minimum), -1)
    failures = plays.unresolved | plays.capacity_overflow
    failures |= clues.clues.unresolved | clues.clues.capacity_overflow
    incomplete = jnp.any(failures, -1) & ~available
    original = discard_rules.actor_facts(state, authority_state, hand=hand)
    discard_facts = discard_rules.prepare_discards(
        state, authority_state, actions, legal_mask, topology, facts=original)
    discards = discard_rules.classify_prepared_discards(state, discard_facts, available, incomplete)
    classification = jax.tree.map(lambda a, b, c: a | b | c, plays, discards, clues.clues)
    diagnostics = action_diagnostics.merge(clues.diagnostics,
        action_diagnostics.play(play_facts, plays, topology.hand_size))
    diagnostics = action_diagnostics.merge(diagnostics,
        action_diagnostics.discard(discard_facts, discards, available, topology.hand_size))
    return CatalogueAnswers(classification, diagnostics, available, incomplete)


def selected_questions(state, authority_state, action_ids, legal, needed, topology,
                       *, record_work=False, history=None, permitted=None):
    """Prepare actual clues and the discard questions for the current batch.

    Args:
        state: Original ready state for the full batch.
        authority_state: Original public authorities.
        action_ids: Canonical selected actions for the current turn.
        legal: Original authority legality for the selected actions.
        needed: Games requiring an alternative-action existence answer [B].
        topology: Static standard game geometry.
        record_work: Static profiler switch retaining actual queue counts.
        history: Optional training evidence in the original batch order.
        permitted: Optional verdicts for each play in the acting hand.

    Returns:
        The selected clue plan, availability, failures, work and preview history.
    """
    # The two questions are disjoint. A full GPU batch can place discard
    # actors in rows that would otherwise pad the selected clue calculation.
    active = authority.decode_clue(state, authority_state, action_ids, legal, topology).active
    # Only a shared queue preserves the original positions of every game.
    # Separate worker tiles continue to prepare each of their own readers.
    empty = clue_rules.empty_plan(active.size, topology)
    selected = SelectedClues(action_ids, legal, active, empty, history)
    shared = selected if storage.packed(state.clues) or _parallel_queue(active.size) else None
    actions = jnp.zeros((needed.shape[0], 0), jnp.int32)
    result = _dispatch_questions(state, authority_state, actions,
        jnp.zeros_like(actions, jnp.bool_), needed, topology, False, record_work, shared, permitted)
    if shared is not None:
        answers, plan, work = result
        if history is not None and history.indexed is not None:
            plan, history = plan
    else:
        # Smaller queues retain their separate bounded actor and clue tiles.
        answers = result[0] if record_work else result
        plan, work = selected_clues(state, authority_state, selected, topology,
                                    record_work=record_work)
        if record_work:
            work = work_counts.combine(result[1], work)
    return plan, answers.available, answers.incomplete, work, history

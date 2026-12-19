# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Prepare one shared acting-observer bank after a possible clue response."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import hsm_types, knowledge, lifecycle, literal, scope_recovery, storage, workers


class PreparedClues(NamedTuple):
    """Keep pre-clue readiness beside shared prospective supplier knowledge."""

    state: hsm_types.HSMState
    prepared: knowledge.PreparedContext
    original_ready: hsm_types.ReadyFacts
    first: object = None


def _response_changes(state, passed):
    """Identify the original clues affected by the hypothetical silence."""
    # A pass can change only the life of a reading or its response cursor.
    before = state.clues.play_routes
    after = passed.clues.play_routes
    retired = jnp.any(before.alive != after.alive, axis=-1)
    advanced = jnp.any(before.cursor != after.cursor, axis=(-2, -1))
    return retired | advanced


def changed_observers(state, passed, failed):
    """Identify observers whose previous projection needs another calculation.

    Args:
        state: The committed ready boundary before a possible response.
        passed: The same boundary after passing outstanding responses.
        failed: Physical failures, including individual discarded actor frames.

    Returns:
        A flag for each game and observer whose prior answers cannot be reused.
    """
    # A clue pass can retire a reading or move its cursor. Other observers
    # keep the same cards, evidence and public facts as the committed boundary.
    changed = jnp.any(_response_changes(state, passed), axis=-1)
    return changed | (state.unresolved | failed)[:, None]


def _refresh_context(context, games):
    """Select whole game rows while keeping the four SELF rounds in order.

    Args:
        context: Original temporary observer scopes and deduction histories.
        games: Physical game indices requesting a fresh projection.

    Returns:
        Complete contexts for the requested games only.
    """
    # SELF histories put the round first. All other arrays start with games.
    ordinary = context._replace(self_support=None, self_dependencies=None,
                                self_sources=None)
    result = knowledge.select_inputs(ordinary, games)
    return result._replace(
        self_support=context.self_support[:, games],
        self_dependencies=context.self_dependencies[:, games],
        self_sources=knowledge.select_inputs(context.self_sources, (slice(None), games)))


def projection_width(batch):
    """Choose a static workspace for a sparse refresh of committed clues.

    Args:
        batch: Full game width of the training queue.

    Returns:
        Number of changed games that fit in the small parallel operation.
    """
    # A denser turn goes straight to the full width, with no second wave.
    return min(batch, 32)


def changed_bank(bank, changed):
    """Restrict a projection to observers with changed response windows.

    Args:
        bank: Original records after responding to the hypothetical clue.
        changed: A boolean for each game and observer requiring projection.

    Returns:
        The unchanged ledger with nonparticipating observer rows disabled.
    """
    # Neither an accepted nor a receiver interpretation should generate a
    # new decision in an observer whose original evidence is being retained.
    return bank.replace(count=jnp.where(jnp.any(changed, -1), bank.count, 0),
                        accepted=bank.accepted & changed[..., None],
                        interpreted=bank.interpreted & changed[..., None])


def _refresh_ready(context, bank, project, changed, original):
    """Recompute exactly the changed readings, preserving untouched permissions.

    Args:
        context: The hypothetical knowledge after the pass.
        bank: Prospective records for all game lanes.
        project: Shared producer for either width of the role calculation.
        changed: Which observers require an updated projection.
        original: Committed facts of the physical boundary.

    Returns:
        Updated roles and permissions in original physical game order.
    """
    # On a busy turn choose the ordinary full pass. Otherwise select all games
    # needing attention at once. No game waits for a second pass.
    affected = jnp.any(changed, -1)
    bank = changed_bank(bank, changed)
    width = projection_width(affected.size)

    def sparse():
        """Read the complete histories of the affected games in parallel."""
        # A padded slot has no destination. It must never overwrite game zero.
        games = jnp.nonzero(affected, size=width, fill_value=affected.size)[0]
        source = jnp.minimum(games, affected.size - 1)
        subset = _refresh_context(context, source)
        rows = knowledge.select_inputs(bank, source)
        updates = project(subset, rows).ready

        def restore(previous, new):
            """Write each selected row back to its original game."""
            # Padding has a destination just past the last physical game.
            return previous.at[games].set(new, mode="drop")

        return jax.tree.map(restore, original, updates)

    def full():
        """Refresh a dense set of responses with the usual shared projection."""
        # All independent games retain their original positions.
        return project(context, bank).ready

    ready = jax.lax.cond(affected.sum() <= width, sparse, full)
    return workers.select_lanes(changed, ready, original)


def _queried_changes(bank, dirty, actor, alternatives, selected):
    """Identify passed-response columns whose decisions are actually read.

    Args:
        bank: Unchanged admissions and original recipients.
        dirty: Every changed response cursor or survival flag.
        actor: Physical acting seat per game.
        alternatives: Games asking the actor about other possible clues.
        selected: Actual recipient, or minus one when no clue was selected.

    Returns:
        Observer columns that need a new factual or receiver decision.
    """
    # Actual clues consult every observer. Alternative clues are judged
    # solely by the giver and may ask about any recipient in that game.
    observers = jnp.arange(dirty.shape[1])
    asked = (selected[:, None] >= 0) | (observers == actor[:, None])

    # An unaccepted reading cannot change factual support. Its receiver
    # beliefs belong only to the original target's hand, and the clue reader
    # asks about that hand only when choosing the new recipient's focus.
    same_hand = bank.target == selected[:, None]
    receiver = bank.interpreted & (same_hand | alternatives[:, None])[:, None, :]
    return asked & jnp.any(dirty & (bank.accepted | receiver), axis=-1)


def prepare(state, authority, active, topology, observer_ids=None, *,
            actor_mask=None, history=None, selected=None):
    """Prepare one reusable clue context after passing old response windows.

    Args:
        state: Original ready boundaries for a bounded game tile.
        authority: Matching physical authorities before the proposed action.
        active: Real clue-availability questions, excluding padded jobs.
        topology: Fixed player and hand geometry.
        observer_ids: None for all observers, or actual actor seats [B, 1].
        actor_mask: Games sharing a full batch but requiring only the giver.
        history: Donors paired with the current training boundary, if available.
        selected: Selected clue recipient or minus one, if known.

    Returns:
        Passed original records, prepared observer facts, and pre-clue readiness.
    """
    # Passing a response advances old windows before any candidate is read.
    # Keep the original knowledge and Two Save readiness from before that pass.
    original = state.ready
    games = jnp.arange(state.hand_card_ids.shape[0])[:, None]

    def select(values):
        """Keep the actual actor's old observer row with its singleton axis."""
        # The modeled-owner axis still contains all players in this profile.
        return values[games, observer_ids]

    if observer_ids is not None:
        original = jax.tree.map(select, original)
    if actor_mask is not None:
        active |= actor_mask
    # The original frozen hand is identical for real and hypothetical
    # actions. Never forward the selected event or the resulting public board.
    response = getattr(history, "response", None)
    history = history._replace(response=None) if response is not None else history
    passed = lifecycle.pass_clue_response(state, authority, active, topology, proposed=response)
    # Only shared training queues start at a fully committed boundary.
    reuse = actor_mask is not None and observer_ids is None and original.receiver is not None
    requested = None
    if reuse:
        dirty = _response_changes(state, passed)
        changed = jnp.any(dirty, axis=-1)
        if selected is not None and history is not None and storage.packed(state.clues):
            # Geometry still receives every cursor change, including those
            # outside this question. Only the decision refresh is selective.
            changed = _queried_changes(state.clues, dirty, jnp.argmax(authority.cur_player_idx, -1),
                                       actor_mask, selected)
        changed |= state.unresolved[:, None]
        requested = (changed, active, dirty) if history is not None else (changed, active)

    def project(current, bank):
        """Project only those games with a pending response to refresh."""
        # The sparse and full widths use exactly the same inference rules.
        return knowledge.project_ready(current, bank, topology)

    together = reuse and history is not None and storage.packed(state.clues)
    context = knowledge.prepare_context(
        passed, authority, topology, observer_ids, actor_mask=actor_mask,
        changes=requested, history=history if reuse else None,
        project_pass=project if together else None)
    if together:
        # The changed hands and their decisions were refreshed together.
        context, ready = context
        failed = jnp.any(~context.physical.feasible, -1)
        passed = passed.replace(ready=ready, unresolved=passed.unresolved | failed)
        return PreparedClues(passed, context, original)

    # A hypothetical response cannot revive assumptions withdrawn at this
    # boundary. Only a real later boundary reconsiders the original records.
    context = scope_recovery.repair(context, original.simplified)
    failed = jnp.any(~context.physical.feasible, axis=-1)
    if reuse:
        changed |= failed[:, None]

    if reuse:
        ready = jax.lax.cond(
            jnp.any(changed),
            lambda: _refresh_ready(context, passed.clues, project, changed, original),
            lambda: original)
        facts = knowledge.KnowledgeResult(ready, failed)
    else:
        facts = project(context, passed.clues)
    context = scope_recovery.repair(context, facts.ready.simplified)
    passed = passed.replace(ready=facts.ready, unresolved=passed.unresolved | facts.unresolved)
    return PreparedClues(passed, context, original)


def select_actor(shared, authority):
    """Read the original actor row from a shared full-observer preparation.

    Args:
        shared: Original clues and permissions before candidate conditioning.
        authority: Public boundary identifying each game's actual actor.

    Returns:
        The same singleton profile produced by preparing the actor alone.
    """
    # Every observer keeps independent scopes. Preserve every owner of the
    # acting observer, including their own SELF frame and its four stages.
    actors = jnp.argmax(authority.cur_player_idx, axis=-1)[:, None]
    games = jnp.arange(actors.shape[0])[:, None]
    context = shared.prepared

    def observer(values):
        """Keep the acting seat in a singleton observer column."""
        # Owner indices keep their original public seat numbering.
        return values[games, actors]

    def history(values):
        """Select the same observer after the leading stage axis."""
        # Each candidate uses the frozen evidence from the matching round.
        return values[:, games, actors]

    # Physical feasibility has an unordered hand-pair axis. Restore the
    # acting observer's pairs in owner order before conditioning any clue.
    _, lookup = literal._pair_geometry(shared.state.hand_card_ids.shape[1])
    feasible = context.physical.feasible[games, lookup[actors[:, 0]]]
    physical = context.physical._replace(feasible=None)
    ordinary = context._replace(physical=physical, self_support=None,
                                self_dependencies=None, self_sources=None)
    packed = storage.packed(shared.state.clues)
    if packed:
        # A hypothetical clue needs the original observer's geometry in place.
        ordinary = ordinary._replace(geometry=None)
    selected = jax.tree.map(observer, ordinary)
    if packed:
        selected = selected._replace(geometry=context.geometry)
    selected = selected._replace(
        physical=selected.physical._replace(feasible=feasible),
        self_support=history(context.self_support),
        self_dependencies=history(context.self_dependencies),
        self_sources=jax.tree.map(history, context.self_sources))
    ready, original = jax.tree.map(observer, (shared.state.ready, shared.original_ready))
    return PreparedClues(shared.state.replace(ready=ready), selected, original)


def prepare_actor(state, authority, active, topology):
    """Prepare the one acting-observer profile shared by alternative clues."""
    # Selected clues use the identical producer with its full-observer profile.
    actors = jnp.argmax(authority.cur_player_idx, axis=-1)[:, None]
    return prepare(state, authority, active, topology, actors)

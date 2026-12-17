# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Prepare one shared acting-observer bank after a possible clue response."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import hsm_types, knowledge, lifecycle, literal, scope_recovery, workers


class PreparedClues(NamedTuple):
    """Keep pre-clue readiness beside shared prospective supplier knowledge."""

    state: hsm_types.HSMState
    prepared: knowledge.PreparedContext
    original_ready: hsm_types.ReadyFacts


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
    before = state.clues.play_routes
    after = passed.clues.play_routes
    changed = jnp.any(before.alive != after.alive, axis=(2, 3))
    changed |= jnp.any(before.cursor != after.cursor, axis=(2, 3, 4))
    return changed | (state.unresolved | failed)[:, None]


def prepare(state, authority, active, topology, observer_ids=None, *, actor_mask=None):
    """Prepare one reusable clue context after passing old response windows.

    Args:
        state: Original ready boundaries for a bounded game tile.
        authority: Matching physical authorities before the proposed action.
        active: Real clue-availability questions, excluding padded jobs.
        topology: Fixed player and hand geometry.
        observer_ids: None for all observers, or actual actor seats [B, 1].
        actor_mask: Games sharing a full batch but requiring only the giver.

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
    passed = lifecycle.pass_clue_response(state, authority, active, topology)
    # Only shared training queues start at a fully committed boundary.
    reuse = actor_mask is not None and observer_ids is None and original.receiver is not None
    changed = changed_observers(state, passed, state.unresolved) if reuse else None
    requested = (changed, active) if reuse else None
    context = knowledge.prepare_context(
        passed, authority, topology, observer_ids, actor_mask=actor_mask, changes=requested)
    # A hypothetical response cannot revive assumptions withdrawn at this
    # boundary. Only a real later boundary reconsiders the original records.
    context = scope_recovery.repair(context, original.simplified)
    failed = jnp.any(~context.physical.feasible, axis=-1)
    if reuse:
        changed |= failed[:, None]

    def project():
        """Refresh the changed readings from their original clue indices."""
        # Hide unchanged histories only from this temporary role projection.
        bank = passed.clues
        if reuse:
            bank = bank.replace(
                count=jnp.where(jnp.any(changed, -1), bank.count, 0),
                accepted=bank.accepted & changed[..., None],
                interpreted=bank.interpreted & changed[..., None])
        result = knowledge.project_ready(context, bank, topology)
        if not reuse:
            return result
        ready = workers.select_lanes(changed, result.ready, original)
        return result._replace(ready=ready)

    if reuse:
        frozen = knowledge.KnowledgeResult(original, failed)
        facts = jax.lax.cond(jnp.any(changed), project, lambda: frozen)
    else:
        facts = project()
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
    selected = jax.tree.map(observer, ordinary)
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

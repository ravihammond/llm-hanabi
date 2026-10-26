# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Prepare one shared acting-observer bank after a possible clue response."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import hsm_types, knowledge, lifecycle, scope_recovery


class PreparedClues(NamedTuple):
    """Keep original priorities beside shared prospective supplier knowledge."""

    state: hsm_types.HSMState
    prepared: knowledge.PreparedContext
    original_ready: hsm_types.ReadyFacts


def prepare(state, authority, active, topology, observer_ids=None):
    """Prepare one reusable clue context after passing old response windows.

    Args:
        state: Original ready boundaries for a bounded game tile.
        authority: Matching physical authorities before the proposed action.
        active: Real clue-availability questions, excluding padded jobs.
        topology: Fixed player and hand geometry.
        observer_ids: None for all observers, or actual actor seats [B, 1].

    Returns:
        Passed original records, prepared observer facts, and pre-pass priorities.
    """
    # Passing a response changes old obligations before any candidate is read.
    # The original cached facts still decide priority and Two Save readiness.
    original = state.ready
    games = jnp.arange(state.hand_card_ids.shape[0])[:, None]

    def select(values):
        """Keep the actual actor's old observer row with its singleton axis."""
        # The modeled-owner axis still contains all players in this profile.
        return values[games, observer_ids]

    if observer_ids is not None:
        original = jax.tree.map(select, original)
    passed = lifecycle.pass_clue_response(state, authority, active, topology)
    context = knowledge.prepare_context(passed, authority, topology, observer_ids)
    # A hypothetical response cannot revive assumptions withdrawn at this
    # boundary. Only a real later boundary reconsiders the original records.
    context = scope_recovery.repair(context, original.simplified)
    facts = knowledge.project_ready(context, passed.clues, topology)
    context = scope_recovery.repair(context, facts.ready.simplified)
    passed = passed.replace(ready=facts.ready, unresolved=passed.unresolved | facts.unresolved)
    return PreparedClues(passed, context, original)


def prepare_actor(state, authority, active, topology):
    """Prepare the one acting-observer profile shared by alternative clues."""
    # Selected clues use the identical producer with its full-observer profile.
    actors = jnp.argmax(authority.cur_player_idx, axis=-1)[:, None]
    return prepare(state, authority, active, topology, actors)

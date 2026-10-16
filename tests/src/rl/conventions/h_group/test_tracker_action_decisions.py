"""Preserve narrow card decisions from declared current rule premises."""

import dataclasses

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import card_rules, discard_rules
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import record_support, scenario_support


def _original_card_decision_inputs():
    """Declare the original known, unresolved, future and required card cases.

    Returns:
        Current immutable rule inputs for four independent decision frames.
    """
    # Source action_decisions181 supplies completed facts, rather than admitting
    # clues. Keep those same premises at the current shared card-rule boundary.
    raw = scenario_support.arranged_authority(
        2, {0: (5, 10, 15, 20, 1), 1: (0, 6, 11, 16, 21)})
    authority = jax.tree.map(lambda value: jnp.broadcast_to(value, (4,) + value.shape), raw)
    authority = authority.replace(info_tokens=jnp.zeros_like(authority.info_tokens))
    state = record_support.prepared_state(2, 4)
    support = state.ready.support_masks.at[:, 0, 0, 0].set(
        jnp.asarray((32, 2 | (1 << 21), 2, 32), jnp.uint32))
    replies = state.ready.ready_masks.at[3, 0, 0, 0, 2].set(32)
    return state.replace(
        unresolved=jnp.asarray((False, True, False, False)),
        ready=state.ready.replace(support_masks=support, ready_masks=replies)), authority


@pytest.mark.jax
@pytest.mark.parametrize("playing", (True, False), ids=("play", "discard"))
@pytest.mark.parametrize("enabled", (True, False), ids=("legal", "disabled"))
def test_original_card_decisions_keep_uncertainty_and_required_priorities(playing, enabled):
    """Keep all four original card verdicts for each requested operation.

    Args:
        playing: Request the original card's play instead of its discard.
        enabled: Whether the authority enables the original requested action.
    """
    # Each frame asks only for the original first card. The last frame's actual
    # required response permits its play while still preventing its discard.
    state, authority = _original_card_decision_inputs()
    actions = jnp.full((4, 1), 5 if playing else 0, jnp.int32)
    legal = jnp.full((4, 1), enabled, jnp.bool_)
    topology = Topology.standard(2)
    if playing:
        answer = card_rules.classify_plays(state, authority, actions, legal, topology)
    else:
        answer = discard_rules.classify_discards(
            state, authority, actions, legal, jnp.asarray((True, False, False, False)),
            jnp.asarray((False, True, False, False)), topology)
    if not enabled:
        assert all(not bool(jnp.any(value)) for value in jax.tree.leaves(answer))
        return
    assert answer.follows[:, 0].tolist() == (
        [True, False, False, True] if playing else [False, False, True, False])
    assert answer.violations[:, 0].tolist() == (
        [False, False, True, False] if playing else [True, False, False, True])
    assert answer.unresolved[:, 0].tolist() == [False, True, False, False]
    assert not bool(jnp.any(answer.capacity_overflow))
    assert [field.name for field in dataclasses.fields(answer)] == [
        "follows", "violations", "capacity_overflow", "unresolved"]

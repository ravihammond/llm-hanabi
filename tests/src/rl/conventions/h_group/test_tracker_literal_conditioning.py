"""Apply public literal constraints before interpreting the newly clued cards."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import knowledge
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import scenario_support


_prepare = jax.jit(knowledge.prepare_ready, static_argnums=2)


@pytest.mark.jax
def test_literal_rank_constraints_apply_before_semantic_focus_meanings():
    """Force original Y2 only after the two other cards consume both R2 copies."""
    # Source semantic_examples504 directly supplied these unary premises. This
    # valid deal realizes them: the recipient really holds Y2, R2, R2, B3, B4.
    # Their source restriction is a declared component, not an invented history.
    scenario = scenario_support.Scenario(
        2, {0: (0, 5, 10, 15, 20), 1: (6, 1, 1, 22, 23)})
    original = scenario.state.replace(literal_masks=(
        scenario.state.literal_masks.at[0, 5:8].set(
            jnp.asarray((66, 6, 10), jnp.uint32))))
    prepared = _prepare(original, scenario.authority, Topology.standard(2))
    assert prepared.unresolved.tolist() == [False]
    scenario.state = original.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    assert scenario.state.literal_masks[0, 5:8].tolist() == [66, 6, 10]

    # The actual rank-two event applies its positive and negative information
    # even when convention admission separately judges a bad side touch.
    selected = scenario.advance(16)
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]
    assert scenario.state.literal_masks[0, 5:8].tolist() == [66, 2, 2]
    twos = sum(1 << identity for identity in range(1, 25, 5))
    assert not int(scenario.state.literal_masks[0, 8]) & twos
    assert not int(scenario.state.literal_masks[0, 9]) & twos

    # Ordinary copy capacity supplies the shared consequence. No particular
    # matching, interpretation row or chosen witness is part of the contract.
    assert scenario.state.ready.grounded_masks[0, :, 1, :3].tolist() == [
        [64, 2, 2], [64, 2, 2]]
    assert original.literal_masks[0, 5:8].tolist() == [66, 6, 10]

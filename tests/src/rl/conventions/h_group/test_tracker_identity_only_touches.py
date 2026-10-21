"""Retain identity-only touch evidence without inventing useful promises."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import hsm_types, knowledge, provenance, records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.conventions.h_group.record_support import touch_only_plan


@jax.jit
def _retained_facts(state, authority):
    """Read inserted touch records through shared chronological preparation.

    Args:
        state: Current tracker containing the original component premises.
        authority: Matching real physical boundary with observer-masked hands.

    Returns:
        Retained identity masks, positive evidence, promises and dependencies.
    """
    # Use every real observer column so weaker evidence stays local to its view.
    topology = Topology.standard(state.hand_card_ids.shape[1])
    return knowledge.prepare_context(state, authority, topology).base


@pytest.mark.jax
def test_identity_only_touch_retains_restriction_and_reader_dependencies():
    """Separate identity restrictions from weak and strong usefulness."""
    # All observers retain R1/R2; only the latter two receive positive evidence.
    scenario = scenario_support.Scenario(
        3, {0: (0, 6, 12, 17, 22), 1: (2, 8, 13, 18, 23),
            2: (3, 9, 14, 19, 24)})
    state = scenario.state
    masks = ((3, 0, 0, 0, 0),) * 3
    strengths = ((0, 0, 0, 0, 0), (1, 0, 0, 0, 0), (2, 0, 0, 0, 0))
    plan = touch_only_plan(state, masks, strengths)
    reader = provenance.card_bits(jnp.asarray(6, jnp.int32))
    plan = plan.replace(touch_dependencies=plan.touch_dependencies | reader)
    inserted = records.insert(state, plan, plan.classification.follows)
    facts = _retained_facts(inserted, scenario.authority)

    # The reader certificate must survive even without a useful-copy promise.
    assert facts.raw[0, :, 0].tolist() == [3, 3, 3]
    assert facts.positive[0, :, 0].tolist() == [0, 3, 3]
    assert facts.strong[0, :, 0].tolist() == [False, False, True]
    assert facts.dependencies[0, :, 0].tolist() == [[65, 0]] * 3
    assert facts.retained.tolist() == [[True, True, True]]
    assert facts.raw[0, :, 1].tolist() == [hsm_types.FULL_IDENTITY_MASK] * 3


@pytest.mark.jax
def test_identity_only_narrowing_preserves_earlier_meanings_and_readers():
    """Narrow an identity while preserving earlier useful evidence."""
    # The first record establishes a strong R1/R2 and an unrelated weak Y1/Y2.
    scenario = scenario_support.Scenario(
        3, {0: (0, 6, 12, 17, 22), 1: (2, 8, 13, 18, 23),
            2: (3, 9, 14, 19, 24)})
    state = scenario.state
    first = touch_only_plan(state, ((3, 96, 0, 0, 0),) * 3,
                            ((2, 1, 0, 0, 0),) * 3)
    old_reader = provenance.card_bits(jnp.asarray(6, jnp.int32))
    first = first.replace(
        touch_dependencies=first.touch_dependencies | old_reader)
    inserted = records.insert(state, first, first.classification.follows)
    before = _retained_facts(inserted, scenario.authority)

    # A later identity-only restriction learns R1 and adds its own reader.
    later = touch_only_plan(inserted, ((1, 0, 0, 0, 0),) * 3,
                            ((0, 0, 0, 0, 0),) * 3)
    new_reader = provenance.card_bits(jnp.asarray(7, jnp.int32))
    later = later.replace(
        touch_dependencies=later.touch_dependencies | new_reader)
    inserted = records.insert(inserted, later, later.classification.follows)
    after = _retained_facts(inserted, scenario.authority)

    # Identity support meets both records; positive evidence keeps its source.
    assert after.raw[0, :, :2].tolist() == [[1, 96]] * 3
    assert after.positive.tolist() == before.positive.tolist()
    assert after.strong.tolist() == before.strong.tolist()
    assert after.dependencies[0, :, 0].tolist() == [[193, 0]] * 3
    assert (after.dependencies[:, :, 1:].tolist()
            == before.dependencies[:, :, 1:].tolist())
    assert after.raw[:, :, 1:].tolist() == before.raw[:, :, 1:].tolist()

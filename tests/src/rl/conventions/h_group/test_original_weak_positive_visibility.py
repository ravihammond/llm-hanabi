"""Keep the original visible weak-positive contradiction observer-specific."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import knowledge, provenance
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import record_support, scenario_support


def _seeded_visible_weak_fact(compatible):
    """Keep the original visible Cathy card and Alice-only weak touch.

    Args:
        compatible: Include the actual visible identity alongside its next identity.

    Returns:
        Declared weak input, genuine seed31 authority and visible identity word.
    """
    # Only Cathy10 is read physically. It is visible outside both concealed
    # hands in Alice's SELF and Alice/Bob frames, as in the archived fixture.
    _, boundary = scenario_support.environment(3).reset(jax.random.PRNGKey(31))
    identity = int(jnp.argmax(boundary.player_hands[2, 0].reshape(-1)))
    actual = 1 << identity
    word = (1 << ((identity + 1) % 25)) | (actual if compatible else 0)
    authority = jax.tree.map(lambda value: value[None], boundary)
    state = record_support.prepared_state(3)
    bank = state.clues

    # This is the original supplied component fact, rather than a claim of
    # public clue admission. Strength1 keeps it weak in every current consumer.
    bank = bank.replace(count=bank.count.at[0].set(1),
        touched_card_ids=bank.touched_card_ids.at[0, 0, 0].set(10),
        accepted=bank.accepted.at[0, 0, 0].set(True),
        touch_masks=bank.touch_masks.at[0, 0, 0, 0].set(word),
        touch_strength=bank.touch_strength.at[0, 0, 0, 0].set(1),
        touch_dependencies=bank.touch_dependencies.at[0, 0, 0, 0].set(
            provenance.card_bits(jnp.int32(10))))
    return state.replace(clues=bank), authority, actual


@pytest.mark.jax
@pytest.mark.parametrize("compatible", (True, False), ids=("compatible", "contradicted"))
def test_original_visible_weak_positive_failure_stays_with_its_observer(compatible):
    """Retain the weak contradiction without copying it to other observers.

    Args:
        compatible: Whether Alice's original weak word admits visible Cathy10.
    """
    # Both controls use the same actual seeded deal. Only Alice accepts this
    # weak fact; Bob and Cathy must retain their own independently valid scopes.
    state, authority, actual = _seeded_visible_weak_fact(compatible)
    original = [np.asarray(value).copy() for value in jax.tree.leaves(state)]
    assert state.hand_card_ids[0, 2, 0].item() == 10
    assert state.clues.accepted[0, :, 0].tolist() == [True, False, False]
    assert state.clues.touch_strength[0, :, 0, 0].tolist() == [1, 0, 0]
    assert not bool(state.clues.play_routes.alive.any())
    assert not bool(state.clues.save_routes.alive.any())
    topology = Topology.standard(3)
    context = knowledge.prepare_context(state, authority, topology)
    assert bool(context.physical.feasible.all())
    assert context.base.retained.tolist() == [[True, False, False]]
    assert not bool(context.base.strong.any())
    assert not bool(context.inputs.hidden[0, 0, 1, 10])
    assert int(context.inputs.ground[0, 0, 1, 10]) == actual
    assert int(context.support[0, 0, 1, 10]) == (actual if compatible else 0)
    assert context.feasible.tolist() == [
        [[compatible] * 3, [True] * 3, [True] * 3]]

    # Publication withholds every failed semantic field while leaving literal
    # Grounded and the other observers' physical possibilities available.
    result = knowledge.project_ready(context, state.clues, topology)
    assert result.unresolved.tolist() == [not compatible]
    np.testing.assert_array_equal(result.ready.grounded_masks,
                                  context.physical.grounded_masks)
    np.testing.assert_array_equal(result.ready.support_masks[0, 1:],
                                  result.ready.grounded_masks[0, 1:])
    if not compatible:
        for field in ("support_masks", "good_touch_masks", "duplicated_masks",
                      "role_masks", "ready_masks", "condition_flags", "required_masks"):
            assert not bool(getattr(result.ready, field)[0, 0].any()), field
    for before, after in zip(original, jax.tree.leaves(state), strict=True):
        np.testing.assert_array_equal(before, after)

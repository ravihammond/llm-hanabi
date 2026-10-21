"""Keep predicted identities separate from their changing usefulness."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import knowledge, records
from rl.conventions.h_group.game_topology import Topology
from rl.conventions.h_group.inspection_boundary import PredictedNoteKind
from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.conventions.h_group.record_support import touch_only_plan


@jax.jit
def _prepare_ready(state, authority):
    """Prepare inserted premises through the ordinary next-boundary contract.

    Args:
        state: Tracker retaining the declared prediction-only clue record.
        authority: Matching genuine three-player physical boundary.

    Returns:
        Prepared card facts and the production calculation status.
    """
    # Prediction records use the same preparation as every selected transition.
    return knowledge.prepare_ready(state, authority, Topology.standard(3))


def _duplicate_prediction():
    """Add a declared R1 prediction after a real independent-copy history.

    Returns:
        The genuine scenario and the ordinal of its prediction-only record.
    """
    # Public color and rank clues identify both R1 copies. Alice's original
    # remains literal-only while Bob's independent copy establishes duplication.
    game = scenario_support.Scenario(
        3, {0: (0, 6, 11, 16, 21), 1: (0, 7, 12, 17, 22),
            2: (5, 8, 13, 18, 23)}, draws=(24,))
    for action in (10, 15, 20, 20, 25):
        update = game.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == game.state.unresolved.tolist() == [False]

    # Supply only a prediction at the approved record seam. It must not become
    # another identity restriction, positive touch or useful-copy guarantee.
    group = int(game.state.clues.count[0])
    empty = (0, 0, 0, 0, 0)
    foreign = (empty, (1, 0, 0, 0, 0), (1, 0, 0, 0, 0))
    plan = touch_only_plan(game.state, foreign, (empty,) * 3)
    plan = plan.replace(
        predicted_touch_masks=plan.touch_masks,
        touch_masks=jnp.zeros_like(plan.touch_masks),
        touch_dependencies=jnp.zeros_like(plan.touch_dependencies))
    inserted = records.insert(game.state, plan, plan.classification.follows)
    prepared = _prepare_ready(inserted, game.authority)
    assert prepared.unresolved.tolist() == [False]
    game.state = inserted.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    return game, group


@pytest.mark.jax
@pytest.mark.parametrize(
    ("supplier_action", "expected_kind"),
    ((0, PredictedNoteKind.USEFUL), (5, PredictedNoteKind.TRASH)),
    ids=("supplier-discarded", "supplier-played"),
)
def test_prediction_identity_survives_supplier_departure_until_its_card_leaves(
    supplier_action, expected_kind,
):
    """Reclassify one original prediction without lending it to a replacement.

    Args:
        supplier_action: Bob discards or successfully plays his independent R1.
        expected_kind: The resulting usefulness of Alice's retained R1 prediction.
    """
    # A duplicate prediction must remain visible beside a nonempty truthful note.
    game, group = _duplicate_prediction()
    stored = np.asarray(game.state.clues.predicted_touch_masks[0, :, group]).copy()
    before = game.inspect_cards()
    assert int(before.note_identities[0, 0, 0]) == 1
    assert int(before.predicted_note_masks[0, 0, 0]) == 1
    assert int(before.predicted_note_kinds[0, 0, 0]) == PredictedNoteKind.DUPLICATED

    # Passing Cathy and Alice lets the real authority remove Bob's original.
    # A discard restores usefulness; a successful play makes that rank Trash.
    for action in (20, 10, supplier_action):
        update = game.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == game.state.unresolved.tolist() == [False]
    current = game.inspect_cards()
    assert int(game.state.hand_card_ids[0, 0, 0]) == 0
    assert int(current.predicted_note_masks[0, 0, 0]) == 1
    assert int(current.predicted_note_kinds[0, 0, 0]) == expected_kind
    assert bool(current.observer_sees_trash[0, 0, 0]) is (supplier_action == 5)
    assert not bool(game.state.ready.good_touch_masks[0, :, 0, 0].any())

    # Removing Alice's own original ends its note, while immutable old records
    # remain available and the replacement receives a fresh stable reference.
    for action in (20, 0):
        update = game.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == game.state.unresolved.tolist() == [False]
    assert not bool((game.state.hand_card_ids == 0).any())
    assert int(game.state.hand_card_ids[0, 0, -1]) == 16
    assert not bool(game.inspect_cards().predicted_note_masks.any())
    np.testing.assert_array_equal(
        game.state.clues.predicted_touch_masks[0, :, group], stored)

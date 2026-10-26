"""Keep the original seed-zero connection facts through one real continuation."""

import pytest

from rl.conventions.h_group import card_rules
from rl.hsm_profiler import boundary_inspection
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    advance_following, assert_runtime_complete, runtime_for,
)


@pytest.fixture(scope="module")
def original_connection_boundaries():
    """Keep four original boundaries from one genuinely advanced game.

    Returns:
        Immutable returned states and the two requested canonical reports.
    """
    # The first nineteen actions are shared by both old mixed-view examples.
    # The final actual Rank3 clue is the reported side-touch counterexample.
    actions = (28, 7, 9, 4, 14, 46, 4, 12, 5, 26, 16, 5, 0, 7,
               4, 23, 31, 6, 2, 7, 29, 7, 5, 2, 13, 0, 40)
    runtime = runtime_for(5)
    runtime.reset(0)
    states, reports = {}, {}
    for boundary, action in enumerate(actions, start=1):
        advance_following(runtime, (action,))
        assert_runtime_complete(runtime)
        if boundary in (5, 8, 19, 27):
            states[boundary] = runtime.state
        if boundary in (8, 19):
            reports[boundary] = runtime.inspect()
    physical = boundary_inspection.batch(runtime.authority)
    return states, reports, int(card_rules.dead_mask(physical)[0])


@pytest.mark.jax
def test_original_yellow_prompt_excludes_the_known_duplicate_alternative(
        original_connection_boundaries):
    """Respect Donald's original yellow knowledge before the genuine Y4 clue.

    Args:
        original_connection_boundaries: Shared real states and requested reports.
    """
    # Source mixed_connection_views17 first preserves Bob's established Y2.
    # Donald's other yellow card has no borrowed Y2 Prompt before the new Y4.
    states, reports, _ = original_connection_boundaries
    facts = states[5].ready
    assert int(facts.role_masks[0, 3, 1, 0, 0]) == 64
    assert int(facts.good_touch_masks[0, 3, 3, 1]) == 896
    assert int(facts.role_masks[0, 3, 3, 1, 1]) == 0

    # The subsequent actual Y4 clue legitimately supplies a ready Y3 Prompt.
    # Its owner can still give the established, zero-new-value delayed clue.
    report = reports[8]
    donald = report.snapshot["hands"][3]["cards"]
    assert donald[1]["meanings"]["good_touch"] == ["Y3"]
    assert donald[1]["ready"]["prompt"] == ["Y3"]
    assert donald[3]["meanings"]["finesse"] == []
    actions = {row["action_id"]: row for row in report.actions}
    assert actions[5]["follows"] is True
    assert actions[5]["rules"]["prompt_response"]["follows"] is True
    assert report.snapshot["actions_available"] is True
    assert actions[9]["follows"] is True
    assert actions[9]["violations"] is False
    assert actions[9]["rules"]["prompt_response"]["violations"] is False
    assert actions[9]["minimum_value"] is False
    assert report.existing_capacity_overflow is False


@pytest.mark.jax
def test_original_waiting_connector_does_not_expand_the_recipient_fallback(
        original_connection_boundaries):
    """Keep source mixed_connection_views65's genuine R2-only connection.

    Args:
        original_connection_boundaries: Shared real states and requested reports.
    """
    # Emily's already established R1 supplies the real R2 focus. A merely
    # waiting R2 elsewhere cannot manufacture an additional blind connection.
    _, reports, _ = original_connection_boundaries
    clue = next(row for row in reports[19].actions if row["action_id"] == 18)
    assert clue["follows"] is True
    assert clue["finesse_route"] is False
    assert clue["meaning_identities"]["delayed_play"] == ["R2"]


@pytest.mark.jax
def test_original_rank_three_side_touch_preserves_each_connection_scope(
        original_connection_boundaries):
    """Keep sources conditional_side130/175's supplier, focus and side facts.

    Args:
        original_connection_boundaries: Shared real states and requested reports.
    """
    # Donald still allows his original B3 and Emily's G3 after Bob's real clue.
    # Neither side touch turns Donald's own card into a Prompt or a Finesse.
    states, _, dead = original_connection_boundaries
    state = states[27]
    facts = state.ready
    assert int(facts.support_masks[0, 3, 3, 1]) & (1 << 22)
    assert int(facts.good_touch_masks[0, 3, 4, 1]) & 4096
    assert facts.role_masks[0, 3, 3, 1, 1:3].tolist() == [0, 0]
    assert state.capacity_overflow.tolist() == state.unresolved.tolist() == [False]

    # Cathy's own ready G2 supplies Emily's waiting G3. Emily's other touched
    # card is expendable, with identity possibilities separate from useful roles.
    assert int(facts.role_masks[0, 2, 2, 3, 2]) == 2048
    assert int(facts.ready_masks[0, 2, 2, 3, 2]) == 2048
    assert int(facts.good_touch_masks[0, 4, 4, 1]) == 4096
    assert int(facts.role_masks[0, 4, 4, 1, 0]) == 4096
    assert int(facts.ready_masks[0, 4, 4, 1, 0]) == 0
    grounded = int(facts.grounded_masks[0, 4, 4, 2])
    expendable = (grounded & dead) | int(facts.duplicated_masks[0, 4, 4, 2])
    assert grounded != 0 and grounded & ~expendable == 0
    assert int(facts.good_touch_masks[0, 4, 4, 2]) == 0
    assert facts.role_masks[0, 4, 4, 2, :3].tolist() == [0, 0, 0]

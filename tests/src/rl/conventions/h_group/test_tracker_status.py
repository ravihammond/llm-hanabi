"""Keep failed calculations separate from ordinary convention verdicts."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.conventions.h_group import record_support


@pytest.mark.jax
@pytest.mark.parametrize("field", ("capacity_overflow", "unresolved"))
@pytest.mark.parametrize("enabled", (False, True), ids=("masked", "legal"))
def test_stored_calculation_status_never_manufactures_a_verdict(field, enabled):
    """Report a stored failure only for a requested legal action.

    Args:
        field: Operational capacity or unresolved status supplied to this contract.
        enabled: Whether the caller's original action mask enables this query.
    """

    # These are declared status premises. They do not pretend a real game has
    # filled every clue slot, and they cannot manufacture accepted clue evidence.
    scenario = scenario_support.Scenario(
        2, {0: (5, 8, 13, 17, 22), 1: (0, 6, 12, 18, 24)})
    state = scenario.state.replace(**{field: jnp.asarray([True])})
    result = scenario.operations.evaluate(
        state, scenario.authority, jnp.asarray([[5]], jnp.int32),
        jnp.asarray([[enabled]]))

    # An unsuccessful calculation supplies neither permission nor a violation.
    # Masked requests are neutral even when their game carries a stored failure.
    assert result.follows.tolist() == [[False]]
    assert result.violations.tolist() == [[False]]
    assert result.capacity_overflow.tolist() == [[enabled and field == "capacity_overflow"]]
    assert result.unresolved.tolist() == [[enabled and field == "unresolved"]]
    assert getattr(state, field).tolist() == [True]
    assert not hasattr(result, "next_state")


@pytest.mark.jax
def test_hypothetical_full_clue_bank_reports_capacity_without_mutation():
    """Expose a capacity failure without writing a candidate's clue or status."""

    # Declare the current fixed bank's occupied ordinal, replacing the removed
    # Good Touch variant bank. The real boundary still owns deal and legality.
    scenario = scenario_support.Scenario(
        2, {0: (5, 8, 13, 17, 22), 1: (0, 6, 12, 18, 24)})
    scenario.state = scenario.state.replace(clues=scenario.state.clues.replace(
        count=jnp.asarray([hsm_types.MAX_CLUES], jnp.int32)))
    original = [np.asarray(leaf).copy() for leaf in jax.tree.leaves(scenario.state)]
    result = scenario.evaluate((10,))

    # The legal Red clue would need a new record. Inspection reports the full
    # bank and leaves every original record, including its stored flag, intact.
    assert result.follows.tolist() == [[False]]
    assert result.violations.tolist() == [[False]]
    assert result.capacity_overflow.tolist() == [[True]]
    assert result.unresolved.tolist() == [[False]]
    assert scenario.state.capacity_overflow.tolist() == [False]
    for before, after in zip(original, jax.tree.leaves(scenario.state), strict=True):
        np.testing.assert_array_equal(before, after)


@pytest.mark.jax
def test_selected_full_clue_bank_records_failure_without_partial_evidence():
    """Advance the actual public clue while refusing an overflowing insertion."""

    # This tests allocation from a declared full bank, not a fabricated history
    # of sixty-four legal clues in a standard game.
    scenario = scenario_support.Scenario(
        2, {0: (5, 8, 13, 17, 22), 1: (0, 6, 12, 18, 24)})
    scenario.state = scenario.state.replace(clues=scenario.state.clues.replace(
        count=jnp.asarray([hsm_types.MAX_CLUES], jnp.int32)))
    original = scenario.state.clues
    update = scenario.advance(10)

    # The physical clue occurs and its ordinal advances. No trusted group can
    # be partly stored, and a later legal query still reports the failure.
    assert update.follows.tolist() == update.violations.tolist() == [False]
    assert update.capacity_overflow.tolist() == [True]
    assert update.next_state.capacity_overflow.tolist() == [True]
    assert int(scenario.authority.turn[0]) == 1
    assert update.next_state.clues.count.tolist() == [hsm_types.MAX_CLUES + 1]
    expected = original.replace(count=jnp.asarray([hsm_types.MAX_CLUES + 1], jnp.int32))
    for before, after in zip(jax.tree.leaves(expected),
                             jax.tree.leaves(update.next_state.clues), strict=True):
        np.testing.assert_array_equal(before, after)
    assert not bool(jnp.any(update.next_state.ready.good_touch_masks))
    assert not bool(jnp.any(update.next_state.ready.role_masks))
    later = scenario.evaluate((5,))
    assert later.follows.tolist() == later.violations.tolist() == [[False]]
    assert later.capacity_overflow.tolist() == [[True]]


@pytest.mark.jax
@pytest.mark.parametrize(
    "support,possible_reply,incomplete,enabled,expected",
    ((1, False, False, True, (True, False, False)),
     (2, False, False, True, (False, True, False)),
     (2, True, True, True, (False, False, True)),
     (2, True, True, False, (False, False, False)),
     (1 << 21, False, False, True, (False, True, False)),
     (1 << 21, False, True, True, (False, False, True)),
     (0, False, False, True, (False, False, True))),
    ids=("known", "absent", "unproved-finesse", "illegal",
         "outside-playable", "incomplete-outside", "empty-evidence"))
def test_permission_status_requires_nonempty_completed_evidence(
        support, possible_reply, incomplete, enabled, expected):
    """Keep the original known, absent, unresolved and illegal permission laws.

    Args:
        support: Declared original card possibilities for this rule contract.
        possible_reply: Original possible Finesse without a compulsory certificate.
        incomplete: Explicit current operational uncertainty supplied to the rule.
        enabled: Whether the authority enables this requested play.
        expected: Independently expected Follow, Violation and unresolved result.
    """
    # Sources query_results14/76 originally supplied Truth premises. Current
    # records express those premises without recreating their interval lattice.
    scenario = scenario_support.Scenario(
        2, {0: (0, 5, 10, 15, 20), 1: (1, 6, 11, 16, 21)})
    state = record_support.prepared_state(2)
    ready = state.ready.replace(
        support_masks=state.ready.support_masks.at[0, 0, 0, 0].set(support),
        role_masks=state.ready.role_masks.at[0, 0, 0, 0, 2].set(
            support if possible_reply else 0))
    state = state.replace(ready=ready, unresolved=jnp.asarray([incomplete]))

    # A merely possible named role supplies no response permission. Empty or
    # unfinished evidence is neutral, while completed future support rejects.
    answer = scenario.operations.evaluate(
        state, scenario.authority, jnp.asarray([[5]], jnp.int32),
        jnp.asarray([[enabled]]))
    for field, value in zip(("follows", "violations", "unresolved"), expected):
        assert getattr(answer, field).tolist() == [[value]]
    assert answer.capacity_overflow.tolist() == [[False]]
    assert not bool(jnp.any(state.ready.ready_masks[0, 0, 0, 0]))
    assert not bool(jnp.any(state.ready.duplicated_masks[0, 0, 0, 0]))

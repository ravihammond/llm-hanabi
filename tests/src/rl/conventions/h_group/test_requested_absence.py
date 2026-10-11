"""Ask exact supplier-absence questions for only the requested cards."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group.grouped_query_cache import QueryDemand
from tests.src.rl.conventions.h_group import test_redundancy_projection as cases
from tests.src.rl.conventions.h_group import test_grouped_omission_reuse as owner_cases


def _ordinary_query():
    """Build an ordinary public query with three independently uncertain cards.

    Returns:
        Canonical bank, literal frame and witness, visible hands, Trash and owner.
    """
    # Each uncertain card may be R1, R2 or R3; two further slots are literal R4/R5.
    state, grid, literal, physical, unreachable = cases._projection_inputs(
        cases._Case("requested-absence"),
    )
    grid, literal = jax.tree.map(lambda value: value[:, :, :1], (grid, literal))
    bank = grouped_grounding.prepare_query_bank(state, jnp.int32(0), jnp.int32(0))
    return bank, grid, literal, physical, unreachable, jnp.int32(0)


@pytest.mark.jax
def test_requested_absence_preserves_order_and_rejects_missing_positions():
    """Return only requested answers, keeping invalid and absent cards empty."""
    # Asking out of order must preserve the requested order, including duplicates.
    targets = jnp.asarray([2, 4, 0, 2, -1, 9, 50], jnp.int32)
    result = grouped_grounding.repair_query_frame(
        *_ordinary_query(), target_positions=targets,
    )

    # No other card independently supplies the uncertain identities or this R5.
    np.testing.assert_array_equal(result.useful_masks, [7, 16, 7, 7, 0, 0, 0])


@pytest.mark.jax
def test_no_requested_cards_omits_unneeded_supplier_results():
    """Accept an empty request without gathering a target or solving a question."""
    # A caller can legitimately have no useful-card questions at this boundary.
    result = grouped_grounding.repair_query_frame(
        *_ordinary_query(), target_positions=jnp.empty((0,), jnp.int32),
    )

    # The public query marks an unrequested comparison as absent, rather than
    # publishing impossible-card answers that no caller requested.
    assert result.useful_masks is None


@pytest.mark.jax
def test_omitted_query_returns_only_the_requested_card_comparison():
    """Keep a complete owner proof while requesting one useful-card answer."""
    # A visible Y1 is already a strong supplier. The hidden target may still be
    # Y1 physically, but cannot independently supply another useful Y1.
    inputs = owner_cases._literal_choice_inputs("visible")
    target = inputs[0].hand_card_ids[0, 0, 0]
    result = grouped_grounding.repair_query_frame(
        *inputs, omitted_card_id=target, 
        target_positions=jnp.asarray([0], jnp.int32),
    )

    # Its three other literal possibilities remain useful; no other target is asked.
    assert bool(result.grounding.feasible)
    assert not bool(result.overflow)
    assert int(result.grounding.identity_masks[0]) == 39
    np.testing.assert_array_equal(result.useful_masks, [7])


@pytest.mark.jax
def test_omitted_card_result_contains_its_comparison_and_overflow_only():
    """Expose the small result consumed by the owner omission schedule."""
    # Ask about the same hidden card whose visible Y1 supplier makes it redundant.
    inputs = owner_cases._literal_choice_inputs("visible")
    result = grouped_grounding.repair_query_frame(
        *inputs, omitted_card_id=inputs[0].hand_card_ids[0, 0, 0],
        demand=QueryDemand.OMITTED_TARGET, target_positions=jnp.asarray([0], jnp.int32),
        self_hand_size=inputs[0].hand_card_ids.shape[-1],
    )

    # The caller needs these two identity masks and completeness, not owner notes.
    assert int(result.possible) == 39
    assert int(result.useful) == 7
    assert not bool(result.overflow)
    assert [leaf.shape for leaf in jax.tree.leaves(result)] == [(), (), ()]

"""Reuse immutable frame facts without reusing target-dependent conclusions."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group.grouped_query_cache import QueryDemand
from tests.src.rl.conventions.h_group import test_grouped_omission_reuse as cases


@pytest.mark.jax
def test_prepared_facts_allow_an_omitted_guard_to_reopen_literal_possibilities():
    """Share preparation while keeping each target's own reasoning independent."""
    # The normal guard says R1. Removing that card's claim must start from its
    # original R1/R2/R3/Y1 possibilities, even when preparation is shared.
    inputs = cases._literal_choice_inputs("guard")
    bank, frame, _, physical, _, _ = inputs
    prepared = grouped_grounding.prepare_frame_facts(bank, frame, physical)
    normal = grouped_grounding.repair_query_frame(
        *inputs, demand=QueryDemand.SELF_SUPPORT, prepared=prepared,
        self_hand_size=bank.hand_card_ids.shape[-1],
    )
    omitted = grouped_grounding.repair_query_frame(
        *inputs, omitted_card_id=bank.hand_card_ids[0, 0, 0], prepared=prepared,
        demand=QueryDemand.OMITTED_TARGET, target_positions=jnp.asarray([0], jnp.int32),
        self_hand_size=bank.hand_card_ids.shape[-1],
    )

    # The visible Y1 remains an independent supplier in both questions. Sharing
    # its facts must neither restore Y1's usefulness nor keep the omitted R1 guard.
    assert int(normal.grounding.identity_masks[0]) == 1
    assert int(omitted.possible) == 39
    assert int(omitted.useful) == 7
    assert not bool(normal.overflow | omitted.overflow)
    assert int(bank.variant_guard_masks[0, 0, 0]) == 1

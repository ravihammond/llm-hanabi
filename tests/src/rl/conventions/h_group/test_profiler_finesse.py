# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve ambiguous-clue connections and conditional finesse ownership."""


import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import semantic_model
from rl.hsm_profiler import report_text
from tests.src.rl.hsm_profiler import (
    profiler_test_support as profiler_cases,
)
from tests.src.rl.conventions.h_group import (
    finesse_connection_test_support as finesse_cases,
)
from tests.src.rl.conventions.h_group.finesse_boundary_test_support import (
    _red_clue_boundary,
)
from tests.src.rl.hsm_profiler.finesse_report_test_support import _profile_current_boundary


@pytest.mark.jax
def test_profiled_ambiguous_clue_reports_a_finesse_connection() -> None:
    """Explain Alice's accepted red clue as a finesse with a pending responder."""
    # Three visible R1 positions support Emily's R2 before anyone must respond.
    machine, authority, state = finesse_cases.three_responder_boundary()
    profiled = jax.jit(
        semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
    )(
        state,
        authority,
        jnp.asarray([[23]], dtype=jnp.int32),
        jnp.asarray([[True]]),
        topology=machine.topology,
    )

    # Pending ownership changes response timing while retaining Finesse meaning.
    assert profiled.result.follows.tolist() == [[True]]
    assert profiled.result.violations.tolist() == [[False]]
    assert profiled.evidence.finesse_route.tolist() == [[True]]
    assert profiled.evidence.prompt_route.tolist() == [[False]]
    assert profiled.evidence.direct_route.tolist() == [[False]]


@pytest.mark.jax
def test_profiled_clue_retains_the_conditional_owner_and_blocking_card() -> (
    None
):
    """Carry Bob's actual conditional inference through one profiler call."""
    # The actual clue transition supplies the connection shown in the report.
    topology, authority, state = _red_clue_boundary()
    report = _profile_current_boundary(topology, authority, state)
    belief = next(
        row
        for row in report.beliefs
        if row["seat"] == 3 and row["hand_slot"] == 3
    )

    # Donald's possible R1 stays paired with Cathy's original blocking card.
    note = profiler_cases.note(belief, "Conditional Finesse")
    assert note == {
        "label": "Conditional Finesse",
        "identity_mask": 1,
        "possibilities": "R1",
        "condition": {
            "kind": "non_response",
            "card_id": int(state.hand_card_ids[0, 2, 3]),
            "seat": 2,
            "hand_slot": 3,
        },
    }
    assert "  Conditional Finesse: R1 if Cathy does not play card 3" in (
        report_text.render_boundary(report)
    )
    assert all(not action["finesse_blocked"] for action in report.actions)
    assert report.hsm_call_count == 1

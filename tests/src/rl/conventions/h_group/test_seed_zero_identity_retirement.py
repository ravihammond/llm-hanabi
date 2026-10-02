# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Diagnose the first approved-boundary change after public identity retirement."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import play_semantics
from rl.hsm_profiler import boundary_inspection
from rl.hsm_profiler import configuration
from rl.hsm_profiler import runtime as runtime_lib
from tests.src.rl.conventions.h_group import semantic_test_fixtures as cases


@pytest.mark.jax
def test_first_play_preserves_established_rank_two_connection_alternatives():
    """Keep the approved early rank-two clue meanings after Bob plays G1."""
    # These are the exact first two accepted actions in the approved seed-zero
    # game. Reading the canonical snapshot exercises the live production path.
    runtime = runtime_lib.BoundaryRuntime(configuration.parse_args(
        ["--inspect-boundary", "--num-players", "5", "--seed", "0"]
    ))
    for action in (28, 7):
        runtime.advance(action)
    snapshot = runtime.snapshot()
    actions = {row["action_id"]: row for row in snapshot["actions"]}

    # Cathy can clue rank two to Donald (29) or Bob (44). The approved facts
    # distinguish established delayed connections from new Prompt requests.
    observed = {
        "donald_prompt": actions[29]["prompt_route"],
        "bob_prompt": actions[44]["prompt_route"],
        "bob_delayed": actions[44]["meaning_identities"]["delayed_play"],
    }
    assert observed == {
        "donald_prompt": False,
        "bob_prompt": False,
        "bob_delayed": ["R2", "Y2", "W2", "B2"],
    }
    views, _ = cases.project_views(
        runtime.state, boundary_inspection.batch(runtime.authority),
        jnp.asarray([[0]], jnp.int32), runtime.topology, all_outer=True,
        variant_limit=hsm_types.MAX_OBSERVER_VARIANTS,
    )
    view = jax.tree.map(lambda value: value[0], views)
    reasons = play_semantics.play_reasons(view, view.hand_card_ids[:, 1, 2])
    active = view.variant_active
    # G1 remains a supported physical identity, so strict known playability is
    # false even though the surviving positive rank-one role licenses a play.
    assert bool(jnp.all(~active | ((view.semantic_identity_masks[:, 1, 2] & (1 << 10)) != 0)))
    assert not bool(jnp.any(active & reasons.known_playable))
    assert bool(jnp.all(~active | reasons.good_touch_playable))


@pytest.mark.jax
def test_independent_play_keeps_every_observers_save_explanation():
    """Preserve each observer when a Good Touch play also answers a Prompt."""
    runtime = runtime_lib.BoundaryRuntime(configuration.parse_args(
        ["--inspect-boundary", "--num-players", "5", "--seed", "3"]
    ))
    for action in (43, 29, 12, 5, 4, 47, 0, 2, 29, 4):
        runtime.advance(action)

    # Emily's R1 play has an independent Good Touch explanation. It cannot
    # force her other card to be R2 and invalidate observers who see its W2.
    views, _ = cases.project_views(
        runtime.state, boundary_inspection.batch(runtime.authority),
        jnp.asarray([[0]], jnp.int32), runtime.topology, all_outer=True,
        variant_limit=hsm_types.MAX_OBSERVER_VARIANTS,
    )
    assert [bool(jnp.any(views.variant_active[0] & (
        views.outer_observer[0] == owner
    ))) for owner in range(5)] == [True] * 5

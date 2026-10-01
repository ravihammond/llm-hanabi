# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve ordinary clue support when no new useful obligation is introduced."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import clue_promises
from rl.conventions.h_group import copy_grounding


def _ordinary_case(minimum, obligation):
    """Prepare an exact two-hand witness with an existing useful red one.

    Args:
        minimum: Existing required useful-copy count for red one.
        obligation: No added requirement, a useful focus, or retained touch trust.

    Returns:
        Action facts, saved constraints, recipient witness, touches, and focus mask.
    """
    # The target's ambiguous cards share the two remaining physical identities.
    domains = jnp.asarray([[1, 2, 3, 3]], jnp.uint32)
    valid = jnp.ones_like(domains, jnp.bool_)
    capacities = jnp.zeros((1, 25), jnp.int8).at[0, :2].set(2)
    promised = jnp.asarray([[True, False, False, False]])
    upper = jnp.ones((1, 25), jnp.int8)
    minimums = jnp.zeros((1, 25), jnp.int8).at[0, 0].set(minimum)
    recipient = copy_grounding.ground_domains(
        domains, valid, capacities, promised=promised,
        promise_capacities=upper, promise_minimums=minimums,
    )
    grounding = SimpleNamespace(
        program=None,
        recipient_valid=valid, recipient_capacities=capacities,
        recipient_promised=promised, recipient_promise_capacities=upper,
        recipient_promise_minimums=minimums,
    )
    pre = SimpleNamespace(
        action_kind=jnp.asarray([2], jnp.int8),
        active=jnp.asarray([obligation != "retained-touch"]),
        target_player=jnp.asarray([1]), focus_card_id=jnp.asarray([2]),
        view=SimpleNamespace(
            hand_card_ids=jnp.asarray([[[0, 1], [2, 3]]]),
            outer_observer=jnp.asarray([0]),
        ),
    )
    touches = jnp.asarray([[1 if obligation == "retained-touch" else 0, 0]], jnp.uint32)
    focus = jnp.asarray([2 if obligation == "focus" else 0], jnp.uint32)
    return pre, grounding, recipient, touches, focus


def _complete_ordinary_support(pre, grounding, recipient, touches, focus):
    """Calculate the original two repaired groups without a no-op shortcut.

    Args:
        pre: Focus and recipient geometry.
        grounding: Existing copy and useful-promise constraints.
        recipient: Exact unchanged witness supplying both repairs.
        touches: Actual trusted useful-touch obligations.
        focus: Unconditional focus meanings, or zero.

    Returns:
        Supported focus identities and independent useful-touch feasibility.
    """
    # Always construct and repair both original groups, including empty promises.
    filters = jnp.stack((focus, jnp.zeros_like(focus)), axis=1)
    target_local, target_promised = clue_promises._target_promise_masks(
        pre, jnp.broadcast_to(touches[:, None], (1, 2, 2)), filters
    )
    local, promised, _, minimums, capacities = clue_promises._recipient_promise_frame(
        pre, grounding, target_local, target_promised
    )
    repaired = clue_promises._repair_prospective_promises(
        grounding, recipient, local, promised, capacities, minimums
    )
    supported = repaired.identity_masks[:, 0, 2] & focus
    return jnp.where(repaired.feasible[:, 0], supported, 0), repaired.feasible[:, 1]


@pytest.mark.jax
@pytest.mark.parametrize("minimum", (0, 1))
@pytest.mark.parametrize("obligation", ("none", "focus", "retained-touch"))
def test_ordinary_meaning_support_matches_complete_repair(minimum, obligation):
    """Keep positive minima and actual trusted touches through the no-op guard.

    Args:
        minimum: Whether the existing useful red one also has a minimum count.
        obligation: Controlled proposed focus or useful-touch requirement.
    """
    # A retained touch stays meaningful even when the current action is inactive.
    pre, grounding, recipient, touches, focus = _ordinary_case(minimum, obligation)
    expected = _complete_ordinary_support(pre, grounding, recipient, touches, focus)
    actual = jax.jit(lambda: clue_promises._ordinary_meaning_support(
        pre, grounding, recipient, touches, focus
    ))()
    assert all(jnp.array_equal(left, right) for left, right in zip(actual, expected))
    assert bool(actual[1][0]) is (obligation != "retained-touch")

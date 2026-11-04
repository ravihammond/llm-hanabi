"""Reject new duties that would have to establish each other's permissions."""

import numpy as np
import pytest

from tests.src.rl.conventions.h_group.test_connection_chain_policy import (
    _assert_rejected,
    _assert_route,
    _build,
    _card,
    _chain,
    _empty_facts,
    _rank_word,
)
from tests.src.rl.conventions.h_group.test_connection_waiting_policy import (
    _rotate_table,
)


def _two_prerequisites(rank, color, kinds):
    """Place two forward suppliers below a focus of the requested identity.

    Args:
        rank: One-based focus rank, from Three through Five.
        color: Zero-based focus color.
        kinds: Two original supplier premises, as Prompt, Finesse, or Play.

    Returns:
        Original builder facts with independently declared public stacks.
    """
    # The other colors already allow the second prerequisite rank. Only this
    # color needs the first response before the second card could become safe.
    values = _empty_facts(rank)
    heights = np.full(5, rank - 2, np.int32)
    heights[color] = rank - 3
    values["heights"] = heights
    values["playable"] = np.uint32(sum(
        1 << (5 * current + int(height))
        for current, height in enumerate(heights)))
    values["dead"] = np.uint32(sum(
        ((1 << int(height)) - 1) << (5 * current)
        for current, height in enumerate(heights)))
    first = 5 * color + rank - 3
    focus = 5 * color + rank - 1
    values["domain"] = np.uint32(1 << focus)
    _card(values, 16, focus, 1 << focus)

    # A first-stage Prompt still has two useful ranks of its old color clue.
    # A second-stage Prompt retains every color of its old rank clue instead.
    for stage, kind in enumerate(kinds):
        identity = first + stage
        position = 4 * (stage + 1) + (3 if kind == "F" else 0)
        support = ((1 << first) | (1 << (first + 1)) if stage == 0
                   else _rank_word(rank - 1))
        if kind != "P":
            support = (1 << 25) - 1 if kind == "F" else 1 << identity
        _card(values, position, identity, support, protected=kind != "F",
              prior_role=0 if kind == "E" else None)

    return values


def _assert_two_stage_route(result, rank, color, roles, candidates):
    """Check the entire admitted route against its declared original cards.

    Args:
        result: Actual shared-builder result.
        rank: Expected one-based focus rank.
        color: Expected zero-based focus color.
        roles: Expected two active supplier roles.
        candidates: Expected original supplier ID at each active stage.
    """
    # The shared assertion accepts identity offsets for both the focus and
    # first prerequisite, so the same complete checks cover all five colors.
    _assert_route(result, 5 * color + rank, (*roles, 0, 0), candidates,
                  first_rank=5 * color + rank - 2)


@pytest.mark.jax
@pytest.mark.parametrize("rank", (3, 4, 5))
@pytest.mark.parametrize("color", range(5))
@pytest.mark.parametrize("rotation", range(5))
@pytest.mark.parametrize("kinds", ("FP", "PF", "FF"),
                         ids=("finesse-prompt", "prompt-finesse", "two-finesses"))
def test_new_mixed_duties_are_rejected_across_ranks_colors_and_seats(
    rank, color, rotation, kinds,
):
    """Require every companion of a new finesse to be established already.

    Args:
        rank: Focus rank from Three through Five.
        color: Focus color and both prerequisite colors.
        rotation: Clockwise rotation of the entire declared table.
        kinds: Two proposed new response duties in prerequisite order.
    """
    # Bob and Cathy both act before Emily. In the Finesse-Prompt case, the
    # Prompt's complete support and Good Touch become playable only if the
    # proposed finesse is assumed; that assumption cannot admit its own route.
    values = _two_prerequisites(rank, color, kinds)
    _rotate_table(values, rotation)

    _assert_rejected(_build(values))


@pytest.mark.jax
@pytest.mark.parametrize("rank", (3, 4, 5))
@pytest.mark.parametrize("color", range(5))
@pytest.mark.parametrize("rotation", range(5))
@pytest.mark.parametrize("kinds, roles, candidates", (
    ("PP", (2, 2), (4, 8)), ("EF", (1, 3), (4, 11)),
), ids=("ordinary-prompts", "established-then-finesse"))
def test_the_same_forward_geometry_preserves_ordinary_connections(
    rank, color, rotation, kinds, roles, candidates,
):
    """Keep ordinary Prompt chains and an independently anchored finesse.

    Args:
        rank: Focus rank from Three through Five.
        color: Focus color and both prerequisite colors.
        rotation: Clockwise rotation of the entire declared table.
        kinds: Original ordinary Prompts or an established Play and finesse.
        roles: Expected active supplier roles.
        candidates: Expected original cards, unchanged by table rotation.
    """
    # Reuse the rejection matrix's seats and stacks. These allowed meanings
    # prove that a missing response window is not responsible for rejection.
    values = _two_prerequisites(rank, color, kinds)
    _rotate_table(values, rotation)

    _assert_two_stage_route(_build(values), rank, color, roles, candidates)


@pytest.mark.jax
@pytest.mark.parametrize("rank", (3, 4, 5))
@pytest.mark.parametrize("role", (0, 1, 2), ids=("play", "prompt", "finesse"))
@pytest.mark.parametrize("complete", (False, True), ids=("partial", "complete"))
def test_earlier_named_permissions_remain_reusable_after_a_new_blind_stage(
    rank, role, complete,
):
    """Reuse complete earlier duties without upgrading partial permissions.

    Args:
        rank: Focus rank from Three through Five.
        role: Earlier Play, Prompt, or Finesse permission channel.
        complete: Whether that earlier duty covers the whole supported domain.
    """
    # Cathy's second card has an earlier duty independent of Bob's new blind
    # response. Naming just its visible color leaves other supported colors
    # uncovered, so that partial duty cannot certify the whole original window.
    values = _two_prerequisites(rank, 0, "FP")
    values["roles"][8, role] = (
        _rank_word(rank - 1) if complete else 1 << (rank - 2))
    result = _build(values)

    if complete:
        _assert_two_stage_route(result, rank, 0, (3, 1), (7, 8))
    else:
        _assert_rejected(result)


@pytest.mark.jax
@pytest.mark.parametrize("permission", ("knowledge", "good-touch"))
def test_future_knowledge_and_good_touch_cannot_follow_a_new_blind_stage(
    permission,
):
    """Judge later ordinary permission against the actual public stacks.

    Args:
        permission: Complete identity knowledge or qualified Good Touch.
    """
    # Red One is already played. Cathy's Red Three is known, or her only
    # non-Trash Good Touch, but remains unplayable before Bob's new Red Two.
    values = _two_prerequisites(4, 0, "FP")
    support = 4 if permission == "knowledge" else 5
    _card(values, 8, 2, support, protected=True)
    values["good"][8] = 4

    _assert_rejected(_build(values))


@pytest.mark.jax
@pytest.mark.parametrize("role", (0, 1, 2), ids=("play", "prompt", "finesse"))
@pytest.mark.parametrize("later_named", (False, True),
                         ids=("future-known", "earlier-duty"))
def test_a_middle_named_duty_cannot_restart_an_unestablished_prefix(
    role, later_named,
):
    """Keep a missing first stage from borrowing future permission upgrades.

    Args:
        role: Complete earlier permission on the middle prerequisite.
        later_named: Whether the final known card also has an earlier duty.
    """
    # Bob needs a new Red Two finesse. Cathy's earlier Red Three duty remains
    # usable, but cannot make Donald's merely known Red Four independently
    # playable. Giving Donald his own earlier duty supplies the valid control.
    values = _chain("FEE")
    values["roles"][8] = 0
    values["roles"][8, role] = 4
    values["roles"][12] = 0
    if later_named:
        values["roles"][12, 1] = 8
    result = _build(values)

    if later_named:
        _assert_route(result, 5, (3, 1, 1, 0), (7, 8, 12))
    else:
        _assert_rejected(result)

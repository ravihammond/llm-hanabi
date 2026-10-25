"""Keep retired identities separate from independent useful-copy promises."""

from functools import partial

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import knowledge, records, scope_records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import record_support, scenario_support


_context = jax.jit(partial(knowledge.prepare_context, topology=Topology.standard(2)))


def _retired_yellow_records():
    """Declare the original connected R2 and retired Y2 focus alternatives.

    Returns:
        One current local clue group whose original focus is Alice2.
    """
    # The retired Y2 keeps its identity without a useful response obligation.
    # Its R2 sibling requires original Alice0 to supply R1 first.
    bank = records.empty(1, Topology.standard(2))
    old = bank.play_routes
    routes = records.make_play_routes(
        old.identities.at[0, :, 0, :2].set(jnp.asarray((1, 6), jnp.int8)),
        old.alive.at[0, :, 0, :2].set(True),
        old.stage_identity_masks.at[0, :, 0, 0, 0].set(1),
        old.stage_roles.at[0, :, 0, 0, 0].set(1),
        old.candidate_ids.at[0, :, 0, 0, 0, 0].set(0), old.conditional)
    routes = routes.replace(retired=routes.retired.at[0, :, 0, 1].set(True))
    return bank.replace(
        count=bank.count.at[0].set(1), giver=bank.giver.at[0, 0].set(1),
        target=bank.target.at[0, 0].set(0),
        focus_card_ids=bank.focus_card_ids.at[0, :, 0].set(2),
        accepted=bank.accepted.at[0, :, 0].set(True), play_routes=routes)


def _yellow_charge_boundary(independent_focus):
    """Supply independent original touches beside one retired local alternative.

    Args:
        independent_focus: Whether a separate strong touch also promises Alice2.

    Returns:
        Valid physical scenario and context produced from declared current records.
    """
    # Like source conditional_queries57, these are explicit component premises;
    # no public admission is claimed for a contradictory second useful Y2.
    game = scenario_support.Scenario(
        2, {0: (0, 6, 6, 10, 15), 1: (2, 3, 4, 11, 16)})
    words = jnp.asarray((1, 64, 64, 1024, 32768, 4, 8, 16, 2048, 65536), jnp.uint32)
    state = game.state.replace(
        literal_masks=game.state.literal_masks.at[0, :10].set(words),
        clues=_retired_yellow_records())
    masks = (0, 64, 64 if independent_focus else 0, 0, 0)
    strength = (0, 2, 2 if independent_focus else 0, 0, 0)
    plan = record_support.touch_only_plan(state, (masks,) * 2, (strength,) * 2)
    state = records.insert(state, plan, plan.classification.follows)
    game.state = state
    return game, _context(state, game.authority)


def _retired_local_meanings(game, context):
    """Read original alternatives before reducing their shared card facts.

    Args:
        game: Current declared original records and physical authority.
        context: Actual completed observer and owner preparation.

    Returns:
        Native local meanings and the normal projected card facts.
    """
    # The current record grammar keeps distinct R2 and Y2 alternatives. Unlike
    # the old manually duplicated Y2 rows, their identity/role attribution is
    # observable without reintroducing an arbitrary per-interpretation table.
    scope = knowledge.select_inputs(context.inputs, (0, 0, 0))
    routes, saves, focus, _ = scope_records.group_at(game.state.clues, 0, 0, 0)
    local = scope_records.views(routes, saves, focus, scope.raw,
                                scope.original_dependencies, scope)
    projected = knowledge.project_ready(context, game.state.clues, Topology.standard(2))
    return local, projected


@pytest.mark.jax
def test_retired_yellow_focus_does_not_spend_another_useful_copy():
    """Retain the source's retired alternative beside one strong original Y2."""
    # The original focus is literally Y2, leaving its retired interpretation.
    # A separate strong Y2 at original1 must not make that weak identity fail.
    game, context = _yellow_charge_boundary(False)
    assert game.state.clues.focus_card_ids[0, :, 0].tolist() == [2, 2]
    assert context.base.raw[0, :, :3].tolist() == [[1, 64, 64]] * 2
    assert context.base.strong[0, :, 1:3].tolist() == [[True, False]] * 2
    assert context.support[0, 0, 0, :3].tolist() == [1, 64, 64]
    assert bool(context.feasible[0, 0, 0])


@pytest.mark.jax
def test_conflicting_useful_promises_simplify_without_erasing_retired_identity():
    """Withdraw conflicting useful Y2 demands while retaining physical copies."""
    # Source conditional_queries57[independent-positive] adds a separate strong
    # touch to the retired focus. Ending the old role cannot erase this new
    # independent premise from the records. Their joint contradiction instead
    # withdraws the current scope's convention assumptions.
    game, context = _yellow_charge_boundary(True)
    assert game.state.clues.play_routes.retired[0, 0, 0, :2].tolist() == [False, True]
    assert context.base.raw[0, :, :3].tolist() == [[1, 64, 64]] * 2
    assert context.base.strong[0, :, 1:3].tolist() == [[True, True]] * 2
    assert bool(context.feasible[0, 0, 0])
    assert bool(context.simplified[0, 0, 0])
    assert context.support[0, 0, 0, :3].tolist() == [1, 64, 64]
    result = knowledge.project_ready(context, game.state.clues, Topology.standard(2))
    assert result.unresolved.tolist() == [False]
    assert result.ready.grounded_masks[0, 0, 0, :3].tolist() == [1, 64, 64]
    assert result.ready.support_masks.tolist() == result.ready.grounded_masks.tolist()
    assert not bool(result.ready.good_touch_masks.any())
    assert not bool(result.ready.role_masks.any())
    assert not bool(result.ready.ready_masks.any())


@pytest.mark.jax
def test_retired_identity_cannot_certify_its_incompatible_active_sibling():
    """Keep compatible Y2 identity separate from rejected R2's useful role."""
    # Sources conditional_support46/71 retain this one-group attribution law.
    # They do not require the old first-witness must/may gap or query wrapper.
    game, context = _yellow_charge_boundary(False)
    local, projected = _retired_local_meanings(game, context)
    assert local.possible[:2].tolist() == [False, True]
    words = jnp.where(local.possible[:2], local.domains[:2, 2], 0)
    assert words.tolist() == [0, 64]
    assert projected.ready.support_masks[0, 0, 0, 2].item() == 64
    assert projected.ready.good_touch_masks[0, 0, 0, 2].item() == 0
    assert projected.ready.role_masks[0, 0, 0, 2].tolist() == [0] * 6
    assert projected.ready.ready_masks[0, 0, 0, 2].tolist() == [0] * 3

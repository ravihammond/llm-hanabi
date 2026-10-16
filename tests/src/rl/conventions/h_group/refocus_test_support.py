# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Arrange real White histories and explicit existing-role component premises."""

from functools import partial

import jax
import jax.numpy as jnp

from rl.conventions.h_group import knowledge, records
from rl.conventions.h_group.game_topology import Topology

from tests.src.rl.conventions.h_group.scenario_support import Scenario

_prepare_three = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(3)))


def white_prompt_boundary():
    """Reach Alice's actual turn with original W2 and W3 supplier Prompts.

    Returns:
        A genuine three-player scenario carrying only returned tracker evidence.
    """
    # Bob's original W3 is discarded before the original Cathy suppliers are
    # Saved. Only afterward do fresh R1 draws appear beside Alice's known R1.
    game = Scenario(3, {
        0: (0, 5, 11, 15, 22),
        1: (17, 10, 21, 18, 20),
        2: (16, 17, 13, 20, 13),
    }, draws=(6, 0, 0))
    history = (
        (28, False), (0, None), (25, True),
        (26, True), (22, True), (20, True),
        (8, True), (4, None), (25, None),
        (13, True), (8, True), (19, True),
    )

    # Real rejected clues supply literal truth; only the explicitly accepted
    # clues may establish convention sources. Incidental moves presume no trust.
    for action, follows in history:
        result = game.advance(action)
        assert result.capacity_overflow.tolist() == [False]
        assert result.unresolved.tolist() == [False]
        if follows is not None:
            assert result.follows.tolist() == [follows], (action, follows)
            assert result.violations.tolist() == [not follows], (action, follows)
    assert int(game.authority.turn[0]) == len(history)
    return game


def declared_white_finesse_boundary():
    """Supply the existing waiting W3 after real literal prerequisites.

    Returns:
        Real authority with an explicitly declared original W2-Prompt/W3-Finesse.
    """
    # Real public clues protect the other Cathy cards without touching original14.
    # The archived source supplies its old Finesse, rather than generating one:
    # Cathy cannot be a new blind responder between adjacent Alice and Bob.
    game = Scenario(3, {
        0: (0, 5, 11, 15, 22),
        1: (10, 21, 18, 20, 6),
        2: (16, 13, 13, 20, 17),
    }, draws=(0,))
    history = (
        (26, True), (25, True), (20, None),
        (8, True), (4, None), (25, None),
        (17, None), (20, None), (25, None),
    )

    # Keep actual trust for these literal prerequisites. The component record
    # below makes no claim that these moves admitted the supplied blind role.
    for action, follows in history:
        result = game.advance(action)
        assert result.capacity_overflow.tolist() == [False]
        assert result.unresolved.tolist() == [False]
        if follows is not None:
            assert result.follows.tolist() == [follows], (action, follows)
            assert result.violations.tolist() == [not follows], (action, follows)
    assert game.authority.fireworks.sum(axis=-1).tolist() == [[0, 0, 0, 1, 0]]
    assert int(game.state.hand_card_ids[0, 2, 4]) == 14
    assert not bool(game.state.literal_positive[0, 14])
    assert int(game.authority.turn[0]) == len(history)
    _retain_declared_white_finesse(game)
    return game


def _retain_declared_white_finesse(game):
    """Project an explicitly supplied old W2-to-W4 group through current records.

    Args:
        game: Actual authority with original10 W2 and original14 unclued W3.
    """
    # These are the original source's component premises. The local production
    # reducer decides their public roles and readiness before the real retouch.
    bank = game.state.clues
    group = int(bank.count[0])
    original = bank.play_routes
    routes = records.make_play_routes(
        original.identities.at[0, :, group, 0].set(18),
        original.alive.at[0, :, group, 0].set(True),
        original.stage_identity_masks.at[0, :, group, 0, :2].set(
            jnp.asarray((1 << 16, 1 << 17), jnp.uint32)),
        original.stage_roles.at[0, :, group, 0, :2].set(
            jnp.asarray((2, 3), jnp.uint8)),
        original.candidate_ids.at[0, :, group, 0, :2, 0].set(
            jnp.asarray((10, 14), jnp.int32)),
        original.conditional)
    bank = bank.replace(
        count=bank.count.at[0].add(1), giver=bank.giver.at[0, group].set(0),
        target=bank.target.at[0, group].set(1),
        value=bank.value.at[0, group].set(3),
        touched_card_ids=bank.touched_card_ids.at[0, group, 0].set(7),
        focus_card_ids=bank.focus_card_ids.at[0, :, group].set(7),
        accepted=bank.accepted.at[0, :, group].set(True), play_routes=routes)
    current = game.state.replace(clues=bank)
    projected = _prepare_three(current, game.authority)
    game.state = current.replace(ready=projected.ready, unresolved=projected.unresolved)
